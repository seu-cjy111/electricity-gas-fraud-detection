"""Fine tune each157 checkpoint at lower LR; separate new AdamW stage, not exact resume."""
from pathlib import Path
import argparse,time,json,csv,hashlib
import numpy as np
import torch
from torch import nn
import attention_bag_worker_v157 as old
BASE=Path(__file__).resolve().parent

def progress(folder,**kw):old.save(folder/'progress.json',dict(**kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S')))
def initialize(config):
    torch.set_num_threads(4);torch.manual_seed(162);torch.use_deterministic_algorithms(True)
    source=Path(config['source_checkpoint']);assert old.sha(source)==config['source_checkpoint_sha256']
    saved=torch.load(source,map_location='cpu',weights_only=True)
    assert saved['configuration']['worker_sha256']==old.sha(BASE/'attention_bag_worker_v157.py')
    assert saved['configuration']['torch_version']==str(torch.__version__) and saved['configuration']['numpy_version']==np.__version__
    data=Path(config['data']);assert old.sha(data/'manifest.json')==config['data_manifest_sha256']
    raw=np.load(data/'features.npy',mmap_mode='r',allow_pickle=False);lookup=np.load(data/'lookup.npy',mmap_mode='r',allow_pickle=False)
    y=np.load(data/'labels.npy',allow_pickle=False);ids=np.load(data/'client_ids.npy',allow_pickle=False)
    prep=saved['preprocessing'];model=old.network(prep);model.load_state_dict(saved['model'])
    return saved,raw,lookup,y,ids,prep,model

def declared(config):return dict(**config,worker_sha256=old.sha(__file__),torch_version=str(torch.__version__),numpy_version=np.__version__)
def guard(path,value):
    if path.exists():assert old.read(path)==value
    else:old.save(path,value)

def optimize_epoch(model,optimizer,raw,lookup,y,clients,prep,rng):
    model.train();criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.));total=0.;count=0
    for offset in range(0,len(clients),256):
        if offset==0:shuffled=rng.permutation(clients)
        chosen=shuffled[offset:offset+256];numbers,categories,mask=old.batch(raw,lookup,chosen,prep)
        target=torch.from_numpy(y[chosen].astype('float32'));optimizer.zero_grad(set_to_none=True)
        loss=criterion(model(numbers,categories,mask),target);assert torch.isfinite(loss)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(chosen);count+=len(chosen)
    return total/count

def train(config):
    folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);tag=config['tag'];prefix=folder/tag;cfg=declared(config)
    guard(Path(str(prefix)+'_configuration.json'),cfg);dest=Path(str(prefix)+'.csv');mp=Path(str(prefix)+'_metrics.json');bestpath=Path(str(prefix)+'.pt');lastpath=Path(str(prefix)+'_last.pt')
    if dest.exists() and mp.exists():
        metrics=old.read(mp);assert old.sha(dest)==metrics['prediction_sha256'] and old.sha(bestpath)==metrics['model_sha256'];print('Reused continuation '+tag,flush=True);return
    start=time.time();source,raw,lookup,y,ids,prep,model=initialize(config)
    a=np.load(config['train_indices'],allow_pickle=False);b=np.load(config['valid_indices'],allow_pickle=False)
    assert np.array_equal(a,np.load(source['configuration']['train_indices'],allow_pickle=False))
    assert np.array_equal(b,np.load(source['configuration']['valid_indices'],allow_pickle=False)) and not np.intersect1d(a,b).size
    assert prep['training_client_indices_sha256']==hashlib.sha256(np.asarray(a,dtype='int64').tobytes()).hexdigest()
    initial=old.predict(model,raw,lookup,b,prep);initial_auc=old.auc(y[b],initial);best=initial_auc;best_epoch=0;history=[];next_epoch=1
    optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=1e-4);rng=np.random.default_rng(162)
    if lastpath.exists():
        last=torch.load(lastpath,map_location='cpu',weights_only=True);assert last['configuration']==cfg and last['preprocessing']==prep
        model.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);torch.set_rng_state(last['torch_rng']);rng.bit_generator.state=last['numpy_rng']
        best=last['best_auc'];best_epoch=last['best_epoch'];history=last['history'];next_epoch=last['epoch']+1
        if last['epoch']-best_epoch>=2:next_epoch=config['maximum_epochs']+1
    else:old.checkpoint(bestpath,dict(model=model.state_dict(),preprocessing=prep,epoch=0,configuration=cfg,source_epoch=source['epoch']))
    progress(folder,tag=tag,status='training',epoch=next_epoch-1,maximum_epochs=config['maximum_epochs'],best_epoch=best_epoch,best_auc=best,initial_auc=initial_auc)
    for epoch in range(next_epoch,config['maximum_epochs']+1):
        loss=optimize_epoch(model,optimizer,raw,lookup,y,a,prep,rng);p=old.predict(model,raw,lookup,b,prep);score=old.auc(y[b],p)
        history.append(dict(epoch=epoch,auc=score,training_loss=loss))
        if score>best:
            best=score;best_epoch=epoch;old.checkpoint(bestpath,dict(model=model.state_dict(),preprocessing=prep,epoch=epoch,configuration=cfg,source_epoch=source['epoch']))
        old.checkpoint(lastpath,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),preprocessing=prep,epoch=epoch,configuration=cfg,
            best_auc=best,best_epoch=best_epoch,history=history,torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state))
        progress(folder,tag=tag,status='training',epoch=epoch,maximum_epochs=config['maximum_epochs'],best_epoch=best_epoch,best_auc=best,initial_auc=initial_auc)
        print(json.dumps(dict(tag=tag,continuation_epoch=epoch,auc=score,best_auc=best,elapsed_seconds=round(time.time()-start,1))),flush=True)
        if epoch-best_epoch>=2:break
    saved=torch.load(bestpath,map_location='cpu',weights_only=True);model.load_state_dict(saved['model']);p=old.predict(model,raw,lookup,b,prep)
    replay=old.network(prep);replay.load_state_dict(saved['model']);assert np.array_equal(p,old.predict(replay,raw,lookup,b,prep))
    with dest.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['client_id','target','prediction']);writer.writerows(zip(ids[b],y[b].astype(int),p))
    metrics=dict(auc=old.auc(y[b],p),initial_auc=initial_auc,best_iteration=best_epoch,elapsed_seconds=round(time.time()-start,2),epochs=history,
        source_checkpoint_sha256=config['source_checkpoint_sha256'],model_sha256=old.sha(bestpath),prediction_sha256=old.sha(dest),saved_model_replay_passed=True,
        preprocessing_reused_without_refit=True,optimizer_reset=True,torch_version=str(torch.__version__),numpy_version=np.__version__,worker_sha256=old.sha(__file__))
    old.save(mp,metrics);progress(folder,tag=tag,status='completed',best_epoch=best_epoch,auc=metrics['auc']);print('Continuation completed '+json.dumps(metrics),flush=True)

def full(config):
    folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);cfg=declared(config);guard(folder/'full_configuration.json',cfg)
    start=time.time();source,raw,lookup,y,ids,prep,model=initialize(config);clients=np.arange(len(y),dtype='int64')
    assert source['configuration']['mode']=='full' and prep['training_client_indices_sha256']==hashlib.sha256(clients.tobytes()).hexdigest()
    epochs=int(config['rounds']);assert epochs>=0;path=folder/'full.pt';lastpath=folder/'full_last.pt'
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['configuration']==cfg and saved['epoch']==epochs;model.load_state_dict(saved['model'])
    else:
        optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=1e-4);rng=np.random.default_rng(162);next_epoch=1
        if lastpath.exists():
            last=torch.load(lastpath,map_location='cpu',weights_only=True);assert last['configuration']==cfg and last['preprocessing']==prep
            model.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);torch.set_rng_state(last['torch_rng']);rng.bit_generator.state=last['numpy_rng'];next_epoch=last['epoch']+1
        for epoch in range(next_epoch,epochs+1):
            optimize_epoch(model,optimizer,raw,lookup,y,clients,prep,rng)
            old.checkpoint(lastpath,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),preprocessing=prep,epoch=epoch,configuration=cfg,torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state))
            progress(folder,tag='full',status='training',epoch=epoch,maximum_epochs=epochs);print(f'Full continuation {epoch}/{epochs}',flush=True)
        old.checkpoint(path,dict(model=model.state_dict(),preprocessing=prep,epoch=epochs,configuration=cfg,source_epoch=source['epoch']))
    data=Path(config['test_data']);assert old.sha(data/'manifest.json')==config['test_data_manifest_sha256']
    test=np.load(data/'features.npy',mmap_mode='r',allow_pickle=False);testlookup=np.load(data/'lookup.npy',mmap_mode='r',allow_pickle=False);testids=np.load(data/'client_ids.npy',allow_pickle=False)
    indices=np.arange(len(testids),dtype='int64');p=old.predict(model,test,testlookup,indices,prep);replay=old.network(prep)
    saved=torch.load(path,map_location='cpu',weights_only=True);replay.load_state_dict(saved['model']);assert np.array_equal(p,old.predict(replay,test,testlookup,indices,prep))
    dest=folder/'full_predictions.csv'
    with dest.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['client_id','prediction']);writer.writerows(zip(testids,p))
    old.save(folder/'full_metrics.json',dict(rounds=epochs,source_checkpoint_sha256=config['source_checkpoint_sha256'],model_sha256=old.sha(path),prediction_sha256=old.sha(dest),
        test_clients=len(testids),elapsed_seconds=round(time.time()-start,2),saved_model_replay_passed=True,optimizer_reset=True,torch_version=str(torch.__version__),numpy_version=np.__version__))
    progress(folder,tag='full',status='completed',epoch=epochs,maximum_epochs=epochs)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);c=old.read(parser.parse_args().config);(full if c.get('mode')=='full' else train)(c)
