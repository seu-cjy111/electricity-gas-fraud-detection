"""Fixed-epoch full-data TabM; test set has no target array or early selection."""
from pathlib import Path
import sys,time,argparse,csv
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import numpy as np,torch
from attention_bag_worker_v157 import read,save,sha,checkpoint

def run(config):
    torch.set_num_threads(config['threads']);torch.set_num_interop_threads(1);torch.manual_seed(config['seed']);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(config['seed']);folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);start=time.monotonic();validation=config.get('validation_round',219);assert validation in [219,222];reportpath=BASE/('outputs/v219_tabm/report.json' if validation==219 else 'outputs/v222_tabm_readout/report.json');report=read(reportpath);assert report['validated_positive'] and config['report_sha256']==sha(reportpath);plan=read(BASE/'outputs/v219_tabm/plan.json');assert sha(BASE/'tabm_worker_v219.py')==plan['worker_sha256'];manifest=read(folder/'input_manifest.json');assert sha(folder/'input_manifest.json')==config['input_manifest_sha256'];assert 'test_y' not in manifest['files'] and 'valid_y' not in manifest['files'];assert config['epochs']==int(np.median([read(BASE/f'outputs/v219_tabm/fold_{i}/metrics.json')['best_epoch'] for i in range(1,6)]));declared=dict(config,full_worker_sha256=sha(__file__),cv_worker_sha256=sha(BASE/'tabm_worker_v219.py'));contract=folder/'training_contract.json'
    if contract.exists():assert read(contract)==declared
    else:save(contract,declared)
    if (folder/'metrics.json').exists():
        m=read(folder/'metrics.json');assert sha(folder/'full.pt')==m['model_sha256'] and sha(folder/'customer_forecasts.csv')==m['prediction_sha256'];print('Reused completed full TabM',flush=True);return
    for f in manifest['files'].values():assert sha(f['path'])==f['sha256']
    f=manifest['files'];xa=np.load(f['train_x']['path'],mmap_mode='r');xb=np.load(f['test_x']['path'],mmap_mode='r');ya=np.load(f['train_y']['path']);ti=np.load(f['train_ids']['path']);vi=np.load(f['test_ids']['path']);assert not np.intersect1d(ti,vi).size and np.isin(ya,[0,1]).all();prepfile=folder/'preprocessing.json'
    if prepfile.exists():prep=read(prepfile)
    else:prep=cv.fit_preprocessing(xa,manifest['columns'],manifest['categorical']);save(prepfile,prep)
    x,c=cv.transform(xa,prep);vx,vc=cv.transform(xb,prep);model=cv.network(prep,config);optimizer=torch.optim.AdamW(model.parameters(),lr=config['learning_rate'],weight_decay=config['weight_decay']);criterion=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(config['positive_weight']));y=torch.from_numpy(ya.astype('float32'));history=[];lastpath=folder/'last.pt';next_epoch=1
    if lastpath.exists():
        last=torch.load(lastpath,map_location='cpu',weights_only=True);assert last['configuration']==declared and last['preprocessing_sha256']==sha(prepfile);model.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);torch.set_rng_state(last['torch_rng']);rng.bit_generator.state=last['numpy_rng'];history=last['history'];next_epoch=last['epoch']+1
    for epoch in range(next_epoch,config['epochs']+1):
        tick=time.monotonic();model.train();order=rng.permutation(len(x));total=0.
        for startix in range(0,len(order),config['batch_size']):
            ix=order[startix:startix+config['batch_size']];optimizer.zero_grad(set_to_none=True);logits=model(x[ix],c[ix] if c.shape[1] else None).squeeze(-1);loss=criterion(logits,y[ix,None].expand_as(logits));assert torch.isfinite(loss);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ix)
        history.append(dict(epoch=epoch,loss=total/len(x),seconds=round(time.monotonic()-tick,2)));checkpoint(lastpath,dict(configuration=declared,model=model.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,preprocessing_sha256=sha(prepfile),epoch=epoch,history=history));status=dict(tag='full',phase='training_full_tabm',updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),epoch=epoch,epochs=config['epochs'],loss=history[-1]['loss']);save(folder/'progress.json',status);save(BASE/'outputs/continuous_search/tabm219_full_worker_state.json',status)
        current=read(BASE/'outputs/continuous_search/current_run.json');current.update(current_round=validation,phase='training_full_tabm',updated_at=status['updated_at'],no_active_training=False,all_training_completed=False,worker_state='outputs/continuous_search/tabm219_full_worker_state.json');save(BASE/'outputs/continuous_search/current_run.json',current);(BASE/'训练实时进度.md').write_text('# 新方向全量训练进度\n\n'+status['updated_at']+'（北京时间）\n\n'+f'为第{validation}版候选训练全量TabM：第{epoch}/{config["epochs"]}轮。轮数取五折最佳轮次的中位数，测试集不含标签、不用于选轮次。\n\n'+('接着提取256维隐藏特征并训练一次树模型。\n\n' if validation==222 else '')+'线上已确认最好215版：0.909706986。新文件生成后还会独立核验，不自动上传。\n',encoding='utf-8');print(status,flush=True)
    path=folder/'full.pt';checkpoint(path,dict(configuration=declared,model=model.state_dict(),preprocessing=prep,epoch=config['epochs']));p,heads=cv.predict(model,vx,vc);saved=torch.load(path,map_location='cpu',weights_only=True);copy=cv.network(prep,config);copy.load_state_dict(saved['model']);back,_=cv.predict(copy,vx,vc);assert np.array_equal(p,back)
    with (folder/'customer_forecasts.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['client_id','prediction']);writer.writerows(zip(vi,p))
    np.save(folder/'head_predictions.npy',heads,allow_pickle=False);save(folder/'metrics.json',dict(epochs=history,model_sha256=sha(path),prediction_sha256=sha(folder/'customer_forecasts.csv'),head_predictions_sha256=sha(folder/'head_predictions.npy'),preprocessing_sha256=sha(prepfile),saved_model_replay_passed=True,no_test_labels=True,epoch_count_fixed_from_five_fold_median=True,elapsed_seconds=round(time.monotonic()-start,1)));print(dict(full_tabm_complete=True,epochs=config['epochs']),flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);args=parser.parse_args();run(read(args.config))
