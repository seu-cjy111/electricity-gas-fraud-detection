"""Isolated PyTorch worker: one fraud loss per customer, learned bill attention."""
from pathlib import Path
import json,time,hashlib,argparse,csv,warnings
import numpy as np
import torch
from torch import nn
BASE=Path(__file__).resolve().parent

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def save(p,value):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name(p.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)
def auc(y,p):
    y=np.asarray(y);p=np.asarray(p,dtype='float64');assert np.isin(y,[0,1]).all() and np.isfinite(p).all()
    order=np.argsort(p,kind='mergesort');ordered=p[order];bounds=np.r_[0,np.flatnonzero(np.diff(ordered)!=0)+1,len(p)]
    ranks=np.empty(len(p),dtype='float64');ranks[order]=np.repeat((bounds[:-1]+bounds[1:]+1)/2,np.diff(bounds))
    positive=y==1;n=int(positive.sum());z=len(y)-n;assert n>0 and z>0
    return float((ranks[positive].sum()-n*(n+1)/2)/(n*z))

class BagAttention(nn.Module):
    def __init__(self,numeric,categories,hidden=64,embedding=4):
        super().__init__();self.embeddings=nn.ModuleList([nn.Embedding(n,embedding,padding_idx=0) for n in categories])
        self.tower=nn.Sequential(nn.Linear(2*numeric+embedding*len(categories),hidden),nn.ReLU(),nn.Dropout(.1),nn.Linear(hidden,32),nn.ReLU())
        self.attention=nn.Linear(32,1);self.head=nn.Sequential(nn.Linear(96,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,1))
    def forward(self,numbers,categories,mask):
        assert mask.any(dim=1).all()
        # Process actual bills only; padded positions do not need dense layers or embeddings.
        parts=[numbers[mask]]+[layer(categories[:,:,j][mask]) for j,layer in enumerate(self.embeddings)]
        encoded=self.tower(torch.cat(parts,dim=-1));h=numbers.new_zeros((*mask.shape,32));h[mask]=encoded
        weights=torch.softmax(self.attention(h).squeeze(-1).masked_fill(~mask,-1e9),dim=1)
        attended=(h*weights.unsqueeze(-1)).sum(dim=1)
        mean=(h*mask.unsqueeze(-1)).sum(dim=1)/mask.sum(dim=1,keepdim=True)
        maximum=h.masked_fill(~mask.unsqueeze(-1),-1e9).amax(dim=1)
        return self.head(torch.cat([attended,mean,maximum],dim=1)).squeeze(-1)

def preprocessing(raw,lookup,clients,manifest,seed=157):
    rng=np.random.default_rng(seed);rows=np.asarray(lookup[clients]).reshape(-1);rows=rows[rows>=0]
    if len(rows)>100000:rows=rows[rng.choice(len(rows),100000,replace=False)]
    sample=np.asarray(raw[rows],dtype='float64');columns=manifest['columns'];categorical=manifest['categorical']
    cats=[columns.index(c) for c in categorical];nums=[j for j,c in enumerate(columns) if c not in categorical]
    x=sample[:,nums]
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);median=np.nanmedian(x,axis=0);low=np.nanquantile(x,.1,axis=0);high=np.nanquantile(x,.9,axis=0)
    median=np.nan_to_num(median,nan=0.);scale=high-low;scale=np.where(np.isfinite(scale)&(scale>1e-6),scale,1.)
    vocab=[np.unique(sample[np.isfinite(sample[:,j]),j]).tolist() for j in cats]
    return dict(numeric_indices=nums,category_indices=cats,median=median.tolist(),scale=scale.tolist(),vocabularies=vocab,
        fit_on_training_rows_only=True,sampled_training_bill_rows=len(rows),training_client_indices_sha256=hashlib.sha256(np.asarray(clients,dtype='int64').tobytes()).hexdigest())

def batch(raw,lookup,clients,prep):
    indices=np.asarray(lookup[clients]);mask=indices>=0;values=np.asarray(raw[np.maximum(indices,0)],dtype='float32')
    numeric=values[:,:,prep['numeric_indices']];missing=np.isnan(numeric)
    median=np.asarray(prep['median'],dtype='float32');scale=np.asarray(prep['scale'],dtype='float32')
    numeric=np.where(missing,median,numeric);numeric=np.clip((numeric-median)/scale,-5,5)
    numeric=np.concatenate([numeric,missing.astype('float32')],axis=2);numeric*=mask[:,:,None]
    categories=np.empty((*indices.shape,len(prep['category_indices'])),dtype='int64')
    for j,column in enumerate(prep['category_indices']):
        levels=np.asarray(prep['vocabularies'][j],dtype='float32');v=values[:,:,column];pos=np.searchsorted(levels,np.where(np.isfinite(v),v,0))
        if len(levels):known=np.isfinite(v)&(pos<len(levels))&(levels[np.minimum(pos,len(levels)-1)]==v)
        else:known=np.zeros(v.shape,dtype=bool)
        categories[:,:,j]=np.where(known,pos+2,1);categories[:,:,j][~mask]=0
    return torch.from_numpy(np.ascontiguousarray(numeric)),torch.from_numpy(categories),torch.from_numpy(mask)

def predict(model,raw,lookup,clients,prep,batch_size=512):
    model.eval();result=[]
    with torch.no_grad():
        for start in range(0,len(clients),batch_size):
            result.append(torch.sigmoid(model(*batch(raw,lookup,clients[start:start+batch_size],prep))).cpu().numpy().astype('float64'))
    p=np.concatenate(result);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p

def network(prep):return BagAttention(len(prep['numeric_indices']),[len(v)+2 for v in prep['vocabularies']])
def checkpoint(path,value):
    temp=Path(str(path)+'.tmp');torch.save(value,temp);temp.replace(path)

def train(config):
    torch.set_num_threads(4);torch.manual_seed(157);torch.use_deterministic_algorithms(True)
    out=Path(config['folder']);out.mkdir(parents=True,exist_ok=True);tag=config['tag'];prefix=out/tag
    declared={**config,'worker_sha256':sha(__file__),'torch_version':str(torch.__version__),'numpy_version':np.__version__}
    guard=Path(str(prefix)+'_configuration.json')
    if guard.exists():assert read(guard)==declared
    else:save(guard,declared)
    prediction_path=Path(str(prefix)+'.csv');metrics_path=Path(str(prefix)+'_metrics.json');best_path=Path(str(prefix)+'.pt');last_path=Path(str(prefix)+'_last.pt')
    if prediction_path.exists() and metrics_path.exists():
        metrics=read(metrics_path);assert sha(prediction_path)==metrics['prediction_sha256'] and sha(best_path)==metrics['model_sha256'];print('Reused completed attention fit '+tag,flush=True);return
    start=time.time();data=Path(config['data']);manifest=read(data/'manifest.json')
    assert sha(data/'manifest.json')==config['data_manifest_sha256']
    raw=np.load(data/'features.npy',mmap_mode='r',allow_pickle=False);lookup=np.load(data/'lookup.npy',mmap_mode='r',allow_pickle=False)
    labels=np.load(data/'labels.npy',allow_pickle=False);ids=np.load(data/'client_ids.npy',allow_pickle=False)
    a=np.load(config['train_indices'],allow_pickle=False);b=np.load(config['valid_indices'],allow_pickle=False)
    assert not np.intersect1d(a,b).size and np.isin(labels,[0,1]).all()
    prep=preprocessing(raw,lookup,a,manifest);model=network(prep);optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    rng=np.random.default_rng(157);history=[];best=-1.;best_epoch=0;next_epoch=1
    if last_path.exists():
        last=torch.load(last_path,map_location='cpu',weights_only=True);assert last['configuration']==declared and last['preprocessing']==prep
        model.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);torch.set_rng_state(last['torch_rng']);rng.bit_generator.state=last['numpy_rng']
        history=last['history'];best=last['best_auc'];best_epoch=last['best_epoch'];next_epoch=last['epoch']+1
        if last['epoch']-best_epoch>=3:next_epoch=config.get('maximum_epochs',8)+1
    criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.))
    for epoch in range(next_epoch,config.get('maximum_epochs',8)+1):
        model.train();shuffled=rng.permutation(a);total=0.;count=0
        for offset in range(0,len(a),256):
            selected=shuffled[offset:offset+256];x,c,m=batch(raw,lookup,selected,prep);target=torch.from_numpy(labels[selected].astype('float32'))
            optimizer.zero_grad(set_to_none=True);loss=criterion(model(x,c,m),target);assert torch.isfinite(loss)
            loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(selected);count+=len(selected)
        p=predict(model,raw,lookup,b,prep);score=auc(labels[b],p);history.append(dict(epoch=epoch,auc=score,training_loss=total/count))
        if score>best:
            best=score;best_epoch=epoch;checkpoint(best_path,dict(model=model.state_dict(),preprocessing=prep,epoch=epoch,configuration=declared))
        checkpoint(last_path,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),preprocessing=prep,epoch=epoch,
            configuration=declared,history=history,best_auc=best,best_epoch=best_epoch,torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state))
        save(out/'progress.json',dict(tag=tag,status='training',epoch=epoch,maximum_epochs=config.get('maximum_epochs',8),best_epoch=best_epoch,best_auc=best,updated_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        print(json.dumps(dict(attention_tag=tag,epoch=epoch,auc=score,best_auc=best,elapsed_seconds=round(time.time()-start,1))),flush=True)
        if epoch-best_epoch>=3:break
    saved=torch.load(best_path,map_location='cpu',weights_only=True);model.load_state_dict(saved['model']);p=predict(model,raw,lookup,b,prep)
    replay=network(prep);replay.load_state_dict(saved['model']);back=predict(replay,raw,lookup,b,saved['preprocessing']);assert np.array_equal(p,back)
    with prediction_path.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['client_id','target','prediction']);writer.writerows(zip(ids[b],labels[b].astype(int),p))
    metrics=dict(auc=auc(labels[b],p),best_iteration=best_epoch,elapsed_seconds=round(time.time()-start,2),epochs=history,
        model_sha256=sha(best_path),prediction_sha256=sha(prediction_path),saved_model_replay_passed=True,preprocessing_training_rows_only=True,
        torch_version=str(torch.__version__),numpy_version=np.__version__,worker_sha256=sha(__file__))
    save(metrics_path,metrics);save(out/'progress.json',dict(tag=tag,status='completed',best_epoch=best_epoch,auc=metrics['auc'],updated_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    print('Attention completed '+json.dumps(metrics),flush=True)

def full(config):
    torch.set_num_threads(4);torch.manual_seed(157);torch.use_deterministic_algorithms(True)
    folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);path=folder/'full.pt';last_path=folder/'full_last.pt'
    declared={**config,'worker_sha256':sha(__file__),'torch_version':str(torch.__version__),'numpy_version':np.__version__}
    guard=folder/'full_configuration.json'
    if guard.exists():assert read(guard)==declared
    else:save(guard,declared)
    data=Path(config['data']);test_data=Path(config['test_data'])
    assert sha(data/'manifest.json')==config['data_manifest_sha256'] and sha(test_data/'manifest.json')==config['test_data_manifest_sha256']
    raw=np.load(data/'features.npy',mmap_mode='r',allow_pickle=False);lookup=np.load(data/'lookup.npy',mmap_mode='r',allow_pickle=False)
    labels=np.load(data/'labels.npy',allow_pickle=False);clients=np.arange(len(labels),dtype='int64');prep=preprocessing(raw,lookup,clients,read(data/'manifest.json'))
    model=network(prep);start=time.time();epochs=int(config['rounds']);assert epochs>0
    if path.exists():
        saved=torch.load(path,map_location='cpu',weights_only=True);assert saved['configuration']==declared and saved['epoch']==epochs
        model.load_state_dict(saved['model']);assert saved['preprocessing']==prep
    else:
        optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4);rng=np.random.default_rng(157);next_epoch=1
        if last_path.exists():
            last=torch.load(last_path,map_location='cpu',weights_only=True);assert last['configuration']==declared and last['preprocessing']==prep
            model.load_state_dict(last['model']);optimizer.load_state_dict(last['optimizer']);torch.set_rng_state(last['torch_rng']);rng.bit_generator.state=last['numpy_rng'];next_epoch=last['epoch']+1
        criterion=nn.BCEWithLogitsLoss(pos_weight=torch.tensor(4.))
        for epoch in range(next_epoch,epochs+1):
            model.train();shuffled=rng.permutation(clients)
            for offset in range(0,len(clients),256):
                selected=shuffled[offset:offset+256];x,c,m=batch(raw,lookup,selected,prep);target=torch.from_numpy(labels[selected].astype('float32'))
                optimizer.zero_grad(set_to_none=True);loss=criterion(model(x,c,m),target);assert torch.isfinite(loss)
                loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),5.);optimizer.step()
            checkpoint(last_path,dict(model=model.state_dict(),optimizer=optimizer.state_dict(),preprocessing=prep,epoch=epoch,
                configuration=declared,torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state))
            save(folder/'full_progress.json',dict(epoch=epoch,epochs=epochs,updated_at=time.strftime('%Y-%m-%d %H:%M:%S')))
            print(f'Full attention training {epoch}/{epochs}',flush=True)
        checkpoint(path,dict(model=model.state_dict(),preprocessing=prep,epoch=epochs,configuration=declared))
    test=np.load(test_data/'features.npy',mmap_mode='r',allow_pickle=False);test_lookup=np.load(test_data/'lookup.npy',mmap_mode='r',allow_pickle=False);ids=np.load(test_data/'client_ids.npy',allow_pickle=False)
    p=predict(model,test,test_lookup,np.arange(len(ids),dtype='int64'),prep)
    replay=network(prep);saved=torch.load(path,map_location='cpu',weights_only=True);replay.load_state_dict(saved['model'])
    assert np.array_equal(p,predict(replay,test,test_lookup,np.arange(len(ids),dtype='int64'),saved['preprocessing']))
    destination=folder/'full_predictions.csv'
    with destination.open('w',encoding='utf-8',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['client_id','prediction']);writer.writerows(zip(ids,p))
    save(folder/'full_metrics.json',dict(rounds=epochs,model_sha256=sha(path),prediction_sha256=sha(destination),test_clients=len(ids),
        elapsed_seconds=round(time.time()-start,2),saved_model_replay_passed=True,torch_version=str(torch.__version__),numpy_version=np.__version__))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);configuration=read(parser.parse_args().config)
    (full if configuration.get('mode')=='full' else train)(configuration)
