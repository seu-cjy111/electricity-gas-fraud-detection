"""Train a label-free numeric decoder on frozen157 bill vectors; export residual pools."""
from pathlib import Path
import argparse,time,hashlib
import numpy as np
import torch
from torch import nn
import attention_bag_worker_v157 as old
BASE=Path(__file__).resolve().parent

def encode(model,numbers,categories):
    return model.tower(torch.cat([numbers]+[layer(categories[:,j]) for j,layer in enumerate(model.embeddings)],dim=-1))

def pools(errors,observed,counts):
    assert (counts>0).all();starts=np.r_[0,np.cumsum(counts)[:-1]];safe=np.where(observed,errors,0)
    total=np.add.reduceat(safe,starts,axis=0);n=np.add.reduceat(observed.astype('int32'),starts,axis=0);mean=np.divide(total,n,out=np.zeros_like(total),where=n>0);maximum=np.maximum.reduceat(safe,starts,axis=0);return np.concatenate([mean,maximum],axis=1).astype('float32')

def decoder(n):return nn.Sequential(nn.Linear(32,128),nn.ReLU(),nn.Dropout(.1),nn.Linear(128,n))

def auxiliary(model,head,raw,lookup,clients,prep):
    model.eval();head.eval();parts=[];n=len(prep['numeric_indices'])
    with torch.no_grad():
        for offset in range(0,len(clients),128):
            selected=clients[offset:offset+128];numbers,categories,mask=old.batch(raw,lookup,selected,prep);counts=mask.sum(dim=1).numpy();x=numbers[mask];c=categories[mask];err=torch.abs(head(encode(model,x,c))-x[:,:n]).numpy();observed=(x[:,n:]==0).numpy();parts.append(pools(err,observed,counts))
            if offset and offset%32768==0:print(dict(auxiliary_clients=offset,total=len(clients)),flush=True)
    result=np.concatenate(parts);assert result.shape==(len(clients),2*n) and np.isfinite(result).all();return result

def preflight():
    torch.set_num_threads(4);torch.manual_seed(206);prep=dict(numeric_indices=[0,1,2],vocabularies=[[0,1]]);model=old.network(prep);model.eval()
    for p in model.parameters():p.requires_grad=False
    head=decoder(3);numbers=torch.randn(12,6);numbers[:,3:]=0;cats=torch.ones(12,1,dtype=torch.long);z=encode(model,numbers,cats);loss=((head(z)-numbers[:,:3])**2).mean();loss.backward();assert all(p.grad is None for p in model.parameters()) and head[-1].weight.grad.abs().sum()>0
    errors=np.array([[2.,7.],[3.,9.],[5.,4.]]);observed=np.array([[1,0],[1,0],[1,1]],dtype=bool);v=pools(errors,observed,np.array([2,1]));assert np.allclose(v,[[2.5,0,3,0],[5,4,5,4]])
    print('206 preflight passed frozen encoder/no gradients, decoder gradients, missing-field masking, grouped mean/max.',flush=True)

def run(config):
    torch.set_num_threads(4);torch.manual_seed(206);torch.use_deterministic_algorithms(True);rng=np.random.default_rng(206);start=time.monotonic();folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);cfg=dict(config,worker_sha256=old.sha(__file__),source_worker_sha256=old.sha(BASE/'attention_bag_worker_v157.py'),torch_version=str(torch.__version__),numpy_version=np.__version__)
    contract=folder/'configuration.json'
    if contract.exists():assert old.read(contract)==cfg
    else:old.save(contract,cfg)
    mp=folder/'manifest.json'
    if mp.exists():
        saved=old.read(mp);assert old.sha(folder/'decoder.pt')==saved['decoder_sha256'] and all(old.sha(folder/f'{role}.npy')==v['sha256'] for role,v in saved['features'].items());print('Reused completed206 '+config['tag'],flush=True);return
    checkpoint=Path(config['source_checkpoint']);assert old.sha(checkpoint)==config['source_checkpoint_sha256'];source=torch.load(checkpoint,map_location='cpu',weights_only=True);prep=source['preprocessing'];model=old.network(prep);model.load_state_dict(source['model']);model.eval()
    for p in model.parameters():p.requires_grad=False
    data=Path(config['data']);query_data=Path(config.get('query_data',config['data']));assert old.sha(data/'manifest.json')==config['data_manifest_sha256'];manifest=old.read(data/'manifest.json')
    for name in ['features.npy','lookup.npy','client_ids.npy']:assert old.sha(data/name)==manifest['files'][name]['sha256']
    raw=np.load(data/'features.npy',mmap_mode='r');lookup=np.load(data/'lookup.npy',mmap_mode='r');a=np.load(config['train_indices']);b=np.load(config['query_indices']);assert prep['training_client_indices_sha256']==hashlib.sha256(np.asarray(a,dtype='int64').tobytes()).hexdigest()
    if query_data==data:
        assert not np.intersect1d(a,b).size and np.array_equal(a,np.load(source['configuration']['train_indices'])) and np.array_equal(b,np.load(source['configuration']['valid_indices']))
    n=len(prep['numeric_indices']);head=decoder(n);final=folder/'decoder.pt';last=folder/'decoder_last.pt';next_epoch=1;history=[]
    if final.exists():
        saved=torch.load(final,map_location='cpu',weights_only=True);assert saved['configuration']==cfg;head.load_state_dict(saved['model']);next_epoch=config['epochs']+1
    else:
        allrows=np.asarray(lookup[a]);valid=allrows>=0;pick=rng.random(allrows.shape);pick[~valid]=-1;one=allrows[np.arange(len(a)),pick.argmax(axis=1)];unique=np.unique(allrows[valid]);one=np.unique(one);limit=min(config['maximum_bill_rows'],len(unique));assert limit>=len(one);remaining=np.setdiff1d(unique,one,assume_unique=True);sample=np.r_[one,rng.choice(remaining,limit-len(one),replace=False)]
        if query_data==data:
            queryrows=np.asarray(lookup[b]);queryrows=np.unique(queryrows[queryrows>=0]);assert not np.intersect1d(sample,queryrows).size
        samplepath=folder/'sampled_bill_rows.npy'
        if samplepath.exists():assert np.array_equal(np.load(samplepath),sample)
        else:np.save(samplepath,sample,allow_pickle=False)
        encoded=[];targets=[];observed=[]
        with torch.no_grad():
            for offset in range(0,len(sample),2048):
                rows=sample[offset:offset+2048];x,c,m=old.batch(raw,rows[:,None],np.arange(len(rows)),prep);x=x[:,0];c=c[:,0];encoded.append(encode(model,x,c).numpy());targets.append(x[:,:n].numpy());observed.append((x[:,n:]==0).numpy())
        z=np.concatenate(encoded);target=np.concatenate(targets);mask=np.concatenate(observed);optimizer=torch.optim.AdamW(head.parameters(),lr=.001,weight_decay=1e-4)
        if last.exists():
            saved=torch.load(last,map_location='cpu',weights_only=True);assert saved['configuration']==cfg;head.load_state_dict(saved['model']);optimizer.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['torch_rng']);rng.bit_generator.state=saved['numpy_rng'];next_epoch=saved['epoch']+1;history=saved['history']
        for epoch in range(next_epoch,config['epochs']+1):
            head.train();order=rng.permutation(len(z));total=0.;count=0
            for offset in range(0,len(z),2048):
                ix=order[offset:offset+2048];optimizer.zero_grad(set_to_none=True);p=head(torch.from_numpy(z[ix]));truth=torch.from_numpy(target[ix]);valid=torch.from_numpy(mask[ix]);loss=((p-truth)**2)[valid].mean();assert torch.isfinite(loss);loss.backward();nn.utils.clip_grad_norm_(head.parameters(),5.);optimizer.step();total+=float(loss.detach())*len(ix);count+=len(ix)
            history.append(dict(epoch=epoch,reconstruction_loss=total/count));old.checkpoint(last,dict(configuration=cfg,model=head.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),numpy_rng=rng.bit_generator.state,epoch=epoch,history=history));old.save(folder/'progress.json',dict(tag=config['tag'],phase='training_numeric_decoder',epoch=epoch,maximum_epochs=config['epochs'],reconstruction_loss=total/count,elapsed_seconds=round(time.monotonic()-start,1)));print(dict(decoder206=config['tag'],epoch=epoch,reconstruction_loss=total/count,elapsed_seconds=round(time.monotonic()-start,1)),flush=True)
        old.checkpoint(final,dict(configuration=cfg,model=head.state_dict(),epoch=config['epochs'],history=history));del z,target,mask,encoded,targets,observed
    saved=torch.load(final,map_location='cpu',weights_only=True);replay=decoder(n);replay.load_state_dict(saved['model']);head.eval();replay.eval();probe=torch.randn(8,32)
    with torch.no_grad():assert torch.equal(head(probe),replay(probe))
    features={}
    for role,indices,root in [('train',a,data),('valid',b,query_data)]:
        path=folder/f'{role}.npy'
        if root==data:r=raw;l=lookup
        else:
            assert old.sha(root/'manifest.json')==config['query_data_manifest_sha256'];r=np.load(root/'features.npy',mmap_mode='r');l=np.load(root/'lookup.npy',mmap_mode='r')
        if not path.exists():
            print(dict(decoder206=config['tag'],phase='extracting_auxiliary',role=role,clients=len(indices)),flush=True);values=auxiliary(model,replay,r,l,indices,prep);tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as stream:np.save(stream,values,allow_pickle=False)
            tmp.replace(path)
        values=np.load(path,mmap_mode='r');assert values.shape==(len(indices),2*n) and np.isfinite(values).all();features[role]=dict(sha256=old.sha(path),shape=list(values.shape),indices_sha256=old.sha(config['train_indices'] if role=='train' else config['query_indices']))
    assert old.sha(checkpoint)==config['source_checkpoint_sha256'];old.save(mp,dict(configuration=cfg,decoder_sha256=old.sha(final),numeric_fields=n,feature_count=2*n,features=features,labels_read=False,encoder_frozen=True,training_clients=len(a),query_clients=len(b),sampled_bill_rows_sha256=old.sha(folder/'sampled_bill_rows.npy'),elapsed_seconds=round(time.monotonic()-start,1),decoder_save_reload_passed=True));print('206 decoder/features completed '+config['tag'],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--config');parser.add_argument('--preflight-only',action='store_true');args=parser.parse_args()
    if args.preflight_only:preflight()
    else:run(old.read(args.config))
