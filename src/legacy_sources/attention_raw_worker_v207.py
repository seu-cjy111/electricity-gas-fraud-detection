"""Export raw numeric bill fields pooled by frozen157 learned attention; no training."""
from pathlib import Path
import argparse,hashlib
import numpy as np,torch
import attention_bag_worker_v157 as old
BASE=Path(__file__).resolve().parent

def statistics(numbers,present,weights):
    w=weights.unsqueeze(-1)*present;mass=w.sum(dim=1);mean=(numbers*w).sum(dim=1)/mass.clamp(min=1e-12);scores=weights.unsqueeze(-1).expand_as(numbers).masked_fill(~present,-1);best=scores.amax(dim=1,keepdim=True);ties=(scores==best)&present;top=(numbers*ties).sum(dim=1)/ties.sum(dim=1).clamp(min=1);mean=torch.where(mass>0,mean,torch.zeros_like(mean));top=torch.where(mass>0,top,torch.zeros_like(top));return torch.cat([mean,top,mass],dim=1)

def preflight():
    x=torch.tensor([[[2.,0.],[4.,8.]]]);present=torch.tensor([[[True,False],[True,True]]]);w=torch.tensor([[.75,.25]]);v=statistics(x,present,w);assert torch.allclose(v,torch.tensor([[2.5,8.,2.,8.,1.,.25]]));assert torch.allclose(v,statistics(x[:,[1,0]],present[:,[1,0]],w[:,[1,0]]))
    tied=statistics(x,present,torch.tensor([[.5,.5]]));assert torch.allclose(tied,statistics(x[:,[1,0]],present[:,[1,0]],torch.tensor([[.5,.5]])))
    missing=statistics(x,torch.zeros_like(present),w);assert torch.equal(missing,torch.zeros_like(missing));print('207 tests passed observed-field attention pooling, missing coverage, order invariance and averaged top-attention ties.',flush=True)

def extract(model,raw,lookup,indices,prep):
    model.eval();n=len(prep['numeric_indices']);parts=[]
    with torch.no_grad():
        for offset in range(0,len(indices),128):
            numbers,categories,mask=old.batch(raw,lookup,indices[offset:offset+128],prep);x=numbers[mask];c=categories[mask];h=model.tower(torch.cat([x]+[layer(c[:,j]) for j,layer in enumerate(model.embeddings)],dim=1));score=numbers.new_full(mask.shape,-1e9);score[mask]=model.attention(h).squeeze(-1);w=torch.softmax(score,dim=1);present=(numbers[:,:,n:]==0)&mask.unsqueeze(-1);parts.append(statistics(numbers[:,:,:n],present,w).numpy())
            if offset and offset%32768==0:print(dict(attention_raw_clients=offset,total=len(indices)),flush=True)
    result=np.concatenate(parts).astype('float32');assert result.shape==(len(indices),3*n) and np.isfinite(result).all();return result

def run(config):
    torch.set_num_threads(4);torch.use_deterministic_algorithms(True);folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);cfg=dict(config,worker_sha256=old.sha(__file__),source_worker_sha256=old.sha(BASE/'attention_bag_worker_v157.py'),torch_version=str(torch.__version__),numpy_version=np.__version__);p=folder/'configuration.json'
    if p.exists():assert old.read(p)==cfg
    else:old.save(p,cfg)
    meta_path=folder/'manifest.json'
    if meta_path.exists():
        meta=old.read(meta_path);assert all(old.sha(folder/f'{role}.npy')==v['sha256'] for role,v in meta['features'].items());print('Reused207 '+config['tag'],flush=True);return
    assert old.sha(config['source_checkpoint'])==config['source_checkpoint_sha256'];saved=torch.load(config['source_checkpoint'],map_location='cpu',weights_only=True);prep=saved['preprocessing'];model=old.network(prep);model.load_state_dict(saved['model']);model.eval()
    for v in model.parameters():v.requires_grad=False
    a=np.load(config['train_indices']);b=np.load(config['query_indices']);assert prep['training_client_indices_sha256']==hashlib.sha256(np.asarray(a,dtype='int64').tobytes()).hexdigest();data=Path(config['data']);query=Path(config.get('query_data',config['data']));features={}
    if data==query:assert not np.intersect1d(a,b).size and np.array_equal(a,np.load(saved['configuration']['train_indices'])) and np.array_equal(b,np.load(saved['configuration']['valid_indices']))
    for role,root,indices in [('train',data,a),('valid',query,b)]:
        expected=config['data_manifest_sha256'] if root==data else config['query_data_manifest_sha256'];assert old.sha(root/'manifest.json')==expected;manifest=old.read(root/'manifest.json')
        for name in ['features.npy','lookup.npy']:assert old.sha(root/name)==manifest['files'][name]['sha256']
        raw=np.load(root/'features.npy',mmap_mode='r');lookup=np.load(root/'lookup.npy',mmap_mode='r');path=folder/f'{role}.npy'
        if not path.exists():
            values=extract(model,raw,lookup,indices,prep);tmp=path.with_suffix('.tmp')
            with tmp.open('wb') as stream:np.save(stream,values,allow_pickle=False)
            tmp.replace(path)
        values=np.load(path,mmap_mode='r');assert values.shape==(len(indices),3*len(prep['numeric_indices'])) and np.isfinite(values).all();features[role]=dict(sha256=old.sha(path),shape=list(values.shape),indices_sha256=old.sha(config['train_indices'] if role=='train' else config['query_indices']))
    assert old.sha(config['source_checkpoint'])==config['source_checkpoint_sha256'];old.save(meta_path,dict(configuration=cfg,features=features,encoder_frozen=True,labels_read=False,no_models_trained=True,feature_count=3*len(prep['numeric_indices']),source_checkpoint_sha256=config['source_checkpoint_sha256']));print('207 attention raw features completed '+config['tag'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config');p.add_argument('--preflight-only',action='store_true');a=p.parse_args()
    if a.preflight_only:preflight()
    else:run(old.read(a.config))
