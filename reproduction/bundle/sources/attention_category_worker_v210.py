"""Frozen attention distributions over varying bill categories; no labels read."""
from pathlib import Path
import argparse,hashlib
import numpy as np,torch
import attention_bag_worker_v157 as old
BASE=Path(__file__).resolve().parent
VARYING=[0,1,2,3,4,8]

def fields(prep):
    names=['fuel','tarif_type','counter_statue','counter_code','reading_remarque','region','category','district','invoice_month'];result=[]
    for j in VARYING:
        buckets=['missing','unknown']+[str(v) for v in prep['vocabularies'][j]]
        result += [f'CAT210_{names[j]}_{stat}_{bucket}' for stat in ['attention_mass','attention_minus_frequency'] for bucket in buckets]
    return result

def statistics(categories,mask,w,prep):
    result=[];count=mask.sum(dim=1).clamp(min=1)
    for j in VARYING:
        masses=[];frequencies=[]
        for k in range(len(prep['vocabularies'][j])+2):
            ok=(categories[:,:,j]==k)&mask;masses.append((w*ok).sum(dim=1));frequencies.append(ok.sum(dim=1)/count)
        mass=torch.stack(masses,dim=1);freq=torch.stack(frequencies,dim=1);result += [mass,mass-freq]
    return torch.cat(result,dim=1)

def extract(model,raw,lookup,indices,prep):
    parts=[];model.eval()
    with torch.no_grad():
        for offset in range(0,len(indices),128):
            x,c,mask=old.batch(raw,lookup,indices[offset:offset+128],prep);h=model.tower(torch.cat([x[mask]]+[layer(c[mask][:,j]) for j,layer in enumerate(model.embeddings)],dim=1));logits=x.new_full(mask.shape,-1e9);logits[mask]=model.attention(h).squeeze(-1);w=torch.softmax(logits,dim=1);parts.append(statistics(c,mask,w,prep).numpy())
            if offset and offset%32768==0:print(dict(category_clients=offset,total=len(indices)),flush=True)
    values=np.concatenate(parts).astype('float32');assert values.shape==(len(indices),len(fields(prep))) and np.isfinite(values).all();return values

def preflight():
    prep=dict(vocabularies=[[0,1] for _ in range(9)]);c=torch.tensor([[[2]*9,[3]*9,[0]*9]]);mask=torch.tensor([[True,True,False]]);w=torch.tensor([[.75,.25,0.]]);v=statistics(c,mask,w,prep);expected=torch.tensor([[0,0,.75,.25,0,0,.25,-.25]*6]);assert torch.allclose(v,expected);assert torch.equal(v,statistics(c[:,[1,0,2]],mask[:,[1,0,2]],w[:,[1,0,2]],prep));print('210 tests passed category mass, attention minus frequency, missing padding and order invariance.',flush=True)

def run(config):
    preflight();torch.set_num_threads(3);torch.use_deterministic_algorithms(True);folder=Path(config['folder']);folder.mkdir(parents=True,exist_ok=True);cfg=dict(config,worker_sha256=old.sha(__file__),source_worker_sha256=old.sha(BASE/'attention_bag_worker_v157.py'),torch_version=str(torch.__version__),numpy_version=np.__version__);cp=folder/'configuration.json'
    if cp.exists():assert old.read(cp)==cfg
    else:old.save(cp,cfg)
    if (folder/'manifest.json').exists():
        m=old.read(folder/'manifest.json');assert all(old.sha(folder/f'{role}.npy')==r['sha256'] for role,r in m['features'].items());print('Reused210 '+config['tag'],flush=True);return
    assert old.sha(config['source_checkpoint'])==config['source_checkpoint_sha256'];saved=torch.load(config['source_checkpoint'],map_location='cpu',weights_only=True);prep=saved['preprocessing'];model=old.network(prep);model.load_state_dict(saved['model']);model.eval();a=np.load(config['train_indices']);b=np.load(config['query_indices']);assert prep['training_client_indices_sha256']==hashlib.sha256(np.asarray(a,dtype='int64').tobytes()).hexdigest();data=Path(config['data']);query=Path(config.get('query_data',config['data']));features={}
    if data==query:assert not np.intersect1d(a,b).size and np.array_equal(a,np.load(saved['configuration']['train_indices'])) and np.array_equal(b,np.load(saved['configuration']['valid_indices']))
    for role,root,ix in [('train',data,a),('valid',query,b)]:
        expected=config['data_manifest_sha256'] if root==data else config['query_data_manifest_sha256'];assert old.sha(root/'manifest.json')==expected;m=old.read(root/'manifest.json');assert all(old.sha(root/name)==m['files'][name]['sha256'] for name in ['features.npy','lookup.npy']);p=folder/f'{role}.npy'
        if not p.exists():
            v=extract(model,np.load(root/'features.npy',mmap_mode='r'),np.load(root/'lookup.npy',mmap_mode='r'),ix,prep)
            with p.with_suffix('.tmp').open('wb') as f:np.save(f,v,allow_pickle=False)
            p.with_suffix('.tmp').replace(p)
        v=np.load(p,mmap_mode='r');assert v.shape==(len(ix),len(fields(prep))) and np.isfinite(v).all();features[role]=dict(sha256=old.sha(p),shape=list(v.shape))
    assert old.sha(config['source_checkpoint'])==config['source_checkpoint_sha256'];old.save(folder/'manifest.json',dict(configuration=cfg,features=features,fields=fields(prep),encoder_frozen=True,labels_read=False,no_models_trained=True,source_checkpoint_sha256=config['source_checkpoint_sha256']));print('210 category fields completed '+config['tag'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);a=p.parse_args();run(old.read(a.config))
