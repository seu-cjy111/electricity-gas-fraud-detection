"""Extract frozen per-customer representations; no labels fitted and no network retrained."""
from pathlib import Path
import argparse,json,hashlib,time
import numpy as np
import torch
from attention_bag_worker_v157 import network,batch,sha,read,save
BASE=Path(__file__).resolve().parent

def extract(checkpoint,data,indices,output,role):
    torch.set_num_threads(4);data=Path(data);output=Path(output);indices_path=Path(indices);checkpoint=Path(checkpoint)
    declared=dict(checkpoint=str(checkpoint.resolve()),checkpoint_sha256=sha(checkpoint),data_manifest_sha256=sha(data/'manifest.json'),
        indices_sha256=sha(indices_path),role=role,extractor_sha256=sha(__file__),network_code_sha256=sha(BASE/'attention_bag_worker_v157.py'),
        torch_version=str(torch.__version__),numpy_version=np.__version__,feature_count=96,
        representation='Input to the first customer-head layer: concatenate learned-attention, masked-mean and masked-max pooled bill vectors.',
        supervised_encoder=True,no_additional_learning=True)
    metadata=Path(str(output)+'.json')
    if output.exists() and metadata.exists():
        old=read(metadata);assert old['configuration']==declared and old['output_sha256']==sha(output);return old
    saved=torch.load(checkpoint,map_location='cpu',weights_only=True);configuration=saved['configuration'];prep=saved['preprocessing']
    assert configuration['worker_sha256']==declared['network_code_sha256'] and configuration['torch_version']==str(torch.__version__) and configuration['numpy_version']==np.__version__
    selected=np.load(indices_path,allow_pickle=False);assert selected.ndim==1 and len(np.unique(selected))==len(selected)
    if role=='train':assert hashlib.sha256(np.asarray(selected,dtype='int64').tobytes()).hexdigest()==prep['training_client_indices_sha256']
    if role=='valid':
        a=np.load(configuration['train_indices'],allow_pickle=False);assert not np.intersect1d(a,selected).size
        assert np.array_equal(selected,np.load(configuration['valid_indices'],allow_pickle=False))
    if role=='test':assert configuration.get('mode')=='full' and read(data/'manifest.json')['specification']['split']=='test'
    raw=np.load(data/'features.npy',mmap_mode='r',allow_pickle=False);lookup=np.load(data/'lookup.npy',mmap_mode='r',allow_pickle=False)
    model=network(prep);model.load_state_dict(saved['model']);model.eval();collected=[];logits=[]
    def capture(module,args):collected.append(args[0].detach().cpu().numpy().copy())
    handle=model.head[0].register_forward_pre_hook(capture)
    with torch.no_grad():
        for offset in range(0,len(selected),512):logits.append(model(*batch(raw,lookup,selected[offset:offset+512],prep)).cpu().numpy().copy())
    handle.remove();values=np.concatenate(collected);assert values.shape==(len(selected),96) and np.isfinite(values).all()
    reconstructed=[]
    with torch.no_grad():
        for offset in range(0,len(values),512):reconstructed.append(model.head(torch.from_numpy(values[offset:offset+512])).squeeze(-1).numpy())
    assert np.allclose(np.concatenate(logits),np.concatenate(reconstructed),rtol=0,atol=1e-6)
    output.parent.mkdir(parents=True,exist_ok=True);temp=Path(str(output)+'.tmp')
    with temp.open('wb') as stream:np.save(stream,values,allow_pickle=False)
    temp.replace(output);result=dict(configuration=declared,shape=list(values.shape),output_sha256=sha(output),head_logit_reconstruction_passed=True,no_training_performed=True)
    save(metadata,result);print(json.dumps(dict(representation_saved=str(output),shape=result['shape'],no_training_performed=True)),flush=True);return result

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--checkpoint',required=True);parser.add_argument('--data',required=True);parser.add_argument('--indices',required=True);parser.add_argument('--output',required=True);parser.add_argument('--role',choices=['train','valid','test'],required=True);a=parser.parse_args()
    extract(a.checkpoint,a.data,a.indices,a.output,a.role)
