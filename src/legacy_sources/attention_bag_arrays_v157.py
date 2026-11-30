"""Export existing sampled bill inputs to version-neutral NumPy files, no learning."""
from pathlib import Path
import json,gc
import numpy as np,pandas as pd
from v18_support import digest,read_json,save_json
import seasonal_bill_inputs_v152 as module
BASE=Path(__file__).resolve().parent;OUT=BASE/'outputs/v157_attention_arrays'

def export(split):
    assert split in ['train','test'];folder=OUT/split;folder.mkdir(parents=True,exist_ok=True)
    upstream=module.OUT/f'{split}_manifest.json';assert upstream.exists()
    specification=dict(split=split,exporter_sha256=digest(__file__),upstream_manifest_sha256=digest(upstream),
        labels_source_sha256=digest(BASE/'train/client_train.csv') if split=='train' else None,
        arrays='Float32 raw bill fields plus int32 customer/slot lookup; no standardization or label-derived fields.',
        numpy_format='np.save standard numeric/unicode arrays; no pickle or NumPy2 StringDType.')
    guard=folder/'manifest.json'
    if guard.exists():
        old=read_json(guard);assert old['specification']==specification
        assert all((folder/name).stat().st_size==info['size'] for name,info in old['files'].items())
        return folder
    data=module.load(split);columns=list(data['features']);raw=data['features'].to_numpy(dtype='float32',copy=False)
    assert not np.isinf(raw).any();n=len(data['client_index']);lookup=np.full((n,64),-1,dtype='int32')
    assert data['slot'].min()>=0 and data['slot'].max()<64
    lookup[data['cid'],data['slot']]=np.arange(len(raw),dtype='int32');assert (lookup>=0).any(axis=1).all()
    items=dict(features=raw,lookup=lookup,client_ids=np.asarray(data['client_index'],dtype='U'))
    if split=='train':
        labels=pd.read_csv(BASE/'train/client_train.csv',usecols=['client_id','target']).set_index('client_id').loc[data['client_index'],'target'].to_numpy(dtype='float32')
        assert np.isin(labels,[0,1]).all();items['labels']=labels
    files={}
    for name,array in items.items():
        path=folder/f'{name}.npy';temp=folder/f'{name}.npy.tmp'
        with temp.open('wb') as stream:np.save(stream,array,allow_pickle=False)
        temp.replace(path);files[path.name]=dict(sha256=digest(path),size=path.stat().st_size,shape=list(array.shape),dtype=str(array.dtype))
    manifest=dict(specification=specification,columns=columns,categorical=module.CATEGORICAL,files=files,clients=n,bills=len(raw),labels_used_as_features=False)
    save_json(guard,manifest);del data,raw,lookup,items;gc.collect();print(f'Attention arrays prepared: {split}, {n} customers.',flush=True);return folder

if __name__=='__main__':
    import sys
    export(sys.argv[1] if len(sys.argv)>1 else 'train')
