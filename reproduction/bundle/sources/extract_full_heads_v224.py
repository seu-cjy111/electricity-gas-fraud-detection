"""All frozen head coordinates for full train/test; no gradient or fitting."""
from pathlib import Path
import sys,csv
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import numpy as np,torch
from attention_bag_worker_v157 import read,save,sha
def main():
    torch.set_num_threads(4);torch.set_num_interop_threads(1);source=BASE/'outputs/submission_v222/full_tabm';out=BASE/'outputs/submission_v224/full_heads';out.mkdir(parents=True,exist_ok=True);m=read(source/'metrics.json');manifest=read(source/'input_manifest.json');assert sha(source/'full.pt')==m['model_sha256'];contract=dict(source_model_sha256=m['model_sha256'],input_manifest_sha256=sha(source/'input_manifest.json'),extractor_sha256=sha(__file__),no_gradients=True,no_test_labels=True)
    if (out/'manifest.json').exists():
        old=read(out/'manifest.json');assert old['configuration']==contract and all(sha(v['path'])==v['sha256'] for v in old['features'].values());return
    saved=torch.load(source/'full.pt',map_location='cpu',weights_only=True);model=cv.network(saved['preprocessing'],saved['configuration']);model.load_state_dict(saved['model']);model.eval();captured=[];hook=model.backbone.register_forward_hook(lambda module,args,value:captured.append(value.detach()));files={}
    try:
        for role in ['train','test']:
            ref=manifest['files'][role+'_x'];assert sha(ref['path'])==ref['sha256'];x,c=cv.transform(np.load(ref['path'],mmap_mode='r'),saved['preprocessing']);parts=[];prob=[]
            with torch.no_grad():
                for offset in range(0,len(x),2048):
                    captured.clear();logits=model(x[offset:offset+2048],c[offset:offset+2048] if c.shape[1] else None).squeeze(-1);h=captured[0];assert h.shape[1:]==(8,128);parts.append(h.flatten(1).numpy().copy());prob.append(torch.sigmoid(logits).numpy().mean(axis=1).astype('float64'))
            z=np.concatenate(parts);p=out/f'{role}.npy';np.save(p,z,allow_pickle=False);files[role]=dict(path=str(p.resolve()),sha256=sha(p),shape=list(z.shape));old=np.load(BASE/'outputs/submission_v222/full_frozen_features'/f'{role}.npy');blocks=z.reshape(-1,8,128);assert np.allclose(old[:,:128],blocks.mean(axis=1),rtol=2e-6,atol=1e-6) and np.allclose(old[:,128:],blocks.std(axis=1),rtol=2e-6,atol=1e-6)
            if role=='test':
                with (source/'customer_forecasts.csv').open(encoding='utf-8') as stream:expected=np.array([float(v['prediction']) for v in csv.DictReader(stream)])
                assert np.array_equal(np.concatenate(prob),expected)
            print(dict(full_head_role=role,shape=list(z.shape)),flush=True);del x,c,z,parts,old,blocks
    finally:hook.remove()
    assert sha(source/'full.pt')==m['model_sha256'];save(out/'manifest.json',dict(configuration=contract,features=files,source_model_unchanged=True,source_probabilities_exactly_replayed=True))
if __name__=='__main__':main()
