"""Extract all8 frozen128-dimensional heads, without another neural fit."""
from pathlib import Path
import argparse,csv,time
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import torch,numpy as np
from attention_bag_worker_v157 import read,save,sha
def main(tag):
    torch.set_num_threads(4);torch.set_num_interop_threads(1);source=BASE/'outputs/v219_tabm'/tag;out=BASE/'outputs/v224_head_features'/tag;out.mkdir(parents=True,exist_ok=True);m=read(source/'metrics.json');manifest=read(source/'input_manifest.json');config=read(source/'training_configuration.json');prep=read(source/'preprocessing.json');assert sha(source/'best.pt')==m['model_sha256'];contract=dict(source_model_sha256=m['model_sha256'],source_manifest_sha256=sha(source/'input_manifest.json'),extractor_sha256=sha(__file__),cv_worker_sha256=sha(BASE/'tabm_worker_v219.py'),columns='head-major:8 heads x128 backbone units',no_gradients=True)
    if (out/'manifest.json').exists():
        old=read(out/'manifest.json');assert old['configuration']==contract and all(sha(v['path'])==v['sha256'] for v in old['features'].values());print('Reused individual TabM heads '+tag,flush=True);return
    saved=torch.load(source/'best.pt',map_location='cpu',weights_only=True);model=cv.network(prep,config);model.load_state_dict(saved['model']);model.eval();captured=[];handle=model.backbone.register_forward_hook(lambda module,args,value:captured.append(value.detach()));files={};start=time.monotonic()
    try:
        for role in ['train','valid']:
            ref=manifest['files'][role+'_x'];assert sha(ref['path'])==ref['sha256'];x,c=cv.transform(np.load(ref['path'],mmap_mode='r'),prep);parts=[];prob=[]
            with torch.no_grad():
                for offset in range(0,len(x),2048):
                    captured.clear();logits=model(x[offset:offset+2048],c[offset:offset+2048] if c.shape[1] else None).squeeze(-1);assert len(captured)==1 and captured[0].shape[1:]==(8,128);h=captured[0];parts.append(h.flatten(1).numpy().copy());prob.append(torch.sigmoid(logits).numpy().mean(axis=1).astype('float64'))
            z=np.concatenate(parts);assert z.shape==(len(x),1024) and np.isfinite(z).all();p=out/f'{role}.npy';np.save(p,z,allow_pickle=False);files[role]=dict(path=str(p.resolve()),sha256=sha(p),shape=list(z.shape),ids_sha256=manifest['files'][role+'_ids']['sha256'])
            old=np.load(BASE/'outputs/v222_tabm_features'/tag/f'{role}.npy',mmap_mode='r');blocks=z.reshape(-1,8,128);mean=blocks.mean(axis=1);std=blocks.std(axis=1);assert np.allclose(old[:,:128],mean,rtol=2e-6,atol=1e-6) and np.allclose(old[:,128:],std,rtol=2e-6,atol=1e-6)
            if role=='valid':
                with (source/'prediction.csv').open(encoding='utf-8') as stream:expected=np.array([float(v['prediction']) for v in csv.DictReader(stream)])
                assert np.array_equal(np.concatenate(prob),expected)
            print(dict(tag=tag,role=role,shape=list(z.shape),elapsed_seconds=round(time.monotonic()-start,1)),flush=True);del x,c,z,parts,old,blocks,mean,std
    finally:handle.remove()
    assert sha(source/'best.pt')==m['model_sha256'];save(out/'manifest.json',dict(configuration=contract,features=files,source_model_unchanged=True,source_probabilities_exactly_replayed=True,pooled_features_cross_checked=True))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--tag',required=True);args=p.parse_args();main(args.tag)
