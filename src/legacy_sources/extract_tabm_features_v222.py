"""Frozen219 backbone mean/std features; no gradients and no parameter changes."""
from pathlib import Path
import argparse,time
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import numpy as np,torch
from attention_bag_worker_v157 import read,save,sha
def main(tag):
    torch.set_num_threads(4);torch.set_num_interop_threads(1);source=BASE/'outputs/v219_tabm'/tag;out=BASE/'outputs/v222_tabm_features'/tag;out.mkdir(parents=True,exist_ok=True);metrics=read(source/'metrics.json');manifest=read(source/'input_manifest.json');cfg=read(source/'training_configuration.json');prep=read(source/'preprocessing.json');assert sha(source/'best.pt')==metrics['model_sha256'];contract=dict(tag=tag,source_model_sha256=sha(source/'best.pt'),source_input_manifest_sha256=sha(source/'input_manifest.json'),source_preprocessing_sha256=sha(source/'preprocessing.json'),extractor_sha256=sha(__file__),cv_worker_sha256=sha(BASE/'tabm_worker_v219.py'),representation='128 mean and128 population std over8 frozen TabM backbone heads',supervised_encoder_outer_query_used_only_for_epoch_selection=True,no_gradients=True)
    if (out/'manifest.json').exists():
        old=read(out/'manifest.json');assert old['configuration']==contract and all(sha(v['path'])==v['sha256'] for v in old['features'].values());print('Reused frozen219 representations '+tag,flush=True);return
    checkpoint=torch.load(source/'best.pt',map_location='cpu',weights_only=True);model=cv.network(prep,cfg);model.load_state_dict(checkpoint['model']);model.eval();captured=[];handle=model.backbone.register_forward_hook(lambda module,args,value:captured.append(value.detach()));files={};start=time.monotonic()
    try:
        for role in ['train','valid']:
            item=manifest['files'][role+'_x'];assert sha(item['path'])==item['sha256'];raw=np.load(item['path'],mmap_mode='r');x,c=cv.transform(raw,prep);parts=[];prob=[]
            with torch.no_grad():
                for offset in range(0,len(x),2048):
                    captured.clear();logits=model(x[offset:offset+2048],c[offset:offset+2048] if c.shape[1] else None).squeeze(-1);assert len(captured)==1;h=captured[0];assert h.shape[1:]==(8,128);features=torch.cat([h.mean(dim=1),h.std(dim=1,unbiased=False)],dim=1);parts.append(features.numpy());prob.append(torch.sigmoid(logits).numpy().mean(axis=1).astype('float64'))
            z=np.concatenate(parts);assert z.shape==(len(x),256) and np.isfinite(z).all();p=out/f'{role}.npy';np.save(p,z,allow_pickle=False);files[role]=dict(path=str(p.resolve()),sha256=sha(p),shape=list(z.shape),ids_sha256=manifest['files'][role+'_ids']['sha256'])
            if role=='valid':
                import csv
                with (source/'prediction.csv').open(encoding='utf-8') as stream:old=np.array([float(v['prediction']) for v in csv.DictReader(stream)])
                assert np.array_equal(np.concatenate(prob),old)
            print(dict(tag=tag,role=role,representation_shape=list(z.shape),elapsed_seconds=round(time.monotonic()-start,1)),flush=True)
    finally:handle.remove()
    assert sha(source/'best.pt')==contract['source_model_sha256'];save(out/'manifest.json',dict(configuration=contract,features=files,source_probabilities_exactly_replayed=True,source_model_unchanged=True,elapsed_seconds=round(time.monotonic()-start,1)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tag',required=True);args=parser.parse_args();main(args.tag)
