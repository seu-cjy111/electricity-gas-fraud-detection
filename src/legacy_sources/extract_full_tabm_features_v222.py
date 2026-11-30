"""Frozen full TabM representation, with no test labels and probability replay."""
from pathlib import Path
import argparse,time,csv
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import numpy as np,torch
from attention_bag_worker_v157 import read,save,sha
def main(source,out):
    torch.set_num_threads(4);torch.set_num_interop_threads(1);out.mkdir(parents=True,exist_ok=True);m=read(source/'metrics.json');manifest=read(source/'input_manifest.json');assert sha(source/'full.pt')==m['model_sha256'];saved=torch.load(source/'full.pt',map_location='cpu',weights_only=True);config=saved['configuration'];prep=saved['preprocessing'];contract=dict(source=str(source.resolve()),source_model_sha256=sha(source/'full.pt'),source_input_manifest_sha256=sha(source/'input_manifest.json'),extractor_sha256=sha(__file__),cv_extractor_sha256=sha(BASE/'extract_tabm_features_v222.py'),representation='128 mean and128 population std over8 frozen backbone heads',no_gradients=True,no_test_labels=True)
    if (out/'manifest.json').exists():
        old=read(out/'manifest.json');assert old['configuration']==contract and all(sha(v['path'])==v['sha256'] for v in old['features'].values());print('Reused full TabM representations',flush=True);return
    model=cv.network(prep,config);model.load_state_dict(saved['model']);model.eval();captured=[];handle=model.backbone.register_forward_hook(lambda module,args,value:captured.append(value.detach()));files={};start=time.monotonic()
    try:
        for role in ['train','test']:
            ref=manifest['files'][role+'_x'];assert sha(ref['path'])==ref['sha256'];x,c=cv.transform(np.load(ref['path'],mmap_mode='r'),prep);parts=[];prob=[]
            with torch.no_grad():
                for offset in range(0,len(x),2048):
                    captured.clear();logits=model(x[offset:offset+2048],c[offset:offset+2048] if c.shape[1] else None).squeeze(-1);assert len(captured)==1 and captured[0].shape[1:]==(8,128);h=captured[0];parts.append(torch.cat([h.mean(dim=1),h.std(dim=1,unbiased=False)],dim=1).numpy());prob.append(torch.sigmoid(logits).numpy().mean(axis=1).astype('float64'))
            z=np.concatenate(parts);assert z.shape==(len(x),256) and np.isfinite(z).all();p=out/f'{role}.npy';np.save(p,z,allow_pickle=False);files[role]=dict(path=str(p.resolve()),sha256=sha(p),shape=list(z.shape),ids_sha256=manifest['files'][role+'_ids']['sha256'])
            if role=='test':
                with (source/'customer_forecasts.csv').open(encoding='utf-8') as stream:old=np.array([float(v['prediction']) for v in csv.DictReader(stream)])
                assert np.array_equal(np.concatenate(prob),old)
            print(dict(role=role,shape=list(z.shape),elapsed_seconds=round(time.monotonic()-start,1)),flush=True)
    finally:handle.remove()
    assert sha(source/'full.pt')==contract['source_model_sha256'];save(out/'manifest.json',dict(configuration=contract,features=files,source_probabilities_exactly_replayed=True,source_model_unchanged=True))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--source',type=Path,required=True);parser.add_argument('--out',type=Path,required=True);args=parser.parse_args();main(args.source,args.out)
