"""Export pooled and individual heads in one frozen243 forward pass; no fitting."""
from pathlib import Path
import argparse,csv,time
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import torch,numpy as np
from attention_bag_worker_v157 import read,save,sha

def main(tag):
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    source=BASE/'outputs/submission_v244/full_neural'
    original=BASE/'outputs/submission_v222/full_tabm'
    out=BASE/'outputs/submission_v244/full_features'
    for name in ['pool','heads']:(out/name).mkdir(parents=True,exist_ok=True)
    m=read(source/'metrics.json');manifest=read(original/'input_manifest.json')
    config=read(original/'training_contract.json');prep=read(original/'preprocessing.json')
    assert sha(source/'best.pt')==m['model_sha256']
    contract=dict(source_model_sha256=m['model_sha256'],source_manifest_sha256=sha(original/'input_manifest.json'),
        extractor_sha256=sha(__file__),base_worker_sha256=sha(BASE/'tabm_worker_v219.py'),no_gradients=True,
        source='243 weighted fine-tuned TabM; raw and old157 inputs unchanged')
    if (out/'heads/manifest.json').exists():
        for name in ['pool','heads']:
            receipt=read(out/name/'manifest.json');assert receipt['configuration']==contract
            assert all(sha(v['path'])==v['sha256'] for v in receipt['features'].values())
        print('Reused244 feature caches '+tag,flush=True);return
    model=cv.network(prep,config)
    model.load_state_dict(torch.load(source/'best.pt',map_location='cpu',weights_only=True)['model'])
    model.eval();captured=[]
    handle=model.backbone.register_forward_hook(lambda module,args,value:captured.append(value.detach()))
    files=dict(pool={},heads={});start=time.monotonic()
    try:
        for role in ['train','test']:
            ref=manifest['files'][role+'_x'];assert sha(ref['path'])==ref['sha256']
            x,c=cv.transform(np.load(ref['path'],mmap_mode='r'),prep)
            pool_parts=[];head_parts=[];prob=[]
            with torch.no_grad():
                for offset in range(0,len(x),2048):
                    captured.clear()
                    logits=model(x[offset:offset+2048],c[offset:offset+2048] if c.shape[1] else None).squeeze(-1)
                    assert len(captured)==1 and captured[0].shape[1:]==(8,128)
                    h=captured[0]
                    pool_parts.append(torch.cat([h.mean(1),h.std(1,unbiased=False)],1).numpy().copy())
                    head_parts.append(h.flatten(1).numpy().copy())
                    prob.append(torch.sigmoid(logits).numpy().mean(1).astype('float64'))
            pooled=np.concatenate(pool_parts);heads=np.concatenate(head_parts)
            blocks=heads.reshape(-1,8,128)
            assert np.allclose(pooled[:,:128],blocks.mean(1),rtol=2e-6,atol=1e-6)
            assert np.allclose(pooled[:,128:],blocks.std(1),rtol=2e-6,atol=1e-6)
            if role=='test':
                with (source/'prediction.csv').open(encoding='utf-8') as stream:
                    expected=np.array([float(v['prediction']) for v in csv.DictReader(stream)])
                assert np.array_equal(np.concatenate(prob),expected)
            for name,array in [('pool',pooled),('heads',heads)]:
                path=out/name/(role+'.npy');np.save(path,array,allow_pickle=False)
                files[name][role]=dict(path=str(path.resolve()),sha256=sha(path),shape=list(array.shape),
                    ids_sha256=manifest['files'][role+'_ids']['sha256'])
            print(dict(tag=tag,role=role,heads=list(heads.shape),seconds=round(time.monotonic()-start,1)),flush=True)
            del x,c,pool_parts,head_parts,pooled,heads,blocks
    finally:handle.remove()
    assert sha(source/'best.pt')==contract['source_model_sha256']
    for name in ['pool','heads']:
        save(out/name/'manifest.json',dict(configuration=contract,features=files[name],source_model_unchanged=True,
            source_probabilities_exactly_replayed=True,pooled_features_cross_checked=True))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--tag',required=True)
    main(parser.parse_args().tag)
