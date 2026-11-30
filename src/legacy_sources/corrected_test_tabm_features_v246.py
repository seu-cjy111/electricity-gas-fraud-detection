"""Frozen old/new full TabM inference on verified corrected test inputs; no training."""
from pathlib import Path
import argparse,csv,time
BASE=Path(__file__).resolve().parent
import tabm_worker_v219 as cv
import numpy as np,torch
from attention_bag_worker_v157 import read,save,sha

def main(variant):
    torch.set_num_threads(4);torch.set_num_interop_threads(1)
    root=BASE/'outputs/v246_corrected_inference';out=root/variant;out.mkdir(parents=True,exist_ok=True)
    original=BASE/'outputs/submission_v222/full_tabm'
    receipt=read(root/'input_receipt.json');assert sha(root/'test_x.npy')==receipt['corrected_test_array_sha256']
    config=read(original/'training_contract.json');prep=read(original/'preprocessing.json')
    source=original if variant=='original222' else BASE/'outputs/submission_v244/full_neural'
    filename='full.pt' if variant=='original222' else 'best.pt'
    source_metrics=read(source/'metrics.json')
    assert sha(source/filename)==source_metrics['model_sha256']
    contract=dict(model_sha256=source_metrics['model_sha256'],input_receipt_sha256=sha(root/'input_receipt.json'),
        corrected_input_sha256=receipt['corrected_test_array_sha256'],worker_sha256=sha(__file__),
        source_preprocessing_sha256=sha(original/'preprocessing.json'),no_training=True)
    path=out/'manifest.json'
    if path.exists():
        m=read(path);assert m['configuration']==contract
        assert all(sha(v['path'])==v['sha256'] for v in m['files'].values())
        return
    model=cv.network(prep,config)
    model.load_state_dict(torch.load(source/filename,map_location='cpu',weights_only=True)['model']);model.eval()
    m=read(original/'input_manifest.json');raw=np.load(m['files']['test_x']['path'],mmap_mode='r')
    x,c=cv.transform(raw[:2048],prep);before,_=cv.predict(model,x,c)
    forecast=source/('customer_forecasts.csv' if variant=='original222' else 'prediction.csv')
    expected=[]
    with forecast.open(encoding='utf-8') as stream:
        for row in csv.DictReader(stream):
            expected.append(float(row['prediction']))
            if len(expected)==len(x):break
    assert np.array_equal(before,expected)
    x,c=cv.transform(np.load(root/'test_x.npy',mmap_mode='r'),prep)
    captured=[];handle=model.backbone.register_forward_hook(lambda module,args,value:captured.append(value.detach()))
    pooled=[];heads=[];prob=[];start=time.monotonic()
    try:
        with torch.no_grad():
            for offset in range(0,len(x),2048):
                captured.clear();logits=model(x[offset:offset+2048],c[offset:offset+2048] if c.shape[1] else None).squeeze(-1)
                assert len(captured)==1 and captured[0].shape[1:]==(8,128)
                h=captured[0]
                pooled.append(torch.cat([h.mean(1),h.std(1,unbiased=False)],1).numpy().copy())
                heads.append(h.flatten(1).numpy().copy())
                prob.append(torch.sigmoid(logits).numpy().mean(1))
    finally:handle.remove()
    arrays=dict(pool=np.concatenate(pooled),heads=np.concatenate(heads),probability=np.concatenate(prob))
    files={}
    for name,array in arrays.items():
        p=out/(name+'.npy');np.save(p,array,allow_pickle=False)
        files[name]=dict(path=str(p.resolve()),sha256=sha(p),shape=list(array.shape))
    assert sha(source/filename)==contract['model_sha256']
    save(path,dict(configuration=contract,files=files,old_input_prediction_replayed_exactly=True,
        no_gradients=True,source_model_unchanged=True,seconds=round(time.monotonic()-start,1)))
    print(dict(variant=variant,corrected_test_features_exported=True,seconds=round(time.monotonic()-start,1)),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--variant',choices=['original222','weighted244'],required=True)
    main(parser.parse_args().variant)
