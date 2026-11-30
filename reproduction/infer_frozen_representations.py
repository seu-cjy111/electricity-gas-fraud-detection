"""Inference ONLY: recompute original supervised representations on rebuilt inputs.

Run with the original calculate environment (NumPy1.25.2/Torch2.14.1+cpu).
No optimizer, loss, backward, fit, or historical feature-array access is used.
"""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import time


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--role',choices=['train','test'],required=True)
    ap.add_argument('--kind',choices=['attention','tabm222','tabm244'],required=True)
    ap.add_argument('--corrected-test',action='store_true')
    a=ap.parse_args();work=a.work.resolve();here=Path(__file__).resolve().parent
    boot=json.loads((work/'bootstrap_manifest.json').read_text(encoding='utf-8'));old=Path(boot['workspace']).resolve()
    sys.path=[str(work),str(here)]+[v for v in sys.path if Path(v or '.').resolve()!=old]
    os.chdir(work)

    def guard(event,args):
        if event=='open' and args and not isinstance(args[0],int):
            try:p=Path(args[0]).resolve()
            except (TypeError,ValueError,OSError):return
            if p.is_relative_to(old/'outputs') and not p.is_relative_to(work):
                if p.suffix in ['.py','.pyc'] and p.is_relative_to(here):return
                raise RuntimeError('Frozen inference may not read historical outputs: '+str(p))
    sys.dont_write_bytecode=True
    sys.addaudithook(guard)
    import numpy as np
    import torch
    from stream_npy import NpyRows
    assert np.__version__=='1.25.2' and str(torch.__version__)=='2.14.1+cpu'
    torch.set_num_threads(4)
    torch.use_deterministic_algorithms(True)
    assets=work/'frozen_assets';manifest=json.loads((assets/'manifest.json').read_text(encoding='utf-8'))

    def sha(p):
        h=hashlib.sha256()
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        return h.hexdigest()

    def asset(key):
        ref=manifest['files'][key];p=work/ref['path'];assert sha(p)==ref['sha256'];return p

    assert not a.corrected_test or (a.role=='test' and a.kind!='attention')
    role_name=a.role+('_corrected' if a.corrected_test else '')
    out=work/'rebuilt_representations'/a.kind/role_name;out.mkdir(parents=True,exist_ok=True)
    if (out/'manifest.json').exists():
        existing=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
        assert all(sha(out/name)==d['sha256'] for name,d in existing['files'].items())
        print('Reused previously regenerated frozen representations.',flush=True);return
    def progress(start,total):
        v=dict(phase='frozen_inference',kind=a.kind,role=a.role,clients=start,total=total,time=time.strftime('%Y-%m-%d %H:%M:%S'))
        (work/'raw_build_progress.json').write_text(json.dumps(v),encoding='utf-8');print(json.dumps(v),flush=True)

    if a.kind=='attention':
        import attention_bag_worker_v157 as attention
        import attention_raw_worker_v207 as numeric
        import attention_category_worker_v210 as categorical
        import bill_reconstruction_worker_v206 as reconstruction
        path=asset('outputs/submission_v157/v157_attention_bag/full.pt')
        saved=torch.load(path,map_location='cpu',weights_only=True);prep=saved['preprocessing']
        model=attention.network(prep);model.load_state_dict(saved['model']);model.eval()
        decoder_saved=torch.load(asset('outputs/submission_v212/decoder/decoder.pt'),map_location='cpu',weights_only=True)
        decoder=reconstruction.decoder(len(prep['numeric_indices']));decoder.load_state_dict(decoder_saved['model']);decoder.eval()
        data=work/'rebuilt_bill_inputs/attention157'/a.role
        raw=np.load(data/'features.npy',mmap_mode='r');lookup=np.load(data/'lookup.npy',mmap_mode='r')
        count=len(lookup)
        writers={name:NpyRows(out/(name+'.npy'),width) for name,width in [
            ('NN159',96),('RECON206',2*len(prep['numeric_indices'])),
            ('RAW207',3*len(prep['numeric_indices'])),('CAT210',len(categorical.fields(prep))) ]}
        captured=[]
        handle=model.head[0].register_forward_pre_hook(lambda module,args:captured.append(args[0].detach().numpy().copy()))
        with torch.no_grad():
            for start in range(0,count,512):
                ids=np.arange(start,min(start+512,count),dtype='int64');captured.clear()
                model(*attention.batch(raw,lookup,ids,prep));assert len(captured)==1
                writers['NN159'].append(captured[0])
                if start%32768==0:progress(start,count)
        handle.remove()
        for start in range(0,count,128):
            ids=np.arange(start,min(start+128,count),dtype='int64')
            writers['RECON206'].append(reconstruction.auxiliary(model,decoder,raw,lookup,ids,prep))
            writers['RAW207'].append(numeric.extract(model,raw,lookup,ids,prep))
            writers['CAT210'].append(categorical.extract(model,raw,lookup,ids,prep))
            if start%32768==0:progress(start,count)
        for writer in writers.values():writer.finish()
        source_weights=[str(path),str(asset('outputs/submission_v212/decoder/decoder.pt'))]
        cfg206=json.loads(asset('outputs/submission_v212/candidate_configuration.json').read_text(encoding='utf-8'))
        cfg207=json.loads(asset('outputs/submission_v207/candidate_configuration.json').read_text(encoding='utf-8'))
        output_columns=dict(NN159=[f'NN159_attention_{j:03d}' for j in range(96)],
            RECON206=cfg206['model']['bill_reconstruction_signature']['fields'],
            RAW207=cfg207['model']['attention_raw_signature']['fields'],CAT210=categorical.fields(prep))
    else:
        import tabm_worker_v219 as tabm
        original=asset('outputs/submission_v222/full_tabm/full.pt')
        prep=json.loads(asset('outputs/submission_v222/full_tabm/preprocessing.json').read_text(encoding='utf-8'))
        cfg=json.loads(asset('outputs/submission_v222/full_tabm/training_contract.json').read_text(encoding='utf-8'))
        selected=original if a.kind=='tabm222' else asset('outputs/submission_v244/full_neural/best.pt')
        saved=torch.load(selected,map_location='cpu',weights_only=True)
        model=tabm.network(prep,cfg);model.load_state_dict(saved['model']);model.eval()
        raw=np.load(work/'assembled_base356'/(role_name+'.npy'),mmap_mode='r');count=len(raw)
        pool=NpyRows(out/'pool.npy',256);heads=NpyRows(out/'heads.npy',1024)
        probability=NpyRows(out/'probability.npy',1)
        captured=[];handle=model.backbone.register_forward_hook(lambda m,args,value:captured.append(value.detach()))
        with torch.no_grad():
            for start in range(0,count,2048):
                x,c=tabm.transform(raw[start:start+2048],prep);captured.clear()
                logits=model(x,c if c.shape[1] else None).squeeze(-1)
                assert len(captured)==1 and captured[0].shape[1:]==(8,128)
                h=captured[0]
                pool.append(torch.cat([h.mean(1),h.std(1,unbiased=False)],1).numpy())
                heads.append(h.flatten(1).numpy());probability.append(torch.sigmoid(logits).numpy().mean(1)[:,None])
                if start%32768==0:progress(start,count)
        handle.remove();pool.finish();heads.finish();probability.finish();source_weights=[str(selected)]
        output_columns=None
    files={p.name:dict(sha256=sha(p),shape=list(np.load(p,mmap_mode='r').shape)) for p in out.glob('*.npy')}
    report=dict(kind=a.kind,role=a.role,files=files,source_weights=source_weights,
                source='freshly rebuilt raw-platform inputs',historical_feature_arrays_read=False,
                output_columns=output_columns,
                torch_version=str(torch.__version__),numpy_version=np.__version__,no_training=True)
    (out/'manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    progress(count,count)


if __name__=='__main__':main()
