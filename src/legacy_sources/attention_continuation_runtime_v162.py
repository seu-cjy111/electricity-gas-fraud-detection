"""Provenance-aware lower-LR continuation of fold-specific157 networks."""
from pathlib import Path
import sys,subprocess
import numpy as np,pandas as pd
import attention_bag_runtime_v157 as original
BASE=Path(__file__).resolve().parent;PYTHON=original.PYTHON
read=original.read;save=original.save;sha=original.sha
PARAMETERS=dict(architecture='shared_bill_mlp_then_attention_mean_max',hidden=64,embedding=4,positive_weight=4.,
    optimizer='new_AdamW_stage',learning_rate=.0003,weight_decay=.0001,batch_size=256,maximum_epochs=5,early_stopping_patience=2,seed=162,threads=4)
def signature(parameters):
    assert parameters==PARAMETERS
    qa=read('outputs/continuous_search/continuation162_preflight.json');assert qa['passed'] and qa['worker_sha256']==sha('attention_continuation_worker_v162.py')
    old=read('v157_candidate_config.json')['models']['v157_attention_bag'];original.validate(old)
    meta=read('outputs/submission_v157/submission_metadata.json')['models']['v157_attention_bag'];assert sha(meta['path'])==meta['sha256']
    code=['attention_continuation_worker_v162.py','attention_continuation_runtime_v162.py','attention_bag_worker_v157.py','attention_bag_runtime_v157.py']
    code+=list(old['attention_bag_signature']['dependency_code'])
    return dict(version='attention_low_lr_stage_v162',parameters=parameters,code={p:sha(p) for p in dict.fromkeys(code)},
        source_neural_specification=old,source_full_checkpoint=dict(path=meta['path'],sha256=meta['sha256']),
        source_full_metadata_sha256=sha('outputs/submission_v157/submission_metadata.json'),
        source_cv_checkpoint_sha256={tag:sha(BASE/old['folder']/f'{tag}.pt') for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']},
        source_signature=old['attention_bag_signature'],torch_version=qa['torch_version'],numpy_version=qa['numpy_version'],
        stage='Initialize from each fold best weights, reuse its preprocessing, reset AdamW at0.0003; this is a new fine-tuning stage, not optimizer-state continuation.',
        no_validation_gradient=True,include_original_checkpoint_as_epoch_zero=True)
def validate(spec):
    sig=spec['attention_continuation_signature'];assert sig==signature(spec['parameters']);old=sig['source_neural_specification']
    assert spec['kind']=='torch_attention' and spec['columns']==old['columns'] and spec['categorical']==old['categorical'];return sig
def worker(path):subprocess.run([str(PYTHON),'-u','-X','utf8',str(BASE/'attention_continuation_worker_v162.py'),'--config',str(path)],cwd=BASE,check=True,stdout=sys.stdout,stderr=sys.stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
def component(key,spec,rounds,weight,out,inputs,versions,y,train_index,test_index):
    sig=validate(spec);data=BASE/'outputs/v157_attention_arrays'
    for split in ['train','test']:
        manifest=read(data/split/'manifest.json');assert all(sha(data/split/n)==info['sha256'] for n,info in manifest['files'].items())
    assert np.array_equal(np.load(data/'train/client_ids.npy',allow_pickle=False),train_index.to_numpy(dtype=str))
    assert np.array_equal(np.load(data/'test/client_ids.npy',allow_pickle=False),test_index.to_numpy(dtype=str))
    assert np.array_equal(np.load(data/'train/labels.npy',allow_pickle=False),y.to_numpy())
    folder=out/key;folder.mkdir(exist_ok=True);source=sig['source_full_checkpoint']
    cfg=dict(mode='full',folder=str(folder.resolve()),data=str(data/'train'),test_data=str(data/'test'),rounds=int(rounds),model=spec,
        source_checkpoint=source['path'],source_checkpoint_sha256=source['sha256'],learning_rate=PARAMETERS['learning_rate'],
        data_manifest_sha256=sha(data/'train/manifest.json'),test_data_manifest_sha256=sha(data/'test/manifest.json'),inputs=inputs,versions=versions)
    path=folder/'configuration.json'
    if path.exists():assert read(path)==cfg
    else:save(path,cfg)
    model=folder/'full.pt';forecast=folder/'full_predictions.csv';report=folder/'full_metrics.json'
    if not(model.exists() and forecast.exists() and report.exists()):worker(path)
    r=read(report);assert r['rounds']==rounds and r['source_checkpoint_sha256']==source['sha256'] and r['model_sha256']==sha(model) and r['prediction_sha256']==sha(forecast)
    assert r['test_clients']==len(test_index) and r['saved_model_replay_passed']
    frame=pd.read_csv(forecast).set_index('client_id');assert frame.index.is_unique and len(frame)==len(test_index)
    p=frame.loc[test_index,'prediction'].to_numpy();assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    entry=dict(kind='torch_attention',path=str(model.resolve()),sha256=sha(model),rounds=rounds,weight=weight,reuse_source=None,
        attention_continuation_signature=sig,worker_report=dict(path=str(report.resolve()),sha256=sha(report)),
        customer_forecasts=dict(path=str(forecast.resolve()),sha256=sha(forecast)),prediction_transform='sigmoid_customer_logit')
    return p,entry
def verify_component(spec,entry,prediction):
    sig=validate(spec);assert entry['attention_continuation_signature']==sig and sha(entry['path'])==entry['sha256']
    for name in ['worker_report','customer_forecasts']:assert sha(entry[name]['path'])==entry[name]['sha256']
    report=read(entry['worker_report']['path']);assert report['saved_model_replay_passed'] and report['rounds']==entry['rounds'] and report['model_sha256']==entry['sha256']
    assert report['source_checkpoint_sha256']==sig['source_full_checkpoint']['sha256']
    frame=pd.read_csv(entry['customer_forecasts']['path']).set_index('client_id');assert frame.index.is_unique
    assert np.allclose(frame.loc[prediction.index,'prediction'],prediction.to_numpy(),atol=1e-12,rtol=0)
