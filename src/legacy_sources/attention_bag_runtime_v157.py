"""Explicit external-Python runtime for the independently versioned attention model."""
from pathlib import Path
import json,hashlib,subprocess,sys
import numpy as np,pandas as pd
BASE=Path(__file__).resolve().parent
PYTHON=Path('C:/Users/86158/anaconda3/envs/calculate/python.exe')
PARAMETERS=dict(architecture='shared_bill_mlp_then_attention_mean_max',hidden=64,embedding=4,positive_weight=4.,
    optimizer='AdamW',learning_rate=.001,weight_decay=.0001,batch_size=256,maximum_epochs=8,early_stopping_patience=3,seed=157,threads=4)
def read(p):return json.loads((BASE/p).read_text(encoding='utf-8-sig'))
def sha(p):
    h=hashlib.sha256()
    with (BASE/p).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()
def save(p,value):
    p=BASE/p;p.parent.mkdir(parents=True,exist_ok=True);temp=p.with_name(p.name+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');temp.replace(p)

def signature(parameters):
    assert parameters==PARAMETERS
    qa=read('outputs/continuous_search/attention157_preflight.json');assert qa['passed'] and qa['worker_sha256']==sha('attention_bag_worker_v157.py')
    source=read('v122_candidate_config.json')['models']['v122_extension_bag']['extension_bag_signature']
    dependencies=list(source['dependency_code'])+['bill_window_inputs_v122.py','monthly_profile_features_v148.py','seasonal_bill_inputs_v152.py','attention_bag_arrays_v157.py','attention_bag_worker_v157.py']
    package=PYTHON.parent/'Lib/site-packages'
    return dict(version='customer_attention_bag_v157',parameters=parameters,worker_python=str(PYTHON),worker_python_sha256=sha(PYTHON),
        worker_sha256=sha('attention_bag_worker_v157.py'),runtime_sha256=sha(__file__),dependency_code={p:sha(p) for p in dict.fromkeys(dependencies)},
        torch_version=qa['torch_version'],numpy_version=qa['numpy_version'],
        library_version_files={str(p):sha(p) for p in [package/'torch/version.py',package/'numpy/version.py']},
        train_array_manifest_sha256=sha('outputs/v157_attention_arrays/train/manifest.json'),test_array_manifest_sha256=sha('outputs/v157_attention_arrays/test/manifest.json'),
        source_train_manifest_sha256=sha('outputs/v152_seasonal_bill_inputs/train_manifest.json'),source_test_manifest_sha256=sha('outputs/v152_seasonal_bill_inputs/test_manifest.json'),
        loss='One weighted binary customer loss, never duplicate a fraud label into independent bill losses.',
        preprocessing='Fit medians, 10/90 scales and categorical vocabulary on sampled training-fold bills only; unknown categories get a distinct bucket.',
        pooling='Learned bill attention plus masked mean and maximum; padding never contributes.',prediction='sigmoid_customer_logit')

def validate(spec):
    sig=spec['attention_bag_signature'];assert sig==signature(spec['parameters'])
    manifest=read('outputs/v157_attention_arrays/train/manifest.json');assert spec['kind']=='torch_attention' and spec['columns']==manifest['columns'] and spec['categorical']==manifest['categorical']
    return sig

def worker(config_path):
    subprocess.run([str(PYTHON),'-u','-X','utf8',str(BASE/'attention_bag_worker_v157.py'),'--config',str(config_path)],cwd=BASE,
        check=True,stdout=sys.stdout,stderr=sys.stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def component(key,spec,rounds,weight,out,inputs,versions,y,train_index,test_index):
    sig=validate(spec);data=BASE/'outputs/v157_attention_arrays';train_ids=np.load(data/'train/client_ids.npy',allow_pickle=False);test_ids=np.load(data/'test/client_ids.npy',allow_pickle=False)
    for split in ['train','test']:
        manifest=read(data/split/'manifest.json')
        assert all(sha(data/split/name)==info['sha256'] for name,info in manifest['files'].items())
    assert np.array_equal(train_ids,train_index.to_numpy(dtype=str)) and np.array_equal(test_ids,test_index.to_numpy(dtype=str))
    assert np.array_equal(np.load(data/'train/labels.npy',allow_pickle=False),y.to_numpy())
    folder=out/key;folder.mkdir(exist_ok=True)
    config=dict(mode='full',folder=str(folder.resolve()),data=str(data/'train'),test_data=str(data/'test'),rounds=rounds,model=spec,
        data_manifest_sha256=sig['train_array_manifest_sha256'],test_data_manifest_sha256=sig['test_array_manifest_sha256'],inputs=inputs,versions=versions)
    path=folder/'configuration.json'
    if path.exists():assert read(path)==config
    else:save(path,config)
    model_path=folder/'full.pt';prediction_path=folder/'full_predictions.csv';report_path=folder/'full_metrics.json'
    if not(model_path.exists() and prediction_path.exists() and report_path.exists()):worker(path)
    report=read(report_path);assert report['rounds']==rounds and report['model_sha256']==sha(model_path) and report['prediction_sha256']==sha(prediction_path)
    assert report['test_clients']==len(test_index) and report['saved_model_replay_passed']
    assert report['torch_version']==sig['torch_version'] and report['numpy_version']==sig['numpy_version']
    frame=pd.read_csv(prediction_path).set_index('client_id');assert frame.index.is_unique and len(frame)==len(test_index)
    p=frame.loc[test_index,'prediction'].to_numpy();assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
    entry=dict(kind='torch_attention',path=str(model_path.resolve()),sha256=sha(model_path),rounds=rounds,weight=weight,reuse_source=None,
        attention_bag_signature=sig,worker_report=dict(path=str(report_path.resolve()),sha256=sha(report_path)),
        customer_forecasts=dict(path=str(prediction_path.resolve()),sha256=sha(prediction_path)),prediction_transform='sigmoid_customer_logit')
    return p,entry

def verify_component(spec,entry,prediction):
    sig=validate(spec);assert entry['attention_bag_signature']==sig and sha(entry['path'])==entry['sha256']
    assert sha(entry['worker_report']['path'])==entry['worker_report']['sha256'] and sha(entry['customer_forecasts']['path'])==entry['customer_forecasts']['sha256']
    report=read(entry['worker_report']['path']);assert report['saved_model_replay_passed'] and report['model_sha256']==entry['sha256'] and report['rounds']==entry['rounds']
    frame=pd.read_csv(BASE/entry['customer_forecasts']['path']).set_index('client_id');assert frame.index.is_unique
    assert np.allclose(frame.loc[prediction.index,'prediction'],prediction.to_numpy(),rtol=0,atol=1e-12)
