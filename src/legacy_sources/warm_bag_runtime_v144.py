"""Full two-stage bag training from the verified public122 prefix."""
from pathlib import Path
import gc,json,hashlib
import numpy as np
import pandas as pd
import lightgbm as lgb
from weighted_customer_objective_v144 import WeightedCustomerObjective
from refined_bag_objective_v129 import risk

BASE=Path(__file__).resolve().parent
def read(p):return json.loads((BASE/p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256((BASE/p).read_bytes()).hexdigest()


def signature(parameters,temperature,positive_weight):
    import bill_window_inputs_v122 as module
    meta=read('outputs/submission_v122/submission_metadata.json')
    prefix=meta['models']['v122_extension_bag'];spec=meta['config']['models']['v122_extension_bag']
    assert sha(prefix['path'])==prefix['sha256']
    return dict(version='warm_customer_bag_v144',input_module='bill_window_inputs_v122',parameters=parameters,
        temperature=temperature,positive_weight=positive_weight,mode='coverage',
        prefix_specification=spec,prefix_model=prefix['path'],prefix_sha256=prefix['sha256'],prefix_rounds=prefix['rounds'],
        prefix_source_metadata_sha256=sha('outputs/submission_v122/submission_metadata.json'),
        train_manifest=read(module.OUT/'train_manifest.json'),test_manifest=read(module.OUT/'test_manifest.json'),
        runtime_sha256=sha(__file__),objective_sha256=sha('weighted_customer_objective_v144.py'),
        pooling_sha256=sha('refined_bag_objective_v129.py'),native_fitter_sha256=sha('warm_tail_search_v144.py'))


def validate(spec):
    sig=spec['warm_bag_signature']
    assert sig==signature(spec['parameters'],sig['temperature'],sig['positive_weight'])
    assert spec['kind']=='lightgbm' and spec['columns']==sig['train_manifest']['columns']==sig['test_manifest']['columns']
    folder=BASE/spec['folder'];manifest=read(folder.parent/'runner_manifest.json')
    assert sha(folder.parent/'runner_manifest.json')==spec['native_probe_manifest_sha256']
    assert all(sha(p)==h for p,h in manifest['code'].items())
    for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
        declared=read(folder/f'{tag}_configuration.json');metrics=read(folder/f'{tag}_metrics.json');branch=declared['branch']
        assert declared['frozen']==manifest and branch['parameters']==spec['parameters']
        assert branch['temperature']==sig['temperature'] and branch['positive_weight']==sig['positive_weight']
        assert sha(folder/f'{tag}.csv')==metrics['prediction_sha256'] and sha(folder/f'{tag}_model.txt')==metrics['model_sha256']
        assert metrics['prefix_replay_passed'] and metrics['saved_model_replay_passed'] and metrics['disjoint_customers']
    return sig


def component(key,spec,rounds,weight,out,inputs,versions,y,train_index,test_index):
    from v18_support import save_json,read_json
    import bill_window_inputs_v122 as module
    sig=validate(spec);training=module.load('train');testing=module.load('test')
    assert training['client_index'].equals(train_index) and testing['client_index'].equals(test_index) and y.index.equals(train_index)
    original=read('outputs/submission_v122/training_manifest.json')
    assert original['inputs']==inputs and original['versions']==versions
    labels=y.to_numpy();base=float(np.log(labels.mean()/(1-labels.mean())))
    extra=int(rounds-sig['prefix_rounds']);assert 0<extra<=240
    path=out/f'{key}.txt';guard=out/f'{key}_configuration.json'
    declaration=dict(spec=spec,rounds=rounds,prefix_rounds=sig['prefix_rounds'],new_rounds=extra,inputs=inputs,versions=versions,base_margin=base)
    if guard.exists():assert read_json(guard)==declaration
    else:save_json(guard,declaration)
    if not path.exists():
        prefix=lgb.Booster(model_file=str(BASE/sig['prefix_model']))
        assert prefix.current_iteration()==sig['prefix_rounds'] and prefix.feature_name()==spec['columns']
        params=spec['parameters'].copy();params['objective']=WeightedCustomerObjective(training['cid'],labels,base,sig['temperature'],sig['positive_weight'])
        dataset=lgb.Dataset(training['features'][spec['columns']],label=labels[training['cid']],categorical_feature=spec['categorical'])
        def heartbeat(env):
            if (env.iteration-env.begin_iteration+1)%50==0:print(f'Full warm tail: {env.iteration-env.begin_iteration+1}/{extra} new trees',flush=True)
        fitted=lgb.train(params,dataset,num_boost_round=extra,init_model=prefix,callbacks=[heartbeat])
        assert fitted.current_iteration()==rounds
        temporary=Path(str(path)+'.tmp');fitted.save_model(str(temporary));temporary.replace(path)
        del fitted,prefix,dataset;gc.collect()
    model=lgb.Booster(model_file=str(path));assert model.current_iteration()==rounds and model.feature_name()==spec['columns']
    raw=model.predict(testing['features'][spec['columns']],raw_score=True,num_threads=6)
    prediction=risk(raw,testing['cid'],len(test_index),base,sig['temperature'],'coverage')
    raw_path=out/f'{key}_test_bills.npz';temporary=Path(str(raw_path)+'.tmp')
    with temporary.open('wb') as stream:np.savez_compressed(stream,raw_margin=raw,cid=testing['cid'],slot=testing['slot'])
    temporary.replace(raw_path)
    metadata=dict(kind='lightgbm',columns=len(spec['columns']),rounds=rounds,weight=weight,path=str(path.resolve()),sha256=sha(path),
        warm_bag_signature=sig,bag_base_margin=base,bill_forecasts=dict(path=str(raw_path.resolve()),sha256=sha(raw_path),rows=len(raw)),
        prefix_rounds=sig['prefix_rounds'],new_rounds=extra,reused_from_v7=False,reuse_source=None)
    del model,training,testing;gc.collect()
    return prediction,metadata


def verify_component(spec,metadata,prediction):
    import bill_window_inputs_v122 as module
    sig=validate(spec);assert metadata['warm_bag_signature']==sig and sha(metadata['path'])==metadata['sha256']
    labels=pd.read_csv(BASE/'train/client_train.csv',usecols=['target']).target.to_numpy()
    assert metadata['bag_base_margin']==float(np.log(labels.mean()/(1-labels.mean())))
    for split in ['train','test']:assert sha(module.OUT/f'{split}.pkl')==sig[f'{split}_manifest']['cache_sha256']
    testing=pd.read_pickle(module.OUT/'test.pkl');raw=metadata['bill_forecasts'];assert sha(raw['path'])==raw['sha256']
    with np.load(BASE/raw['path'],allow_pickle=False) as saved:
        assert np.array_equal(saved['cid'],testing['cid']) and np.array_equal(saved['slot'],testing['slot'])
        actual=risk(saved['raw_margin'],saved['cid'],len(testing['client_index']),metadata['bag_base_margin'],sig['temperature'],'coverage')
    expected=pd.Series(actual,index=testing['client_index']).loc[prediction.index]
    assert np.allclose(expected.to_numpy(),prediction.to_numpy(),rtol=0,atol=1e-12)
