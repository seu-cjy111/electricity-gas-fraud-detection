"""Full customer-bag training with an explicit, replayable training intercept."""
from pathlib import Path
import gc
import importlib
import json
import shutil
import numpy as np
import pandas as pd
import scipy
from bill_level_features_v89 import BASE,load,CATEGORICAL,digest
from multiple_instance_objective_v90 import NAME
from structural_bag_objectives_v103 import objective,risk
from full_model_cache import find_model
from v10_search_common import data


def read(path):
    return json.loads((BASE/path).read_text(encoding='utf-8'))


def intercept(labels):
    prior=float(np.asarray(labels,dtype='float64').mean())
    assert 0<prior<1
    return float(np.log(prior/(1-prior)))


def input_module(name):
    assert name in ['bill_window_inputs_v101','bill_window_inputs_v104','bill_episode_inputs_v116']
    module=importlib.import_module(name)
    assert Path(module.__file__).resolve().parent==BASE.resolve()
    return module


def signature(parameters,module_name,temperature=.5,mode="fuel"):
    assert mode in ['fuel','coverage','pairwise'] and temperature in [.5,1.,2.]
    assert parameters['objective']=={'fuel':'customer_hierarchical_fuel_logistic_v103','coverage':NAME,'pairwise':'customer_bag_pairwise_logistic_v105'}[mode]
    module=input_module(module_name)
    dependencies=['corrected_date_features_v32.py','bill_level_features_v89.py',
        'bill_level_features_v92.py','bill_neighbor_records_v98.py','bill_neighbor_features_v98.py',
        'lifecycle_features_v41.py','persistent_usage_features_v88.py']
    if module_name in ['bill_window_inputs_v101','bill_window_inputs_v104','bill_episode_inputs_v116']:
        dependencies+=['bill_window_records_v101.py','bill_window_features_v101.py','structural_bag_objectives_v103.py','probe_advanced_native107.py','advanced_bag_search107.py','advanced_prefix_reuse107.py']
    if module_name in ['bill_window_inputs_v104','bill_episode_inputs_v116']:
        dependencies+=['bill_window_records_v104.py']
    if module_name=='bill_episode_inputs_v116':
        dependencies+=['bill_episode_records_v116.py','bill_episode_selection_v116.py']
    return dict(version='advanced_customer_bag_v107',mode=mode,input_module=module_name,
        native_parameters=parameters,temperature=temperature,
        train_manifest=read(module.OUT/'train_manifest.json'),test_manifest=read(module.OUT/'test_manifest.json'),
        feature_code_sha256=digest(Path(module.__file__)),dependency_code={p:digest(BASE/p) for p in dependencies},
        objective_code_sha256=digest(BASE/'multiple_instance_objective_v90.py'),
        tempered_objective_code_sha256=digest(BASE/'tempered_bag_objective_v95.py'),
        full_runtime_sha256=digest(Path(__file__)),scipy_version=scipy.__version__,
        probe_source_sha256=digest(BASE/'probe_advanced_native107.py'),
        search_source_sha256=digest(BASE/'advanced_bag_search107.py'),
        transform='Hierarchical equal-fuel logmeanexp then sigmoid for fuel mode; flat tempered logmeanexp then sigmoid otherwise',
        loss='One customer logistic loss in fuel/coverage mode; sampled positive-negative customer pairwise logistic loss in pairwise mode')


def validated(spec):
    sig=spec['advanced_bag_signature']
    assert sig==signature(spec['parameters'],sig['input_module'],sig['temperature'],sig['mode'])
    assert spec['kind']=='lightgbm' and spec['categorical']==CATEGORICAL
    assert spec['columns']==sig['train_manifest']['columns']==sig['test_manifest']['columns']
    return sig


def fit_model(features,client,labels,parameters,rounds,path,categorical,temperature=.5,mode="fuel"):
    labels=np.asarray(labels,dtype='float64')
    base=intercept(labels)
    actual=parameters.copy()
    actual['objective']=objective(client,labels,base,temperature,mode,features.fuel.to_numpy(dtype="int32"))
    dataset=data.v2.lgb.Dataset(features,label=labels[client],categorical_feature=categorical)
    def heartbeat(env):
        if (env.iteration+1)%150==0:print(f'Full customer-bag training: {env.iteration+1}/{rounds}',flush=True)
    model=data.v2.lgb.train(actual,dataset,num_boost_round=int(rounds),callbacks=[heartbeat])
    assert model.current_iteration()==rounds and model.feature_name()==features.columns.tolist()
    temporary=Path(str(path)+'.tmp.txt')
    model.save_model(str(temporary))
    temporary.replace(path)
    return model,base


def component(key,spec,rounds,weight,out,inputs,versions,y,train_index,test_index):
    sig=validated(spec)
    module=input_module(sig['input_module'])
    training,testing=module.load('train'),module.load('test')
    assert training['client_index'].equals(train_index) and testing['client_index'].equals(test_index)
    assert pd.Index(y.index).equals(train_index)
    base=intercept(y.to_numpy())
    columns=spec['columns']
    path=out/f'{key}.txt'
    reuse_path=out/f'{key}_reuse_source.json'
    cached=read(reuse_path) if reuse_path.exists() else None
    if not path.exists():
        cached=find_model(spec,rounds,inputs,versions,exclude=out)
        if cached is not None:
            shutil.copyfile(cached['path'],path)
            reuse_path.write_text(json.dumps(cached,indent=2),encoding='utf-8')
    if path.exists():
        model=data.v2.lgb.Booster(model_file=str(path))
    else:
        print(f'全量训练客户分组模型 {key}：{len(training["features"]):,} 张账单，{rounds} 轮',flush=True)
        model,base=fit_model(training['features'][columns],training['cid'],y.to_numpy(),
                              spec['parameters'],rounds,path,spec['categorical'],sig['temperature'],sig['mode'])
    assert model.current_iteration()==rounds and model.feature_name()==columns
    raw=model.predict(testing['features'][columns],num_iteration=rounds,raw_score=True)
    prediction=risk(raw,testing['cid'],len(test_index),base,sig['temperature'],sig['mode'],testing['features'].fuel.to_numpy(dtype='int32'))
    raw_path=out/f'{key}_test_bills.npz'
    temporary=Path(str(raw_path)+'.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f,raw_margin=raw,cid=testing['cid'],slot=testing['slot'])
    temporary.replace(raw_path)
    metadata=dict(kind='lightgbm',columns=len(columns),rounds=int(rounds),weight=weight,
        path=str(path),sha256=digest(path),reused_from_v7=False,reuse_source=cached,
        advanced_bag_signature=sig,bag_base_margin=base,bill_categorical_features=spec['categorical'],
        bill_forecasts=dict(path=str(raw_path),sha256=digest(raw_path),rows=len(raw)))
    del model,training,testing
    gc.collect()
    return prediction,metadata


def verify_component(spec,metadata,components):
    sig=validated(spec)
    assert metadata['advanced_bag_signature']==sig
    labels=pd.read_csv(BASE/'train/client_train.csv',usecols=['target']).target.to_numpy()
    assert metadata['bag_base_margin']==intercept(labels)
    module=input_module(sig['input_module'])
    for split in ['train','test']:
        assert digest(module.OUT/f'{split}.pkl')==sig[f'{split}_manifest']['cache_sha256']
    testing=pd.read_pickle(module.OUT/'test.pkl')
    raw=metadata['bill_forecasts']
    path=Path(raw['path']).resolve()
    assert path.is_relative_to(BASE.resolve()) and digest(path)==raw['sha256']
    with np.load(path,allow_pickle=False) as saved:
        assert np.array_equal(saved['cid'],testing['cid']) and np.array_equal(saved['slot'],testing['slot'])
        assert len(saved['raw_margin'])==raw['rows']==len(testing['features'])
        predicted=risk(saved['raw_margin'],saved['cid'],len(testing['client_index']),metadata['bag_base_margin'],sig['temperature'],sig['mode'],testing['features'].fuel.to_numpy(dtype='int32'))
    expected=pd.Series(predicted,index=testing['client_index']).loc[components.index]
    assert np.allclose(expected.to_numpy(),components.to_numpy(),rtol=0,atol=1e-12)

