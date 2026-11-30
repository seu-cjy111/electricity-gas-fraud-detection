"""Full-fit and independent customer aggregation for the ordinary bill learner."""
from pathlib import Path
import gc
import json
import shutil
import numpy as np
import pandas as pd
from bill_level_features_v89 import BASE, load, CATEGORICAL, digest
from bill_level_runtime_v89 import aggregate, customer_weights
from full_model_cache import find_model
from v10_search_common import data


def read(path):
    return json.loads((BASE/path).read_text(encoding='utf-8'))


def signature(mode,parameters):
    assert mode in ['mean','maximum','top3']
    return dict(version='ordinary_bill_learner_v89',aggregation=mode,native_parameters=parameters,
        train_manifest=read('outputs/v89_bill_inputs/train_manifest.json'),
        test_manifest=read('outputs/v89_bill_inputs/test_manifest.json'),
        feature_code_sha256=digest(BASE/'bill_level_features_v89.py'),
        aggregation_code_sha256=digest(BASE/'bill_level_runtime_v89.py'),
        full_runtime_sha256=digest(Path(__file__)),
        training='Repeated training-customer labels with equal total bill weight per customer',
        probe_source_sha256=digest(BASE/'probe_bill_level_v89.py'))


def validated(spec):
    sig=spec['bill_level_signature']
    assert sig==signature(sig['aggregation'],spec['parameters'])
    assert spec['kind']=='lightgbm' and spec['categorical']==CATEGORICAL
    assert spec['columns']==sig['train_manifest']['columns']==sig['test_manifest']['columns']
    return sig


def fit_model(features,client,labels,parameters,rounds,path,categorical):
    lgb=data.v2.lgb
    labels=np.asarray(labels,dtype='float64')
    weight=customer_weights(client,len(labels))
    dataset=lgb.Dataset(features,label=labels[client],weight=weight,categorical_feature=categorical)
    fitted=lgb.train(parameters,dataset,num_boost_round=int(rounds))
    assert fitted.current_iteration()==rounds and fitted.feature_name()==features.columns.tolist()
    temporary=Path(str(path)+'.tmp.txt')
    fitted.save_model(str(temporary))
    temporary.replace(path)
    return fitted


def component(key,spec,rounds,weight,out,inputs,versions,y,train_index,test_index):
    sig=validated(spec)
    training,testing=load('train'),load('test')
    assert training['client_index'].equals(train_index) and testing['client_index'].equals(test_index)
    assert pd.Index(y.index).equals(train_index)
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
        print(f'全量训练账单模型 {key}：{len(training["features"]):,} 张账单，{rounds} 轮',flush=True)
        model=fit_model(training['features'][columns],training['cid'],y.to_numpy(),
                        spec['parameters'],rounds,path,spec['categorical'])
    assert model.current_iteration()==rounds and model.feature_name()==columns
    probability=model.predict(testing['features'][columns],num_iteration=rounds)
    grouped=aggregate(probability,testing['cid'],testing['slot'],len(test_index))
    prediction=grouped[sig['aggregation']]
    raw_path=out/f'{key}_test_bills.npz'
    temporary=Path(str(raw_path)+'.tmp')
    with temporary.open('wb') as f:
        np.savez_compressed(f,probability=probability,cid=testing['cid'],slot=testing['slot'])
    temporary.replace(raw_path)
    metadata=dict(kind='lightgbm',columns=len(columns),rounds=int(rounds),weight=weight,
        path=str(path),sha256=digest(path),reused_from_v7=False,reuse_source=cached,
        bill_level_signature=sig,bill_categorical_features=spec['categorical'],
        bill_forecasts=dict(path=str(raw_path),sha256=digest(raw_path),rows=len(probability)))
    del model,training,testing
    gc.collect()
    return prediction,metadata


def verify_component(spec,metadata,components):
    sig=validated(spec)
    assert metadata['bill_level_signature']==sig
    for split in ['train','test']:
        manifest=sig[f'{split}_manifest']
        cache=BASE/f'outputs/v89_bill_inputs/{split}.pkl'
        assert digest(cache)==manifest['cache_sha256']
    testing=pd.read_pickle(BASE/'outputs/v89_bill_inputs/test.pkl')
    raw=metadata['bill_forecasts']
    path=Path(raw['path']).resolve()
    assert path.is_relative_to(BASE.resolve()) and digest(path)==raw['sha256']
    with np.load(path,allow_pickle=False) as saved:
        assert np.array_equal(saved['cid'],testing['cid']) and np.array_equal(saved['slot'],testing['slot'])
        assert len(saved['probability'])==raw['rows']==len(testing['features'])
        grouped=aggregate(saved['probability'],saved['cid'],saved['slot'],len(testing['client_index']))
    expected=pd.Series(grouped[sig['aggregation']],index=testing['client_index']).loc[components.index]
    assert np.allclose(expected.to_numpy(),components.to_numpy(),rtol=0,atol=1e-12)
