# -*- coding: utf-8 -*-
"""Spyder F5：用全部训练客户训练当前最佳版，导出Zindi提交文件。

输出 outputs/submission_v4/submission_v4.csv。
依赖同目录前几版特征代码、best_auc_config.json 和原始数据。
"""
from pathlib import Path
import sys
import json
import hashlib
import time
import gc
import validate_v2 as v2
import validate_v3 as v3
import iterate_v4 as v4
import numpy as np
import pandas as pd
try:
    import catboost
except ImportError:
    local=str(Path(__file__).resolve().parent/'.packages')
    sys.path.insert(0,local)
    try:
        import catboost
    finally:
        sys.path.remove(local)

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/submission_v4'


def features(split):
    frame=v2.v1.build_features(split)
    y=frame.pop('target').astype('int8') if 'target' in frame else None
    cache=BASE/'outputs/v2_cv'/f'extra_features_{split}.pkl'
    if cache.exists():
        extra=pd.read_pickle(cache)
    else:
        extra=v2.extra_features(split)
        cache.parent.mkdir(parents=True,exist_ok=True)
        extra.to_pickle(cache)
    frame=frame.join(extra,validate='one_to_one').join(v3.meter_features(split),validate='one_to_one').astype('float32')
    cat_columns=frame.columns.tolist()
    frame=frame.join(v4.new_features(split),validate='one_to_one')
    assert frame.index.is_unique
    assert 'target' not in frame.columns
    return frame,y,cat_columns


def main():
    started=time.time()
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((BASE/'best_auc_config.json').read_text(encoding='utf-8'))
    assert config['version'].startswith('v4_'), '本脚本针对第四版特征配置'
    paths=['baseline_v1.py','validate_v2.py','validate_v3.py','iterate_v4.py']
    data_paths=['train/client_train.csv','train/invoice_train.csv','test/client_test.csv','test/invoice_test.csv','SampleSubmission.csv']
    manifest=dict(config=config,code={p:hashlib.sha256((BASE/p).read_bytes()).hexdigest() for p in paths},
                  inputs={p:{'size':(BASE/p).stat().st_size,'mtime_ns':(BASE/p).stat().st_mtime_ns} for p in data_paths})
    manifest_path=OUT/'training_manifest.json'
    if manifest_path.exists():
        assert json.loads(manifest_path.read_text(encoding='utf-8'))==manifest, '输入或配置变更，请使用新的输出目录'
    else:
        manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('准备全部训练客户与测试客户特征',flush=True)
    train,y,cat_columns=features('train')
    test,_,test_cat_columns=features('test')
    assert cat_columns==test_cat_columns and len(cat_columns)==334
    assert not set(train.index)&set(test.index)
    lgb_columns=config['lightgbm_columns']
    assert set(lgb_columns).issubset(train.columns) and set(lgb_columns).issubset(test.columns)
    assert len(lgb_columns)==394
    xf=train[lgb_columns].copy()
    xt=test[lgb_columns].copy()
    for col in ['disrict','client_catg','region']:
        cats=sorted(xf[col].dropna().unique())
        xf[col]=pd.Categorical(xf[col],categories=cats)
        xt[col]=pd.Categorical(xt[col],categories=cats)
    lgb_path=OUT/'lightgbm_full_train.txt'
    if lgb_path.exists():
        model=v2.lgb.Booster(model_file=str(lgb_path))
    else:
        rounds=config['lightgbm_fixed_validation_best_iteration']
        print(f'LightGBM：使用全部 {len(train):,} 位客户训练 {rounds} 轮',flush=True)
        fitted=v2.lgb.LGBMClassifier(n_estimators=rounds,**config['lightgbm_parameters'])
        fitted.fit(xf,y,callbacks=[v2.lgb.log_evaluation(200)])
        model=fitted.booster_
        model.save_model(str(lgb_path))
    lgb_pred=model.predict(xt)
    del xf,xt,model
    gc.collect()
    xc=train[cat_columns].copy()
    tc=test[cat_columns].copy()
    for col in ['disrict','client_catg','region']:
        xc[col]=xc[col].fillna(-999).astype('int64').astype(str)
        tc[col]=tc[col].fillna(-999).astype('int64').astype(str)
    cat_path=OUT/'catboost_full_train.cbm'
    if cat_path.exists():
        model=catboost.CatBoostClassifier().load_model(str(cat_path))
    else:
        params=config['catboost_parameters'].copy()
        params['iterations']=config['catboost_fixed_validation_best_iteration']
        print(f'CatBoost：使用全部 {len(train):,} 位客户训练 {params["iterations"]} 轮',flush=True)
        model=catboost.CatBoostClassifier(**params)
        model.fit(catboost.Pool(xc,y,cat_features=['disrict','client_catg','region']),verbose=200)
        model.save_model(str(cat_path))
    cat_pred=model.predict_proba(tc)[:,1]
    weights=config['weights']
    assert abs(sum(weights.values())-1)<1e-12
    pred=lgb_pred*weights['lightgbm']+cat_pred*weights['catboost']
    components=pd.DataFrame({'client_id':test.index,'lightgbm_prediction':lgb_pred,'catboost_prediction':cat_pred,'target':pred})
    submission=pd.read_csv(BASE/'SampleSubmission.csv')
    assert submission.client_id.is_unique and set(submission.client_id)==set(test.index)
    submission['target']=submission.client_id.map(pd.Series(pred,index=test.index))
    submission=submission[['client_id','target']]
    assert len(submission)==len(test)==58069
    assert submission.target.notna().all() and np.isfinite(submission.target).all() and submission.target.between(0,1).all()
    output=OUT/'submission_v4.csv'
    submission.to_csv(output,index=False)
    components.to_csv(OUT/'component_predictions.csv',index=False)
    metadata=dict(config=config,train_clients=len(train),test_clients=len(test),
                  lightgbm_features=len(lgb_columns),catboost_features=len(cat_columns),
                  sha256=hashlib.sha256(output.read_bytes()).hexdigest(),elapsed_seconds=round(time.time()-started,1),
                  versions={'lightgbm':v2.lgb.__version__,'catboost':catboost.__version__,'pandas':pd.__version__})
    (OUT/'submission_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'完成！请上传：{output}',flush=True)
    print(f'{len(submission):,} 行，列名：{submission.columns.tolist()}',flush=True)


if __name__=='__main__':
    main()
