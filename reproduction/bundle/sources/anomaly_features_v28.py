# -*- coding: utf-8 -*-
"""使用全部提供的无标签特征构建多尺度异常分数；不把异常直接当作欺诈。"""
from pathlib import Path
import gc
import hashlib
import json
import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import IsolationForest

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v28_anomaly_features'
SAMPLES=[256,1024]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fit_group(frame,observed,label,out=None,trees=256):
    """按能源或特征组拟合；缺少该能源的客户保留NaN。没有y参数。"""
    ids=frame.index[observed]
    assert len(ids)>=32 and frame.index.is_unique
    x=frame.loc[ids].replace([np.inf,-np.inf],np.nan).astype('float64')
    median=x.median().fillna(0.)
    x=x.fillna(median)
    columns=x.columns[x.nunique(dropna=False).gt(1)].tolist()
    assert columns
    x=x[columns]
    # 各维单独做保号对数压缩，缓解巨额读数和用量极值主导随机分割。
    matrix=(np.sign(x.to_numpy())*np.log1p(np.abs(x.to_numpy()))).astype('float32')
    assert np.isfinite(matrix).all()
    result=pd.DataFrame(index=frame.index)
    models={}
    for sample in SAMPLES:
        fitted=IsolationForest(n_estimators=trees,max_samples=min(sample,len(ids)),max_features=1.,
                               contamination='auto',bootstrap=False,random_state=42,n_jobs=1)
        fitted.fit(matrix)
        values=-fitted.score_samples(matrix)
        assert np.isfinite(values).all() and ((values>=0)&(values<=1)).all()
        name=f'{label}_v28_anomaly_sample{sample}'
        result[name]=np.nan
        result.loc[ids,name]=values
        if out is not None:
            path=Path(out)/f'{label}_sample{sample}.joblib'
            joblib.dump(dict(model=fitted,columns=columns,median=median.loc[columns],
                             transformation='signed_log1p_after_median_imputation',fit_clients=len(ids)),path,compress=3)
            models[path.name]=digest(path)
        del fitted
    result[f'{label}_v28_anomaly_multiscale_difference']=result.iloc[:,1]-result.iloc[:,0]
    return result.astype('float32'),models


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    inputs=[f'{s}/{kind}_{s}.csv' for s in ['train','test'] for kind in ['client','invoice']]
    source=['anomaly_features_v28.py','make_submission_v7.py','submission_features_v7.py','baseline_v1.py',
            'validate_v2.py','validate_v3.py','iterate_v4.py','test_v5_cv.py','meter_peer_features_v13.py',
            'peer_time_features_v17.py','peer_consumption_features_v20.py','reading_continuity_features_v21.py',
            'v22_candidate_config.json']
    specification=dict(code={f:digest(BASE/f) for f in source},
                       inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in inputs},
                       versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,joblib=joblib.__version__),
                       estimators=256,samples=SAMPLES,seed=42,fit_population='all_provided_train_and_test_inputs_without_labels',
                       source_note='Method inspiration only: https://www.nature.com/articles/s41598-022-07337-7 ; its scores are not comparable to our client-level validation.')
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification,'异常特征输入或逻辑改变，请使用新目录'
        assert digest(cache)==saved['features_sha256']
        assert all(digest(OUT/f)==sha for f,sha in saved['models'].items())
        return pd.read_pickle(cache)
    from make_submission_v7 import full_features
    from meter_peer_features_v13 import additions as peers
    from peer_time_features_v17 import additions as times
    from peer_consumption_features_v20 import additions as consumption
    from reading_continuity_features_v21 import additions as readings
    train,_unused_labels=full_features('train')
    test,_=full_features('test')
    del _unused_labels
    x=pd.concat([train,test],axis=0)
    del train,test
    x=x.join(peers(),validate='one_to_one').join(times(),validate='one_to_one')
    x=x.join(consumption(),validate='one_to_one').join(readings(),validate='one_to_one')
    assert x.index.is_unique and len(x)==193562 and 'target' not in x
    # 用冻结候选中的真实类别列表，避免类别名称改写或漏排。
    cfg=json.loads((BASE/'v22_candidate_config.json').read_text(encoding='utf-8'))
    categorical=cfg['models']['lightgbm']['categorical']
    numeric=x.drop(columns=categorical)
    groups=[('ALL',numeric.columns.tolist(),pd.Series(True,index=x.index)),
            ('ELEC',[c for c in numeric if c.startswith('ELEC_')],x.ELEC_invoice_count.fillna(0).gt(0)),
            ('GAZ',[c for c in numeric if c.startswith('GAZ_')],x.GAZ_invoice_count.fillna(0).gt(0)),
            ('TEMPORAL',[c for c in numeric if any(t in c for t in ['_v3_trend_','_v4_season_','_v6_distribution_','_v21_reading_'])],
             pd.Series(True,index=x.index))]
    frames,model_files,counts=[],{},{}
    for label,columns,observed in groups:
        print(f'无标签异常特征 {label}：{int(observed.sum()):,} 位客户，{len(columns)} 维',flush=True)
        frame,models=fit_group(numeric[columns],observed,label,OUT)
        frames.append(frame)
        model_files.update(models)
        counts[label]=dict(clients=int(observed.sum()),input_features=len(columns))
        gc.collect()
    result=pd.concat(frames,axis=1)
    for sample in SAMPLES:
        result[f'ALL_v28_anomaly_elec_minus_gaz_sample{sample}']=result[f'ELEC_v28_anomaly_sample{sample}']-result[f'GAZ_v28_anomaly_sample{sample}']
    result=result.astype('float32')
    assert result.shape==(193562,14) and result.index.equals(x.index)
    assert not np.isinf(result.to_numpy()).any()
    result.to_pickle(cache)
    manifest=dict(specification=specification,features_sha256=digest(cache),models=model_files,groups=counts,
                  shape=list(result.shape),categorical_excluded=categorical,
                  note='客户ID仅用于索引，不进入检测器；不传入标签。全部提供的无标签客户参与拟合，属于明确的传导式特征。')
    guard.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('无标签异常特征已保存：'+str(result.shape),flush=True)
    return result


if __name__=='__main__':
    additions()
