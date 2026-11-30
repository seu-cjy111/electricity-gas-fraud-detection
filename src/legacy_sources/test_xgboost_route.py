# -*- coding: utf-8 -*-
"""Spyder F5：对第六版胜出方案测试XGBoost及固定权重融合。

先完成 iterate_v6.py。前两折比较两组人工参数，收益超过0.0001时补全五折及另一划分。
不生成或上传提交文件。需要 xgboost，模型与报告存于outputs/xgboost_route。
"""
from pathlib import Path
import json
import sys
import gc
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,train_test_split
import make_submission_v4 as data
import test_v5_cv as v5
import iterate_v6 as v6
try:
    import xgboost as xgb
except ImportError:
    local=str(Path(__file__).resolve().parent/'.packages')
    sys.path.insert(0,local)
    try:
        import xgboost as xgb
    finally:
        sys.path.remove(local)

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/xgboost_route'


def main():
    started=time.time()
    OUT.mkdir(parents=True,exist_ok=True)
    source=json.loads((BASE/'outputs/v6_iteration/report.json').read_text(encoding='utf-8'))
    cfg=json.loads((BASE/'v6_candidate_config.json').read_text())
    columns=cfg['lightgbm_columns']
    cats=cfg['categorical_columns']
    X,y,_=data.features('train')
    X=X.join(v5.additions(),validate='one_to_one').join(v6.extra_features(),validate='one_to_one')[columns]
    ref=pd.read_csv(BASE/'outputs/v6_iteration/selected_oof.csv').set_index('client_id').loc[X.index]
    assert np.array_equal(ref.target.to_numpy(),y.to_numpy())
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(X,y))
    common=dict(objective='binary:logistic',eval_metric='auc',tree_method='hist',device='cpu',
                enable_categorical=True,n_estimators=2200,learning_rate=.04,min_child_weight=10,
                reg_lambda=10,colsample_bytree=.8,subsample=.85,max_bin=128,n_jobs=8,
                random_state=42,early_stopping_rounds=120)
    parameters={f'depth{d}':common|dict(max_depth=d) for d in [4,6]}
    rows=[]

    def predict(name,params,a,b,tag):
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        path=folder/f'{tag}.csv'
        manifest=dict(params=params,columns=columns,categorical=cats,source_config=cfg)
        mp=folder/'configuration.json'
        if mp.exists():
            assert json.loads(mp.read_text())==manifest,'配置变更，请使用新的输出目录'
        else:
            mp.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        if path.exists():
            saved=pd.read_csv(path).set_index('client_id').loc[X.index[b]]
            assert np.array_equal(saved.target.to_numpy(),y.iloc[b].to_numpy())
            return saved.prediction.to_numpy()
        xa,xb=X.iloc[a].copy(),X.iloc[b].copy()
        for col in cats:
            # XGBoost要求类别标签为字符串或整数，不能直接使用浮点类别索引。
            av=xa[col].fillna(-999).astype('int64').astype(str)
            bv=xb[col].fillna(-999).astype('int64').astype(str)
            categories=sorted(av.unique())
            xa[col]=pd.Categorical(av,categories=categories)
            xb[col]=pd.Categorical(bv,categories=categories)
        print(f'\nXGBoost {name} {tag}',flush=True)
        model=xgb.XGBClassifier(**params)
        model.fit(xa,y.iloc[a],eval_set=[(xb,y.iloc[b])],verbose=400)
        pred=model.predict_proba(xb)[:,1]
        pd.DataFrame({'client_id':X.index[b],'target':y.iloc[b].to_numpy(),'prediction':pred}).to_csv(path,index=False)
        model.save_model(str(folder/f'{tag}.ubj'))
        (folder/f'{tag}_metrics.json').write_text(json.dumps(dict(auc=float(roc_auc_score(y.iloc[b],pred)),
                                            best_iteration=int(model.best_iteration)+1)),encoding='utf-8')
        del xa,xb,model
        gc.collect()
        return pred

    for name,params in parameters.items():
        for fold in [1,2]:
            a,b=folds[fold-1]
            assert (ref.iloc[b].fold==fold).all()
            pred=predict(name,params,a,b,f'fold_{fold}')
            for w in [0,.25,.5,1.0]:
                blend=(1-w)*ref.iloc[b].prediction.to_numpy()+w*pred
                rows.append(dict(experiment=name,fold=fold,xgboost_weight=w,auc=float(roc_auc_score(y.iloc[b],blend))))
            pd.DataFrame(rows).to_csv(OUT/'screening.csv',index=False)
    averages=pd.DataFrame(rows).groupby(['experiment','xgboost_weight']).auc.mean().reset_index()
    best=averages.sort_values('auc',ascending=False).iloc[0]
    name,w=best.experiment,float(best.xgboost_weight)
    baseline=float(averages.loc[averages.xgboost_weight.eq(0),'auc'].iloc[0])
    report=dict(screening=averages.to_dict(orient='records'),selected=dict(experiment=name,xgboost_weight=w,mean_auc=float(best.auc)),
                screening_baseline=baseline,source='v6_candidate_config.json',xgboost_version=xgb.__version__)
    if w>0 and float(best.auc)>baseline+.0001:
        values=np.full(len(X),np.nan)
        cv=[]
        for fold,(a,b) in enumerate(folds,1):
            pred=predict(name,parameters[name],a,b,f'fold_{fold}')
            blend=(1-w)*ref.iloc[b].prediction.to_numpy()+w*pred
            values[b]=blend
            cv.append(dict(fold=fold,auc=float(roc_auc_score(y.iloc[b],blend)),baseline_auc=float(roc_auc_score(y.iloc[b],ref.iloc[b].prediction))))
            pd.DataFrame(cv).to_csv(OUT/'cv_scores.csv',index=False)
            print(json.dumps(cv[-1]),flush=True)
        assert np.isfinite(values).all()
        pd.DataFrame({'client_id':X.index,'target':y.to_numpy(),'fold':ref.fold.to_numpy(),'prediction':values}).to_csv(OUT/'selected_oof.csv',index=False)
        a,b=train_test_split(np.arange(len(X)),test_size=.2,stratify=y,random_state=2027)
        pred=predict(name,parameters[name],a,b,'seed2027')
        label='fresh_baseline_v5' if source['best_lightgbm']['name']=='baseline_v5' else 'fresh_selected_lgb'
        old=pd.read_csv(BASE/f'outputs/v6_iteration/{label}/seed2027.csv').set_index('client_id').loc[X.index[b]]
        assert np.array_equal(old.target.to_numpy(),y.iloc[b].to_numpy())
        cw=source['selected_catboost_weight']
        if cw>0:
            cp=pd.read_csv(BASE/'outputs/v6_iteration/fresh_catboost_v5/seed2027.csv').set_index('client_id').loc[X.index[b]]
            old_pred=(1-cw)*old.prediction.to_numpy()+cw*cp.prediction.to_numpy()
        else:
            old_pred=old.prediction.to_numpy()
        fresh=dict(seed=2027,baseline_auc=float(roc_auc_score(y.iloc[b],old_pred)),selected_auc=float(roc_auc_score(y.iloc[b],(1-w)*old_pred+w*pred)))
        report['cv']=dict(folds=cv,mean_auc=float(np.mean([r['auc'] for r in cv])),mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in cv])),oof_auc=float(roc_auc_score(y,values)))
        report['fresh_split']=fresh
        candidate=dict(version='v7_xgboost_ensemble_candidate',previous_config=cfg,xgboost_parameters=parameters[name],
                        xgboost_columns=columns,categorical_columns=cats,weights={'v6':1-w,'xgboost':w},cv=report['cv'],fresh_split=fresh,
                        source_report='outputs/xgboost_route/report.json')
        (BASE/'v7_candidate_config.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    report['elapsed_seconds']=round(time.time()-started,1)
    report['note']='模型与权重在前两折选定，另一划分也使用同一批历史客户；未生成或提交线上文件。'
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
