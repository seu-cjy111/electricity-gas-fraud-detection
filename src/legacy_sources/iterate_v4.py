# -*- coding: utf-8 -*-
"""Spyder F5：依次比较融合比例、特征删减、季节/最新状态特征。

CatBoost 保持原334个特征及已保存预测不变，只重训 LightGBM 分支。
使用相同验证客户；最好的新增特征方案再做五折。不会生成提交文件。
"""
from pathlib import Path
import json
import time
import gc
import validate_v2 as v2
import validate_v3 as v3
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs/v4_iteration'


def new_features(split='train'):
    OUT.mkdir(parents=True,exist_ok=True)
    cache = OUT / f'new_features_{split}.pkl'
    if cache.exists():
        return pd.read_pickle(cache)
    print('构建季节和最新状态特征', flush=True)
    cons = [f'consommation_level_{i}' for i in range(1, 5)]
    cols = ['client_id', 'counter_type', 'counter_number', 'invoice_date',
            'counter_statue', 'reading_remarque', 'months_number']
    d = pd.read_csv(BASE / split / f'invoice_{split}.csv', usecols=cols + cons,
                    dtype={c:'string' for c in ['counter_number','counter_statue','reading_remarque']})
    d['date'] = pd.to_datetime(d.invoice_date, format='%Y-%m-%d', errors='coerce')
    d['year'] = d.date.dt.year
    d['quarter'] = d.date.dt.quarter
    d['monthly'] = (d[cons].sum(axis=1, min_count=1) / d.months_number.where(d.months_number>0)).astype('float32')
    d['status'] = pd.to_numeric(d.counter_statue, errors='coerce')
    d['remark'] = pd.to_numeric(d.reading_remarque, errors='coerce')
    d['nonzero'] = (d.counter_statue.notna() & ~d.counter_statue.isin(['0','0.0'])).astype('float32')
    outputs=[]
    for kind in ['ELEC','GAZ']:
        print(f'  {kind}', flush=True)
        p=d.loc[d.counter_type.eq(kind)].copy()
        g=p.groupby('client_id',sort=False)
        quarter=p.groupby(['client_id','quarter'],sort=False).monthly.mean().unstack('quarter').reindex(columns=[1,2,3,4])
        quarter.columns=[f'{kind}_v4_season_q{q}_mean' for q in range(1,5)]
        quarter[f'{kind}_v4_season_quarter_variation']=quarter.std(axis=1)/quarter.mean(axis=1).where(quarter.mean(axis=1)>0)
        lastyear=g.year.transform('max')
        recent=p.loc[p.year.eq(lastyear)].groupby(['client_id','quarter']).monthly.mean()
        history=p.loc[p.year.lt(lastyear)].groupby(['client_id','quarter']).monthly.mean()
        ratios=(recent/history.where(history>0)).groupby(level='client_id').agg(['mean','min','max'])
        ratios.columns=[f'{kind}_v4_season_latestyear_vs_prior_{c}' for c in ratios]
        season=quarter.join(ratios)
        # 日期只用于按账单所属季度比较，非将跨月账单精确分配到各月份。
        keys=['client_id','counter_number']
        daily=p.groupby(keys+['date'],sort=False).agg(nonzero=('nonzero','max'),status=('status','max'),remark=('remark','max')).reset_index()
        daily=daily.sort_values(keys+['date'],kind='stable')
        dg=daily.groupby(keys,sort=False)
        previous=dg.status.shift()
        daily['status_changed']=(daily.status.ne(previous)&previous.notna()&daily.status.notna()).astype('float32')
        last=dg.tail(1).set_index(keys)
        rev=daily.sort_values(keys+['date'],ascending=[True,True,False],kind='stable').copy()
        rev['trailing_nonzero']=rev.groupby(keys,sort=False).nonzero.cumprod()
        last['nonzero_run']=rev.groupby(keys,sort=False).trailing_nonzero.sum()
        last['status_change_count']=daily.groupby(keys,sort=False).status_changed.sum()
        last['days_since_nonzero']=(last.date-daily.loc[daily.nonzero.eq(1)].groupby(keys).date.max()).dt.days
        for code in [0,1,2,3,4,5]:
            last[f'latest_status_{code}']=last.status.eq(code).astype('float32')
        for code in [6,7,8,9]:
            last[f'latest_remark_{code}']=last.remark.eq(code).astype('float32')
        numeric=['nonzero','status','remark','nonzero_run','status_change_count','days_since_nonzero']
        status=last[numeric].groupby(level='client_id').agg(['mean','max'])
        status.columns=[f'{kind}_v4_status_{a}_{b}' for a,b in status.columns]
        indicators=[c for c in last if c.startswith('latest_')]
        shares=last[indicators].groupby(level='client_id').mean()
        shares.columns=[f'{kind}_v4_status_{c}_share' for c in shares]
        outputs.append(season.join(status).join(shares))
        del p,daily,rev,last
        gc.collect()
    result=pd.concat(outputs,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    result.to_pickle(cache)
    return result


def main():
    started=time.time()
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((BASE/'best_auc_config.json').read_text(encoding='utf-8'))
    params=config['lightgbm_parameters']
    signature={'lightgbm_parameters':params,'feature_schema':'v4_quarter_latest_status_v1'}
    signature_path=OUT/'experiment_signature.json'
    if signature_path.exists():
        assert json.loads(signature_path.read_text())==signature, '参数或特征已变更，请使用新的输出目录'
    else:
        signature_path.write_text(json.dumps(signature,indent=2),encoding='utf-8')
    held=pd.read_csv(BASE/'outputs/catboost_validation/ensemble_validation_predictions.csv').set_index('client_id')
    lp=pd.read_csv(BASE/'outputs/v3_tuning/C_predictions.csv').set_index('client_id').loc[held.index]
    cp=pd.read_csv(BASE/'outputs/catboost_validation/cat_depth8_predictions.csv').set_index('client_id').loc[held.index]
    oof=pd.read_csv(BASE/'outputs/catboost_validation/cv_predictions.csv').set_index('client_id')
    assert held.target.equals(lp.target) and held.target.equals(cp.target)
    weights=[]
    for w in [0.3,0.4,0.5,0.6]:
        pred=(1-w)*lp.prediction+w*cp.prediction
        folds=[]
        for f in range(1,6):
            a=oof.loc[oof.fold.eq(f)]
            folds.append(float(roc_auc_score(a.target,(1-w)*a.lightgbm_prediction+w*a.catboost_prediction)))
        weights.append(dict(catboost_weight=w,auc=float(roc_auc_score(held.target,pred)),cv_mean_auc=float(np.mean(folds)),fold_auc=folds))
    (OUT/'weight_comparison.json').write_text(json.dumps(weights,indent=2),encoding='utf-8')
    pd.DataFrame([{k:v for k,v in r.items() if k!='fold_auc'} for r in weights]).to_csv(OUT/'weight_comparison.csv',index=False)
    # 权重只按固定验证集选择，CV作为复核；不能按每折单独挑权重。
    selected=max(weights,key=lambda r:r['auc'])
    w=selected['catboost_weight']
    print('融合比例结果：'+json.dumps(weights),flush=True)
    base=v2.v1.build_features('train')
    y=base.pop('target').astype('int8')
    X=base.join(pd.read_pickle(BASE/'outputs/v2_cv/extra_features.pkl')).join(v3.meter_features()).astype('float32')
    original=X.columns.tolist()
    X=X.join(new_features(),validate='one_to_one')
    del base
    gc.collect()
    fit,val=train_test_split(np.arange(len(X)),test_size=0.2,stratify=y,random_state=42)
    assert set(X.index[val])==set(held.index)
    assert np.array_equal(held.loc[X.index[val],'target'],y.iloc[val])
    fixed_cat=cp.loc[X.index[val],'prediction'].to_numpy()
    oof=oof.loc[X.index]
    assert np.array_equal(oof.target.to_numpy(),y.to_numpy())
    legacy=[c for c in original if '_v2_meter_changed_' in c]
    redundant=[c for c in original if (c.startswith('ALL_') and any(c.endswith('_'+s) for s in ['mean','std','min','max']))]
    season=[c for c in X if '_v4_season_' in c]
    status=[c for c in X if '_v4_status_' in c]
    experiments=[('drop_legacy_switch',[c for c in original if c not in legacy]),
                 ('drop_all_mixed_statistics',[c for c in original if c not in redundant]),
                 ('add_season',original+season),('add_latest_status',original+status),
                 ('add_season_and_latest_status',original+season+status)]
    baseline_score=float(roc_auc_score(y.iloc[val],(1-w)*lp.loc[X.index[val],'prediction'].to_numpy()+w*fixed_cat))
    completed_path=OUT/'trials.json'
    completed=json.loads(completed_path.read_text()) if completed_path.exists() else []
    trials=[]

    def fit_model(a,b,columns):
        xa,xb=X.iloc[a][columns].copy(),X.iloc[b][columns].copy()
        for c in ['disrict','client_catg','region']:
            cats=sorted(xa[c].dropna().unique())
            xa[c]=pd.Categorical(xa[c],categories=cats)
            xb[c]=pd.Categorical(xb[c],categories=cats)
        model=v2.lgb.LGBMClassifier(n_estimators=5000,**params)
        model.fit(xa,y.iloc[a],eval_set=[(xb,y.iloc[b])],eval_metric='auc',
                  callbacks=[v2.lgb.early_stopping(240,first_metric_only=True),v2.lgb.log_evaluation(400)])
        return model,model.predict_proba(xb)[:,1]

    for name,columns in experiments:
        print(f'\n实验 {name}，LightGBM特征数{len(columns)}',flush=True)
        cached=next((r for r in completed if r['experiment']==name),None)
        if cached:
            assert cached['columns']==columns
            row=cached
        else:
            model,pred=fit_model(fit,val,columns)
            blend=(1-w)*pred+w*fixed_cat
            row=dict(experiment=name,columns=columns,feature_count=len(columns),lightgbm_auc=float(roc_auc_score(y.iloc[val],pred)),
                     ensemble_auc=float(roc_auc_score(y.iloc[val],blend)),best_iteration=int(model.best_iteration_))
            pd.DataFrame({'client_id':X.index[val],'target':y.iloc[val].to_numpy(),'lightgbm_prediction':pred,'prediction':blend}).to_csv(OUT/f'{name}_predictions.csv',index=False)
            del model
        trials.append(row)
        completed_path.write_text(json.dumps(trials,indent=2),encoding='utf-8')
        pd.DataFrame([{k:v for k,v in r.items() if k!='columns'} for r in trials]).to_csv(OUT/'trials.csv',index=False)
        print(json.dumps({k:v for k,v in row.items() if k!='columns'}),flush=True)
        gc.collect()
    best=max(trials,key=lambda r:r['ensemble_auc'])
    report=dict(weights=weights,selected_weight=selected,baseline_ensemble_auc=baseline_score,
                trials=[{k:v for k,v in r.items() if k!='columns'} for r in trials],best_experiment=best['experiment'],
                best_fixed_auc=max(baseline_score,best['ensemble_auc']),parameters=params,catboost_branch='unchanged_v3_334_features')
    if best['ensemble_auc']>baseline_score:
        manifest={'experiment':best['experiment'],'columns':best['columns'],'parameters':params,'catboost_weight':w}
        manifest_path=OUT/f"{best['experiment']}_cv_manifest.json"
        if manifest_path.exists():
            assert json.loads(manifest_path.read_text())==manifest, '五折缓存配置不匹配，请另设输出目录'
        else:
            manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
        pred_oof=np.full(len(X),np.nan)
        cv_rows=[]
        for fold,(a,b) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(X,y),1):
            assert (oof.iloc[b].fold==fold).all()
            fold_path=OUT/f"{best['experiment']}_fold_{fold}.csv"
            if fold_path.exists():
                saved=pd.read_csv(fold_path).set_index('client_id').loc[X.index[b]]
                assert np.array_equal(saved.target.to_numpy(),y.iloc[b])
                pred=saved.lightgbm_prediction.to_numpy()
            else:
                print(f'\n最佳特征五折复核 {fold}/5',flush=True)
                model,pred=fit_model(a,b,best['columns'])
                pd.DataFrame({'client_id':X.index[b],'target':y.iloc[b].to_numpy(),'lightgbm_prediction':pred}).to_csv(fold_path,index=False)
                del model
            blend=(1-w)*pred+w*oof.iloc[b].catboost_prediction.to_numpy()
            pred_oof[b]=blend
            baseline=(1-w)*oof.iloc[b].lightgbm_prediction+w*oof.iloc[b].catboost_prediction
            row=dict(fold=fold,auc=float(roc_auc_score(y.iloc[b],blend)),baseline_auc=float(roc_auc_score(y.iloc[b],baseline)))
            cv_rows.append(row)
            pd.DataFrame(cv_rows).to_csv(OUT/'best_cv_scores.csv',index=False)
            print(json.dumps(row),flush=True)
            gc.collect()
        assert np.isfinite(pred_oof).all()
        pd.DataFrame({'client_id':X.index,'target':y.to_numpy(),'prediction':pred_oof,'fold':oof.fold.to_numpy()}).to_csv(OUT/'best_cv_predictions.csv',index=False)
        report['cv']=dict(folds=cv_rows,mean_auc=float(np.mean([r['auc'] for r in cv_rows])),
                           mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in cv_rows])),
                           oof_auc=float(roc_auc_score(y,pred_oof)))
        candidate=dict(version='v4_candidate',lightgbm_parameters=params,lightgbm_columns=best['columns'],
                       catboost_parameters=config['catboost_parameters'],catboost_features='v3_334_features',
                       weights={'lightgbm':1-w,'catboost':w},fixed_validation_auc=best['ensemble_auc'],cv=report['cv'],
                       lightgbm_fixed_validation_best_iteration=best['best_iteration'],source_report='outputs/v4_iteration/summary.json')
        (BASE/'v4_candidate_config.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    report['elapsed_seconds']=round(time.time()-started,1)
    (OUT/'summary.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
