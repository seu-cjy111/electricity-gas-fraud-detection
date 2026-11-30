# -*- coding: utf-8 -*-
"""Spyder F5：依次更新CatBoost、重调LightGBM、测试变化/分布特征。

两折筛选后对胜出方案完成五折，并用seed=2027另划20%复核。
各阶段的CV参与选择，不是独立测试估计。不生成或上传提交文件。
"""
from pathlib import Path
import json
import hashlib
import time
import gc
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold,train_test_split
import make_submission_v4 as data
import test_v5_cv as v5

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v6_iteration'


def extra_features():
    path=OUT/'transition_distribution.pkl'
    if path.exists():
        return pd.read_pickle(path)
    cons=[f'consommation_level_{i}' for i in range(1,5)]
    cols=['client_id','counter_type','counter_number','counter_code','tarif_type','invoice_date','months_number']
    d=pd.read_csv(BASE/'train/invoice_train.csv',usecols=cols+cons,dtype={'counter_number':'string'})
    d['date']=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce')
    d['total']=d[cons].sum(axis=1,min_count=1).astype('float32')
    d['monthly']=d.total/d.months_number.where(d.months_number.between(1,24))
    d['zero']=d.total.eq(0).astype('float32')
    result=[]
    for kind in ['ELEC','GAZ']:
        print(f'准备 {kind} 代码变化与消耗分布特征',flush=True)
        p=d.loc[d.counter_type.eq(kind)].copy()
        keys=['client_id','counter_number']
        # 同表同日可能有多张账单，先汇总；多代码同日标记为歧义，不作确定切换判断。
        daily=p.groupby(keys+['date']).agg(code=('counter_code','max'),code_n=('counter_code','nunique'),
               tariff=('tarif_type','max'),tariff_n=('tarif_type','nunique'),monthly=('monthly','mean'),zero=('zero','min')).reset_index()
        daily=daily.sort_values(keys+['date'],kind='stable')
        g=daily.groupby(keys,sort=False)
        previous_monthly=g.monthly.shift()
        agg={}
        for code,n in [('code','code_n'),('tariff','tariff_n')]:
            previous=g[code].shift()
            valid=daily[n].eq(1)&g[n].shift().eq(1)&previous.notna()
            changed=valid&daily[code].ne(previous)
            daily[code+'_changed']=changed.astype('float32')
            daily[code+'_changed_ratio']=(daily.monthly/previous_monthly.where(previous_monthly>0)).where(changed)
            agg[code+'_changed']=['sum','mean']
            agg[code+'_changed_ratio']=['mean','min','max']
        transitions=daily.groupby('client_id',sort=False).agg(agg)
        transitions.columns=[f'{kind}_v6_transition_{a}_{b}' for a,b in transitions.columns]
        q=p.groupby('client_id').monthly.quantile([.1,.25,.5,.75,.9]).unstack()
        q.columns=['p10','p25','p50','p75','p90']
        q['iqr_vs_median']=(q.p75-q.p25)/q.p50.where(q.p50>0)
        q['p90_vs_p10']=q.p90/q.p10.where(q.p10>0)
        median=p.groupby('client_id').monthly.transform('median')
        q['over_3x_median_ratio']=(p.monthly.gt(median*3)&median.gt(0)).astype('float32').groupby(p.client_id).mean()
        q['below_quarter_median_ratio']=(p.monthly.lt(median*.25)&median.gt(0)).astype('float32').groupby(p.client_id).mean()
        boundary=(daily.client_id.ne(daily.client_id.shift())|daily.counter_number.ne(daily.counter_number.shift())|
                  daily.zero.ne(daily.zero.shift()))
        daily['block']=boundary.cumsum()
        runs=daily.loc[daily.zero.eq(1)].groupby('block').agg(client_id=('client_id','first'),
                 length=('date','size'),first=('date','min'),last=('date','max'))
        runs['days']=(runs['last']-runs['first']).dt.days
        runs=runs.groupby('client_id').agg(zero_run_length_max=('length','max'),zero_run_days_max=('days','max'))
        q=q.join(runs).fillna({'zero_run_length_max':0,'zero_run_days_max':0})
        q.columns=[f'{kind}_v6_distribution_{c}' for c in q]
        result.append(transitions.join(q))
        del p,daily,g
        gc.collect()
    output=pd.concat(result,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    output.to_pickle(path)
    return output


def main():
    started=time.time()
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((BASE/'v5_lightgbm_candidate_config.json').read_text(encoding='utf-8'))
    X,y,_=data.features('train')
    X=X.join(v5.additions(),validate='one_to_one')
    original=config['lightgbm_columns']
    X=X.join(extra_features(),validate='one_to_one')
    base_params=config['parameters']
    categorical=config['categorical_columns']
    cat_params=dict(iterations=1800,learning_rate=.05,depth=6,l2_leaf_reg=5,
                    border_count=64,loss_function='Logloss',eval_metric='AUC',
                    random_seed=42,thread_count=8,rsm=.85,allow_writing_files=False)
    signature=dict(source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   original=original,params=base_params,cat_params=cat_params)
    guard=OUT/'manifest.json'
    if guard.exists():
        assert json.loads(guard.read_text())==signature,'配置变更，请使用新的输出目录'
    else:
        guard.write_text(json.dumps(signature,indent=2),encoding='utf-8')
    splits=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(X,y))
    baseline=pd.read_csv(BASE/'outputs/v5_cv/lightgbm_selected_oof.csv').set_index('client_id').loc[X.index]
    assert np.array_equal(baseline.target.to_numpy(),y.to_numpy())
    rows=[]

    def train_predict(name,kind,columns,params,a,b,tag):
        folder=OUT/name
        folder.mkdir(exist_ok=True)
        path=folder/f'{tag}.csv'
        spec=dict(kind=kind,columns=columns,params=params)
        spec_path=folder/'configuration.json'
        if spec_path.exists():
            assert json.loads(spec_path.read_text())==spec
        else:
            spec_path.write_text(json.dumps(spec,indent=2),encoding='utf-8')
        if path.exists():
            saved=pd.read_csv(path).set_index('client_id').loc[X.index[b]]
            assert np.array_equal(saved.target.to_numpy(),y.iloc[b].to_numpy())
            return saved.prediction.to_numpy()
        print(f'\n训练 {name} {tag}，{len(columns)}个特征',flush=True)
        xa,xb=X.iloc[a][columns].copy(),X.iloc[b][columns].copy()
        if kind=='catboost':
            for c in categorical:
                xa[c]=xa[c].fillna(-999).astype('int64').astype(str)
                xb[c]=xb[c].fillna(-999).astype('int64').astype(str)
            model=data.catboost.CatBoostClassifier(**params)
            model.fit(data.catboost.Pool(xa,y.iloc[a],cat_features=categorical),
                      eval_set=data.catboost.Pool(xb,y.iloc[b],cat_features=categorical),
                      early_stopping_rounds=150,use_best_model=True,verbose=300)
            iteration=int(model.get_best_iteration())+1
        else:
            for c in categorical:
                categories=sorted(xa[c].dropna().unique())
                xa[c]=pd.Categorical(xa[c],categories=categories)
                xb[c]=pd.Categorical(xb[c],categories=categories)
            model=data.v2.lgb.LGBMClassifier(n_estimators=5000,**params)
            model.fit(xa,y.iloc[a],eval_set=[(xb,y.iloc[b])],eval_metric='auc',
                      callbacks=[data.v2.lgb.early_stopping(240,first_metric_only=True),data.v2.lgb.log_evaluation(400)])
            iteration=int(model.best_iteration_)
        pred=model.predict_proba(xb)[:,1]
        pd.DataFrame({'client_id':X.index[b],'target':y.iloc[b].to_numpy(),'prediction':pred}).to_csv(path,index=False)
        (folder/f'{tag}_metrics.json').write_text(json.dumps(dict(auc=float(roc_auc_score(y.iloc[b],pred)),best_iteration=iteration)),encoding='utf-8')
        del xa,xb,model
        gc.collect()
        return pred

    def fold_predictions(name,kind,columns,params,fold):
        a,b=splits[fold-1]
        assert (baseline.iloc[b].fold==fold).all()
        return train_predict(name,kind,columns,params,a,b,f'fold_{fold}')

    def screen(name,columns,params):
        scores=[]
        for fold in [1,2]:
            _,b=splits[fold-1]
            pred=fold_predictions(name,'lightgbm',columns,params,fold)
            auc=float(roc_auc_score(y.iloc[b],pred))
            rows.append(dict(experiment=name,fold=fold,auc=auc))
            scores.append(auc)
            pd.DataFrame(rows).to_csv(OUT/'screening_scores.csv',index=False)
        return dict(name=name,columns=columns,params=params,screen_auc=float(np.mean(scores)))

    # 1. 先更新CatBoost：两折筛选，保留旧模型结果以便回退。
    cat_screen=[]
    for fold in [1,2]:
        _,b=splits[fold-1]
        pred=fold_predictions('catboost_v5','catboost',original,cat_params,fold)
        old=baseline.iloc[b].lightgbm_prediction.to_numpy()
        cat_screen.append(dict(fold=fold,catboost_auc=float(roc_auc_score(y.iloc[b],pred)),
                               baseline_auc=float(roc_auc_score(y.iloc[b],old)),
                               blend_25=float(roc_auc_score(y.iloc[b],.75*old+.25*pred)),
                               blend_50=float(roc_auc_score(y.iloc[b],.5*old+.5*pred))))
        (OUT/'catboost_screening.json').write_text(json.dumps(cat_screen,indent=2),encoding='utf-8')
        print('CatBoost两折筛选：'+json.dumps(cat_screen[-1]),flush=True)
    # 2. 第五版LightGBM三组参数对照，使用相同的两折。
    base_screen=float(np.mean([roc_auc_score(y.iloc[b],baseline.iloc[b].lightgbm_prediction) for _,b in splits[:2]]))
    best=dict(name='baseline_v5',columns=original,params=base_params,screen_auc=base_screen)
    trials=[]
    for name,changes in [('leaves15_min120',dict(num_leaves=15,min_child_samples=120)),
                         ('leaves63_min200',dict(num_leaves=63,min_child_samples=200)),
                         ('lambda10',dict(reg_lambda=10))]:
        result=screen(name,original,base_params|changes)
        trials.append(result)
        if result['screen_auc']>best['screen_auc']:
            best=result
    # 3. 代码切换；4. 分位数、极端消耗、零消耗持续时间。
    for name,marker in [('add_transitions','_v6_transition_'),('add_distributions','_v6_distribution_')]:
        columns=best['columns']+[c for c in X if marker in c]
        result=screen(name,columns,best['params'])
        trials.append(result)
        if result['screen_auc']>best['screen_auc']:
            best=result
    (OUT/'screening_selection.json').write_text(json.dumps(dict(baseline_screen_auc=base_screen,trials=trials,best=best),indent=2),encoding='utf-8')
    # 在两折上预选一个融合权重；后续五折不逐折挑权重。
    weights=[]
    for w in [0,.25,.5,1.0]:
        scores=[]
        for fold in [1,2]:
            _,b=splits[fold-1]
            lp=baseline.iloc[b].lightgbm_prediction.to_numpy() if best['name']=='baseline_v5' else fold_predictions(best['name'],'lightgbm',best['columns'],best['params'],fold)
            cp=fold_predictions('catboost_v5','catboost',original,cat_params,fold)
            scores.append(float(roc_auc_score(y.iloc[b],(1-w)*lp+w*cp)))
        weights.append(dict(catboost_weight=w,mean_auc=float(np.mean(scores))))
    weight=max(weights,key=lambda r:r['mean_auc'])['catboost_weight']
    print('筛选胜出：'+best['name']+'，CatBoost权重 '+str(weight),flush=True)
    # 完成胜出方案的五折。CatBoost只有融合入选才追加后三折训练。
    oof=np.full(len(X),np.nan)
    fold_ids=np.full(len(X),-1)
    cv=[]
    for fold,(a,b) in enumerate(splits,1):
        lp=baseline.iloc[b].lightgbm_prediction.to_numpy() if best['name']=='baseline_v5' else fold_predictions(best['name'],'lightgbm',best['columns'],best['params'],fold)
        cp=fold_predictions('catboost_v5','catboost',original,cat_params,fold) if weight>0 else np.zeros(len(b))
        pred=(1-weight)*lp+weight*cp
        oof[b],fold_ids[b]=pred,fold
        cv.append(dict(fold=fold,auc=float(roc_auc_score(y.iloc[b],pred)),baseline_auc=float(roc_auc_score(y.iloc[b],baseline.iloc[b].lightgbm_prediction))))
        pd.DataFrame(cv).to_csv(OUT/'selected_cv_scores.csv',index=False)
        print('胜出方案复核：'+json.dumps(cv[-1]),flush=True)
    assert np.isfinite(oof).all()
    pd.DataFrame({'client_id':X.index,'target':y.to_numpy(),'fold':fold_ids,'prediction':oof}).to_csv(OUT/'selected_oof.csv',index=False)
    # 新划分：旧/新都重新训练，不复用不同划分的折外预测，以免泄漏。
    a,b=train_test_split(np.arange(len(X)),test_size=.2,stratify=y,random_state=2027)
    old_pred=train_predict('fresh_baseline_v5','lightgbm',original,base_params,a,b,'seed2027')
    new_lgb=old_pred if best['name']=='baseline_v5' else train_predict('fresh_selected_lgb','lightgbm',best['columns'],best['params'],a,b,'seed2027')
    new_cat=train_predict('fresh_catboost_v5','catboost',original,cat_params,a,b,'seed2027') if weight>0 else np.zeros(len(b))
    fresh=dict(seed=2027,baseline_auc=float(roc_auc_score(y.iloc[b],old_pred)),selected_auc=float(roc_auc_score(y.iloc[b],(1-weight)*new_lgb+weight*new_cat)))
    report=dict(catboost_screening=cat_screen,best_lightgbm=best,weight_screening=weights,selected_catboost_weight=weight,
                cv=dict(folds=cv,mean_auc=float(np.mean([r['auc'] for r in cv])),baseline_mean_auc=float(np.mean([r['baseline_auc'] for r in cv])),
                        oof_auc=float(roc_auc_score(y,oof))),fresh_split=fresh,elapsed_seconds=round(time.time()-started,1),
                note='两折用于筛选，另一随机划分复核仍使用同一批历史客户；没有独立新标签，不能保证线上提升。未生成或提交线上文件。')
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    candidate=dict(version='v6_cv_candidate',lightgbm_parameters=best['params'],lightgbm_columns=best['columns'],
                   categorical_columns=categorical,catboost_parameters=cat_params,catboost_columns=original,
                   weights={'lightgbm':1-weight,'catboost':weight},cv=report['cv'],fresh_split=fresh,source_report='outputs/v6_iteration/report.json')
    (BASE/'v6_candidate_config.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k!='best_lightgbm'},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
