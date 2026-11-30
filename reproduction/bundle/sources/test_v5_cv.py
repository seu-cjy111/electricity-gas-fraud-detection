# -*- coding: utf-8 -*-
"""Spyder F5：按交叉验证测试类别与计量质量特征，不提交线上。

前两折筛选两组人工指定特征，平均有改善的方案继续后三折。
复用已验证的 CatBoost 折外预测；LightGBM 在每折单独训练。
CV也参与模型选择，因此不是独立测试成绩。
"""
from pathlib import Path
import json
import hashlib
import gc
import time
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import make_submission_v4 as data

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v5_cv'


def additions(split='train'):
    OUT.mkdir(parents=True,exist_ok=True)
    cache=OUT/f'features_{split}.pkl'
    if cache.exists():
        return pd.read_pickle(cache)
    cols=['client_id','counter_type','counter_number','counter_code','tarif_type',
          'invoice_date','months_number','old_index','new_index']
    cons=[f'consommation_level_{i}' for i in range(1,5)]
    d=pd.read_csv(BASE/split/f'invoice_{split}.csv',usecols=cols+cons,
                  dtype={'counter_number':'string'})
    d['date']=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce')
    d['total']=d[cons].sum(axis=1,min_count=1).astype('float32')
    d=d.sort_values(['client_id','counter_type','counter_number','date'],kind='stable')
    vocabulary_path=OUT/'vocabulary.json'
    if split=='train':
        vocabulary={kind:{col:d.loc[d.counter_type.eq(kind),col].value_counts().head(12).index.astype(int).tolist()
                          for col in ['counter_code','tarif_type']} for kind in ['ELEC','GAZ']}
        vocabulary_path.write_text(json.dumps(vocabulary,indent=2),encoding='utf-8')
    else:
        vocabulary=json.loads(vocabulary_path.read_text())
    frames=[]
    for kind in ['ELEC','GAZ']:
        print(f'构建 {kind} 代码与计量质量特征',flush=True)
        p=d.loc[d.counter_type.eq(kind)].copy()
        g=p.groupby('client_id',sort=False)
        f=pd.DataFrame(index=g.size().index)
        for column,label in [('counter_code','code'),('tarif_type','tariff')]:
            counts=p.groupby(['client_id',column]).size().unstack(fill_value=0)
            dominant=counts.idxmax(axis=1)
            f[f'{kind}_v5_code_dominant_{label}']=dominant
            probs=counts.div(counts.sum(axis=1),axis=0)
            f[f'{kind}_v5_code_{label}_dominance']=probs.max(axis=1)
            f[f'{kind}_v5_code_{label}_entropy']=-(probs*np.log(probs.where(probs>0))).sum(axis=1)
            for code in vocabulary[kind][column]:
                f[f'{kind}_v5_code_{label}_{code}_share']=probs[code] if code in probs else 0.0
        # 保留原特征，新增“周期值合理”标记与保守归一化，不改写原始月份。
        months=pd.to_numeric(p.months_number,errors='coerce')
        p['invalid_period']=(~months.between(1,24)).astype('float32')
        p['monthly_valid_period']=p.total/months.where(months.between(1,24))
        meter=p.groupby(['client_id','counter_number'],sort=False)
        gaps=meter.date.diff().dt.days
        p['monthly_by_elapsed_days']=p.total/(gaps.where(gaps.between(15,730))/30.4375)
        delta=p.new_index-p.old_index
        p['reading_consumption_mismatch']=(abs(delta-p.total)>1).astype('float32')
        p['same_index_positive_consumption']=((delta==0)&(p.total>0)).astype('float32')
        p['positive_index_zero_consumption']=((delta>0)&(p.total==0)).astype('float32')
        p['reading_delta_vs_consumption']=delta/p.total.where(p.total>0)
        p['negative_consumption']=(p[cons]<0).any(axis=1).astype('float32')
        aggs={c:['mean','max'] for c in ['invalid_period','reading_consumption_mismatch',
              'same_index_positive_consumption','positive_index_zero_consumption','negative_consumption']}
        aggs.update({c:['mean','std','min','max','median'] for c in
                     ['monthly_valid_period','monthly_by_elapsed_days','reading_delta_vs_consumption']})
        quality=p.groupby('client_id',sort=False).agg(aggs)
        quality.columns=[f'{kind}_v5_quality_{a}_{b}' for a,b in quality.columns]
        frames.append(f.join(quality))
        del p,g,meter,quality
        gc.collect()
    features=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    features.to_pickle(cache)
    return features


def main():
    started=time.time()
    OUT.mkdir(parents=True,exist_ok=True)
    config=json.loads((BASE/'best_auc_config.json').read_text(encoding='utf-8'))
    X,y,_=data.features('train')
    original=config['lightgbm_columns']
    X=X.join(additions(),validate='one_to_one')
    code=[c for c in X if '_v5_code_' in c]
    quality=[c for c in X if '_v5_quality_' in c]
    groups={'code':original+code,'code_and_quality':original+code+quality}
    baseline=pd.read_csv(BASE/'outputs/v4_iteration/best_cv_predictions.csv').set_index('client_id').loc[X.index]
    cat=pd.read_csv(BASE/'outputs/catboost_validation/cv_predictions.csv').set_index('client_id').loc[X.index]
    assert np.array_equal(baseline.target.to_numpy(),y.to_numpy())
    assert np.array_equal(cat.target.to_numpy(),y.to_numpy())
    folds=list(StratifiedKFold(n_splits=5,shuffle=True,random_state=42).split(X,y))
    w=config['weights']['catboost']
    params=config['lightgbm_parameters']
    signature={'params':params,'groups':groups,'weight':w,'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    manifest=OUT/'manifest.json'
    if manifest.exists():
        assert json.loads(manifest.read_text())==signature,'配置变更，请更换输出目录'
    else:
        manifest.write_text(json.dumps(signature,indent=2),encoding='utf-8')
    rows=[]

    def run(name,fold):
        a,b=folds[fold-1]
        assert (baseline.iloc[b].fold==fold).all() and (cat.iloc[b].fold==fold).all()
        path=OUT/f'{name}_fold_{fold}.csv'
        print(f'\n{name}，第{fold}折，{len(groups[name])}个特征',flush=True)
        best_iteration=None
        if path.exists():
            saved=pd.read_csv(path).set_index('client_id').loc[X.index[b]]
            assert np.array_equal(saved.target.to_numpy(),y.iloc[b].to_numpy())
            pred=saved.lightgbm_prediction.to_numpy()
        else:
            xa,xb=X.iloc[a][groups[name]].copy(),X.iloc[b][groups[name]].copy()
            categorical=['disrict','client_catg','region']+[c for c in groups[name] if '_dominant_code' in c or '_dominant_tariff' in c]
            for c in categorical:
                categories=sorted(xa[c].dropna().unique())
                xa[c]=pd.Categorical(xa[c],categories=categories)
                xb[c]=pd.Categorical(xb[c],categories=categories)
            model=data.v2.lgb.LGBMClassifier(n_estimators=5000,**params)
            model.fit(xa,y.iloc[a],eval_set=[(xb,y.iloc[b])],eval_metric='auc',
                      callbacks=[data.v2.lgb.early_stopping(240,first_metric_only=True),data.v2.lgb.log_evaluation(400)])
            pred=model.predict_proba(xb)[:,1]
            best_iteration=int(model.best_iteration_)
            pd.DataFrame({'client_id':X.index[b],'target':y.iloc[b].to_numpy(),'lightgbm_prediction':pred}).to_csv(path,index=False)
            pd.DataFrame({'feature':groups[name],'importance':model.feature_importances_}).sort_values(
                'importance',ascending=False).to_csv(OUT/f'{name}_importance_fold{fold}.csv',index=False)
            del xa,xb,model
            gc.collect()
        blend=(1-w)*pred+w*cat.iloc[b].catboost_prediction.to_numpy()
        score=float(roc_auc_score(y.iloc[b],blend))
        old=float(roc_auc_score(y.iloc[b],baseline.iloc[b].prediction))
        row=dict(experiment=name,fold=fold,auc=score,baseline_auc=old,improvement=score-old,
                 lightgbm_auc=float(roc_auc_score(y.iloc[b],pred)),best_iteration=best_iteration)
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/'fold_scores.csv',index=False)
        print(json.dumps(row),flush=True)
        return blend

    # 先用相同两折筛选，不挑单折或更换随机种子追逐高分。
    for name in groups:
        for fold in [1,2]:
            run(name,fold)
    screening={name:float(np.mean([r['improvement'] for r in rows if r['experiment']==name])) for name in groups}
    best=max(screening,key=screening.get)
    report=dict(screening_improvement=screening,screening_folds=[1,2],selected=best,
                parameters=params,catboost_weight=w,baseline_cv_mean=config['cv_mean_auc'],
                audit_report='outputs/generalization_audit/report.json')
    (OUT/'screening.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    if screening[best]>0:
        for fold in [3,4,5]:
            run(best,fold)
        selected=[r for r in rows if r['experiment']==best]
        scores=np.full(len(X),np.nan)
        fold_ids=np.full(len(X),-1)
        for fold,(_,b) in enumerate(folds,1):
            saved=pd.read_csv(OUT/f'{best}_fold_{fold}.csv').set_index('client_id').loc[X.index[b]]
            scores[b]=(1-w)*saved.lightgbm_prediction.to_numpy()+w*cat.iloc[b].catboost_prediction.to_numpy()
            fold_ids[b]=fold
        assert np.isfinite(scores).all()
        pd.DataFrame({'client_id':X.index,'target':y.to_numpy(),'fold':fold_ids,'prediction':scores}).to_csv(OUT/'selected_oof.csv',index=False)
        report['cv']=dict(mean_auc=float(np.mean([r['auc'] for r in selected])),
                           mean_improvement=float(np.mean([r['improvement'] for r in selected])),
                           improved_folds=sum(r['improvement']>0 for r in selected),
                           oof_auc=float(roc_auc_score(y,scores)),folds=selected)
        candidate=dict(version='v5_cv_candidate',lightgbm_parameters=params,lightgbm_columns=groups[best],
                       categorical_columns=['disrict','client_catg','region']+[c for c in groups[best] if '_dominant_' in c],
                       catboost_parameters=config['catboost_parameters'],catboost_features='v3_334_features',
                       weights=config['weights'],cv=report['cv'],source_report='outputs/v5_cv/report.json',
                       fixed_validation_auc=None,note='仅本地交叉验证，未生成或提交线上文件。')
        (BASE/'v5_candidate_config.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8')
    report['elapsed_seconds']=round(time.time()-started,1)
    report['note']='前两折参与特征筛选，五折结果并非独立测试估计；不保证线上提升。'
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
