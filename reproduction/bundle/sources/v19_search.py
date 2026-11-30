# -*- coding: utf-8 -*-
"""第十九轮共用训练和核验：冻结旧版，排除浮点假收益，支持分阶段恢复。"""
from pathlib import Path
import gc
import hashlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import v10_search_common as shared
from v18_support import Experiment as LegacyExperiment
from v18_support import BASE,clone,digest,fingerprint,read_json,save_json
from blend_methods_v12 import combine

OUT=BASE/'outputs/v19_search'
MIN_GAIN=1e-6


class Experiment(LegacyExperiment):
    def prediction(self,spec,tag):
        fresh=tag=='seed2027'
        folder=BASE/spec['fresh_folder' if fresh else 'folder']
        if not folder.resolve().is_relative_to(OUT.resolve()):
            return super().prediction(spec,tag)
        a,b=self.fresh if fresh else self.folds[int(tag.split('_')[-1])-1]
        path=folder/f'{tag}.csv'
        key=str(path)
        if key in self.cache:
            return self.cache[key]
        folder.mkdir(parents=True,exist_ok=True)
        signature=dict(model=spec,split_seed=2027 if fresh else 42,implementation_sha256=digest(__file__))
        guard=folder/f'{tag}_configuration.json'
        if guard.exists():
            assert read_json(guard)==signature,'参数或训练逻辑改变，请更换实验目录'
        else:
            save_json(guard,signature)
        if not path.exists():
            started=time.time()
            X=self.load_features()
            columns,cats=spec['columns'],spec['categorical']
            xa,xb=X.iloc[a][columns].copy(),X.iloc[b][columns].copy()
            kind,params=spec['kind'],clone(spec['parameters'])
            options=spec.get('fit_options',{})
            for col in cats:
                if kind in ['catboost','xgboost']:
                    xa[col]=xa[col].fillna(-999).astype('int64').astype(str)
                    xb[col]=xb[col].fillna(-999).astype('int64').astype(str)
                if kind!='catboost':
                    levels=sorted(xa[col].dropna().unique())
                    xa[col]=pd.Categorical(xa[col],categories=levels)
                    xb[col]=pd.Categorical(xb[col],categories=levels)
            save_json(OUT/'progress.json',dict(model=folder.name,split=tag,status='training',started_at=time.strftime('%Y-%m-%d %H:%M:%S')))
            print(f'\n训练 {folder.name} {tag}，{len(columns)} 项特征',flush=True)
            if kind=='lightgbm':
                from pairwise_model_runtime import training_parameters
                maximum=params.pop('n_estimators',5000)
                params=training_parameters(spec,params)
                fitted=shared.data.v2.lgb.LGBMClassifier(n_estimators=maximum,**params)
                fitted.fit(xa,self.y.iloc[a],eval_set=[(xb,self.y.iloc[b])],eval_metric='auc',
                           callbacks=[shared.data.v2.lgb.early_stopping(options.get('early_stopping_rounds',240),first_metric_only=True),
                                      shared.data.v2.lgb.log_evaluation(400)])
                iteration=int(fitted.best_iteration_)
            elif kind=='catboost':
                fitted=shared.data.catboost.CatBoostClassifier(**params)
                fitted.fit(shared.data.catboost.Pool(xa,self.y.iloc[a],cat_features=cats),
                           eval_set=shared.data.catboost.Pool(xb,self.y.iloc[b],cat_features=cats),
                           early_stopping_rounds=options.get('early_stopping_rounds',150),use_best_model=True,verbose=300)
                iteration=int(fitted.get_best_iteration())+1
            else:
                fitted=shared.xgb.XGBClassifier(**params)
                fitted.fit(xa,self.y.iloc[a],eval_set=[(xb,self.y.iloc[b])],verbose=400)
                iteration=int(fitted.best_iteration)+1
            if kind=='lightgbm' and spec.get('pairwise_objective_signature'):
                from pairwise_model_runtime import predict_pairwise
                pred=predict_pairwise(fitted,xb,spec).astype('float64')
            else:
                pred=fitted.predict_proba(xb)[:,1].astype('float64')
            assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            pd.DataFrame(dict(client_id=self.index[b],target=self.y.iloc[b].to_numpy(),prediction=pred)).to_csv(path,index=False)
            save_json(folder/f'{tag}_metrics.json',dict(auc=float(roc_auc_score(self.y.iloc[b],pred)),
                      best_iteration=iteration,elapsed_seconds=round(time.time()-started,2)))
            del fitted,xa,xb
            gc.collect()
        # 初次训练和恢复时都用同一种CSV解码值，秩融合可逐位复算。
        saved=pd.read_csv(path).set_index('client_id')
        assert saved.index.is_unique and len(saved)==len(b)
        saved=saved.loc[self.index[b]]
        assert np.array_equal(saved.target,self.y.iloc[b])
        pred=saved.prediction.to_numpy()
        assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
        self.cache[key]=pred
        return pred

    def blend(self,state,tag):
        values,weights,seen=[],[],{}
        for key,spec in state['models'].items():
            weight=state['weights'][key]
            if weight<=0:
                continue
            pred=np.asarray(self.prediction(spec,tag),dtype='float64')
            signature=hashlib.sha256(pred.tobytes()).hexdigest()
            if signature in seen:
                i=seen[signature]
                assert np.array_equal(values[i],pred)
                weights[i]+=weight
            else:
                seen[signature]=len(values)
                values.append(pred)
                weights.append(weight)
        return combine(np.column_stack(values),weights,state.get('blend_method','probability'))

    def complete(self,candidate,baseline,name):
        rows,fold_ids,oof=[],np.zeros(len(self.y),dtype=int),np.full(len(self.y),np.nan)
        for f,(_,b) in enumerate(self.folds,1):
            pred,old=self.blend(candidate,f'fold_{f}'),self.blend(baseline,f'fold_{f}')
            oof[b],fold_ids[b]=pred,f
            rows.append(dict(fold=f,auc=float(roc_auc_score(self.y.iloc[b],pred)),baseline_auc=float(roc_auc_score(self.y.iloc[b],old))))
            pd.DataFrame(rows).to_csv(OUT/f'{name}_cv_scores.csv',index=False)
            print(name+' 五折复核：'+json.dumps(rows[-1]),flush=True)
        _,b=self.fresh
        fresh=dict(seed=2027,selected_auc=float(roc_auc_score(self.y.iloc[b],self.blend(candidate,'seed2027'))),
                   baseline_auc=float(roc_auc_score(self.y.iloc[b],self.blend(baseline,'seed2027'))))
        cv=dict(folds=rows,mean_auc=float(np.mean([r['auc'] for r in rows])),oof_auc=float(roc_auc_score(self.y,oof)),
                mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in rows])))
        passed=cv['mean_improvement']>MIN_GAIN and fresh['selected_auc']-fresh['baseline_auc']>MIN_GAIN
        report=dict(cv=cv,fresh_split=fresh,promoted=bool(passed),baseline_version=baseline['version'])
        selected=clone(candidate)
        selected.update(cv=cv,fresh_split=fresh,source_report=f'outputs/v19_search/{name}_report.json')
        pd.DataFrame(dict(client_id=self.index,target=self.y.to_numpy(),fold=fold_ids,prediction=oof)).to_csv(OUT/f'{name}_oof.csv',index=False)
        save_json(OUT/f'{name}_report.json',report)
        save_json(OUT/f'{name}_candidate.json',selected)
        print(name+' 复核完成：'+json.dumps(report,ensure_ascii=False),flush=True)
        return selected if passed else clone(baseline),report


def context():
    shared.OUT=OUT
    OUT.mkdir(parents=True,exist_ok=True)
    return Experiment()


def best_key(state,kind):
    return max((k for k,m in state['models'].items() if m['kind']==kind and state['weights'][k]>0),
               key=lambda k:(state['weights'][k],len(state['models'][k]['columns'])))


def variants(state,key,name,changes,fit_options=None):
    spec=clone(state['models'][key])
    spec.update(folder=f'outputs/v19_search/{name}',fresh_folder=f'outputs/v19_search/{name}',existing_only=False,
                search_implementation_sha256=digest(__file__))
    spec.pop('fresh_restore_float32',None)
    spec['parameters'].update(changes)
    if fit_options is not None:
        spec['fit_options']=fit_options
    result=[]
    for fraction in [.25,.5,1.]:
        c=clone(state)
        c['models'][name]=clone(spec)
        c['weights'][key]=state['weights'][key]*(1-fraction)
        c['weights'][name]=state['weights'][key]*fraction
        c['version']=f'{name}_fraction_{fraction}'
        result.append(c)
    return result


def stage(ctx,baseline,name,candidates):
    report_path,after=OUT/f'{name}_stage_report.json',OUT/f'after_{name}.json'
    if report_path.exists() and after.exists():
        report=read_json(report_path)
        assert report['baseline_sha256']==fingerprint(baseline) and report['retained_sha256']==digest(after)
        print(name+' 复用已完成的检查点',flush=True)
        return read_json(after)
    old=ctx.scores(baseline)
    rows=[]
    for c in candidates:
        assert min(c['weights'].values())>=0 and abs(sum(c['weights'].values())-1)<1e-12
        scores=ctx.scores(c)
        gain=float(np.mean(scores)-np.mean(old))
        both=all(a-b>1e-7 for a,b in zip(scores,old))
        eligible=gain>1e-5 or (gain>2e-6 and both)
        row=dict(experiment=c['version'],fold1_auc=scores[0],fold2_auc=scores[1],baseline_fold1_auc=old[0],
                 baseline_fold2_auc=old[1],improvement=gain,eligible_for_full_check=bool(eligible))
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/f'{name}_screening.csv',index=False)
        print(name+' 初筛：'+json.dumps(row),flush=True)
    eligible=[i for i,r in enumerate(rows) if r['eligible_for_full_check']]
    selected=max(eligible or list(range(len(rows))),key=lambda i:rows[i]['improvement'])
    report=dict(screening=rows,screening_folds=[1,2],selected=rows[selected]['experiment'],
                screening_improvement=rows[selected]['improvement'],stage_promoted=False,
                baseline_sha256=fingerprint(baseline),baseline_version=baseline['version'])
    if eligible:
        retained,full=ctx.complete(candidates[selected],baseline,name)
        report.update(cv=clone(full['cv']),fresh_split=clone(full['fresh_split']),stage_promoted=full['promoted'])
    else:
        retained=clone(baseline)
        print(name+' 无有效初筛收益，保留基准',flush=True)
    save_json(after,retained)
    report['retained_sha256']=digest(after)
    save_json(report_path,report)
    save_json(OUT/'current_best_checkpoint.json',retained)
    return retained


def finalize(ctx,retained,names):
    state=clone(retained)
    reference=read_json('v18_candidate_config.json')
    rows,fold_ids,oof=[],np.zeros(len(ctx.y),dtype=int),np.full(len(ctx.y),np.nan)
    for f,(_,b) in enumerate(ctx.folds,1):
        pred,old=ctx.blend(state,f'fold_{f}'),ctx.blend(reference,f'fold_{f}')
        oof[b],fold_ids[b]=pred,f
        rows.append(dict(fold=f,auc=float(roc_auc_score(ctx.y.iloc[b],pred)),baseline_auc=float(roc_auc_score(ctx.y.iloc[b],old))))
    cv=dict(folds=rows,mean_auc=float(np.mean([r['auc'] for r in rows])),oof_auc=float(roc_auc_score(ctx.y,oof)),
            mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in rows])))
    _,b=ctx.fresh
    fresh=dict(seed=2027,selected_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,'seed2027'))),
               baseline_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(reference,'seed2027'))))
    assert np.isfinite(oof).all() and ((oof>=0)&(oof<=1)).all()
    state.update(version='v19_local_candidate',selected_stage_version=state['version'],cv=cv,fresh_split=fresh,
                 source_report='outputs/v19_search/report.json')
    save_json('v19_candidate_config.json',state)
    reports={name:read_json(OUT/f'{name}_stage_report.json') for name in names}
    promoted=cv['mean_improvement']>MIN_GAIN and fresh['selected_auc']-fresh['baseline_auc']>MIN_GAIN
    save_json(OUT/'report.json',dict(cv=cv,fresh_split=fresh,stages=reports,weights=state['weights'],promoted=promoted))
    pd.DataFrame(dict(client_id=ctx.index,target=ctx.y.to_numpy(),fold=fold_ids,prediction=oof)).to_csv(OUT/'selected_oof.csv',index=False)
    for file,sha in read_json(OUT/'runner_manifest.json')['preserved_files'].items():
        assert digest(BASE/file)==sha
    lines=['# 第十九轮验证记录','','以冻结的第18版为基准。每个新参数方向先比较相同客户的前两折，再补全五折和另一历史划分。','',
           '| 阶段 | 初筛平均变化 | 五折平均AUC | 是否纳入 |','|---|---:|---:|---|']
    for name,r in reports.items():
        value=f'{r["cv"]["mean_auc"]:.9f}' if 'cv' in r else '未扩大训练'
        lines.append(f'| {name} | {r["screening_improvement"]:+.9f} | {value} | {"是" if r["stage_promoted"] else "否"} |')
    lines+=['',f'最终五折平均AUC {cv["mean_auc"]:.9f}；整体折外AUC {cv["oof_auc"]:.9f}；另一历史划分 {fresh["selected_auc"]:.9f}。','',
            '五折平均及另一划分均提高超过0.000001才保留。重复原始预测在融合前合并，排除浮点加法制造的假收益。',
            '这些验证均参与选择，仍属于同批历史客户，并非独立新测试或线上成绩。未自动上传；旧版配置及CSV保持原样。','']
    (BASE/'第十九轮验证说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print('第十九轮完成：'+json.dumps(dict(cv=cv,fresh_split=fresh,promoted=promoted),ensure_ascii=False),flush=True)
