# -*- coding: utf-8 -*-
"""第十八轮工具：冻结旧版、复用预测、按相同客户划分确认收益。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import v10_search_common as shared
from v10_search_common import BASE, read_json, save_json
from v17_support import StableExperiment

OUT=BASE/'outputs/v18_search'


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,ensure_ascii=False).encode()).hexdigest()


def clone(value):
    return json.loads(json.dumps(value))


class Experiment(StableExperiment):
    def prediction(self,model,tag):
        pred=super().prediction(model,tag)
        folder=BASE/model['fresh_folder' if tag=='seed2027' else 'folder']
        if folder.resolve().is_relative_to(OUT.resolve()):
            _,b=self.fresh if tag=='seed2027' else self.folds[int(tag.split('_')[-1])-1]
            path=folder/f'{tag}.csv'
            saved=pd.read_csv(path).set_index('client_id')
            assert saved.index.is_unique and len(saved)==len(b)
            saved=saved.loc[self.index[b]]
            assert np.array_equal(saved.target,self.y.iloc[b])
            pred=saved.prediction.to_numpy()
            self.cache[str(path)]=pred
        return pred


def context():
    shared.OUT=OUT
    return Experiment()


def variant(state,key,name,columns=None,changes=None,signature=None):
    spec=clone(state['models'][key])
    spec.update(folder=f'outputs/v18_search/{name}',fresh_folder=f'outputs/v18_search/{name}',
                existing_only=False,v18_support_sha256=digest(__file__))
    spec.pop('fresh_restore_float32',None)
    if columns is not None:
        assert len(columns)==len(set(columns))
        spec['columns']=columns
    spec['parameters'].update(changes or {})
    spec.update(signature or {})
    trials=[]
    for fraction in [.5,1.]:
        trial=clone(state)
        trial['models'][name]=clone(spec)
        trial['weights'][key]=state['weights'][key]*(1-fraction)
        trial['weights'][name]=state['weights'][key]*fraction
        trial['version']=f'{name}_fraction_{fraction}'
        trials.append(trial)
    return trials


def best_key(state,kind):
    keys=[k for k,m in state['models'].items() if m['kind']==kind and state['weights'][k]>0]
    return max(keys,key=lambda k:(state['weights'][k],len(state['models'][k]['columns'])))


def family_candidates(state):
    totals={kind:sum(state['weights'][k] for k,m in state['models'].items() if m['kind']==kind)
            for kind in ['lightgbm','catboost','xgboost']}
    candidates=[]
    for cat_delta in [-.05,0.,.05]:
        for xgb_delta in [-.05,0.,.05]:
            target=dict(catboost=totals['catboost']+cat_delta,xgboost=totals['xgboost']+xgb_delta)
            target['lightgbm']=1-target['catboost']-target['xgboost']
            assert min(target.values())>0
            c=clone(state)
            if cat_delta!=0 or xgb_delta!=0:
                for k,m in c['models'].items():
                    c['weights'][k]*=target[m['kind']]/totals[m['kind']]
            c['version']=f'family_cat{target["catboost"]:.3f}_xgb{target["xgboost"]:.3f}'
            candidates.append(c)
    return candidates


def branch_candidates(state):
    cats=['cat_peer_515','cat_border128']
    lights=['lightgbm_peer','lgb_peer_time']
    candidates=[]
    for cat_share in [.25,.5,.75]:
        for time_share in [.25,.5,.75]:
            c=clone(state)
            for keys,share in [(cats,cat_share),(lights,time_share)]:
                total=sum(state['weights'][k] for k in keys)
                c['weights'][keys[0]],c['weights'][keys[1]]=total*(1-share),total*share
            c['version']=f'branches_cat128_{cat_share}_time_{time_share}'
            candidates.append(c)
    return candidates


def stage(ctx,baseline,name,candidates,folds=(1,2)):
    report_path,after_path=OUT/f'{name}_stage_report.json',OUT/f'after_{name}.json'
    if report_path.exists() and after_path.exists():
        report=read_json(report_path)
        assert report['baseline_sha256']==fingerprint(baseline)
        assert report['retained_sha256']==digest(after_path)
        print(f'{name} 已完成，复用检查点',flush=True)
        return read_json(after_path)
    baseline_scores=ctx.scores(baseline,folds=folds)
    rows=[]
    for c in candidates:
        assert abs(sum(c['weights'].values())-1)<1e-12 and min(c['weights'].values())>=0
        scores=ctx.scores(c,folds=folds)
        row=dict(experiment=c['version'],mean_auc=float(np.mean(scores)),
                 baseline_mean_auc=float(np.mean(baseline_scores)),
                 improvement=float(np.mean(scores)-np.mean(baseline_scores)))
        row.update({f'fold{f}_auc':score for f,score in zip(folds,scores)})
        rows.append(row)
        pd.DataFrame(rows).to_csv(OUT/f'{name}_screening.csv',index=False)
        print(name+' 初筛：'+json.dumps(row),flush=True)
    best=max(range(len(rows)),key=lambda i:rows[i]['improvement'])
    both=all(rows[best][f'fold{f}_auc']>old for f,old in zip(folds,baseline_scores))
    report=dict(screening=rows,screening_folds=list(folds),selected=rows[best]['experiment'],
                screening_improvement=rows[best]['improvement'],stage_promoted=False,
                baseline_version=baseline['version'],baseline_sha256=fingerprint(baseline))
    if rows[best]['improvement']>.0001 or (rows[best]['improvement']>0 and both):
        retained,full=ctx.complete(candidates[best],baseline,name)
        report.update(cv=clone(full['cv']),fresh_split=clone(full['fresh_split']),stage_promoted=full['promoted'])
    else:
        retained=clone(baseline)
        print(name+' 未通过初筛，保留基准',flush=True)
    save_json(after_path,retained)
    report['retained_sha256']=digest(after_path)
    save_json(report_path,report)
    return retained


def finalize(ctx,retained,names):
    state=clone(retained)
    reference=read_json('v17_candidate_config.json')
    rows,fold_ids,oof=[],np.zeros(len(ctx.y),dtype=int),np.full(len(ctx.y),np.nan)
    for f,(_,b) in enumerate(ctx.folds,1):
        pred,old=ctx.blend(state,f'fold_{f}'),ctx.blend(reference,f'fold_{f}')
        oof[b],fold_ids[b]=pred,f
        rows.append(dict(fold=f,auc=float(roc_auc_score(ctx.y.iloc[b],pred)),baseline_auc=float(roc_auc_score(ctx.y.iloc[b],old))))
    assert np.isfinite(oof).all() and ((oof>=0)&(oof<=1)).all()
    cv=dict(folds=rows,mean_auc=float(np.mean([r['auc'] for r in rows])),oof_auc=float(roc_auc_score(ctx.y,oof)),
            mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in rows])))
    _,b=ctx.fresh
    fresh=dict(seed=2027,selected_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,'seed2027'))),
               baseline_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(reference,'seed2027'))))
    state.update(version='v18_local_candidate',selected_stage_version=state['version'],cv=cv,fresh_split=fresh,
                 source_report='outputs/v18_search/report.json')
    save_json('v18_candidate_config.json',state)
    reports={name:read_json(OUT/f'{name}_stage_report.json') for name in names}
    promoted=cv['mean_improvement']>0 and fresh['selected_auc']>fresh['baseline_auc']
    save_json(OUT/'report.json',dict(cv=cv,fresh_split=fresh,stages=reports,weights=state['weights'],promoted=promoted))
    pd.DataFrame(dict(client_id=ctx.index,target=ctx.y.to_numpy(),fold=fold_ids,prediction=oof)).to_csv(OUT/'selected_oof.csv',index=False)
    guard=read_json(OUT/'runner_manifest.json')
    for file,sha in guard['preserved_files'].items():
        assert digest(BASE/file)==sha
    labels=dict(family_weights='三类模型总权重',branch_weights='CatBoost分箱和时间分支权重',
                xgb_time='XGBoost加入时间特征',cat_time='CatBoost加入时间特征',cat_iterations='CatBoost训练轮数上限')
    lines=['# 第十八轮验证记录','','第17版为基准；本轮不修改旧版模型或提交文件。','',
           '| 方向 | 初筛折 | 初筛平均变化 | 五折平均AUC | 是否纳入 |','|---|---|---:|---:|---|']
    for name,r in reports.items():
        score=f'{r["cv"]["mean_auc"]:.9f}' if 'cv' in r else '未扩大训练'
        lines.append(f'| {labels[name]} | {r["screening_folds"]} | {r["screening_improvement"]:+.9f} | {score} | {"是" if r["stage_promoted"] else "否"} |')
    lines+=['',f'最终候选五折平均AUC：{cv["mean_auc"]:.9f}；整体折外AUC：{cv["oof_auc"]:.9f}；另一历史划分：{fresh["selected_auc"]:.9f}。','',
            '初筛后通过五折平均及另一划分两项复核才纳入。训练轮数方向优先在原最佳轮数接近上限的折筛选，具体折号记录在表中。',
            '全部验证仍来自同批历史客户，且参与模型选择，不能当作独立新测试或线上得分。没有自动上传。','']
    (BASE/'第十八轮验证说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print('第十八轮完成：'+json.dumps(dict(cv=cv,fresh_split=fresh,promoted=promoted),ensure_ascii=False),flush=True)
