# -*- coding: utf-8 -*-
"""第十七轮实验工具；不修改历史训练代码或已生成的提交文件。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import v10_search_common as shared
from v10_search_common import BASE, read_json, save_json
from iterate_peer_v13 import PeerExperiment

OUT=BASE/'outputs/v17_search'


class StableExperiment(PeerExperiment):
    def prediction(self,model,tag):
        pred=super().prediction(model,tag)
        folder=BASE/model['fresh_folder' if tag=='seed2027' else 'folder']
        if folder.resolve().is_relative_to(OUT.resolve()):
            _,b=self.fresh if tag=='seed2027' else self.folds[int(tag.split('_')[-1])-1]
            path=folder/f'{tag}.csv'
            # 当次训练和恢复缓存都使用相同CSV解码值，消除秩融合的往返精度差异。
            saved=pd.read_csv(path).set_index('client_id').loc[self.index[b]]
            assert np.array_equal(saved.target,self.y.iloc[b])
            pred=saved.prediction.to_numpy()
            self.cache[str(path)]=pred
        return pred


def context():
    shared.OUT=OUT
    return StableExperiment()


def variant(state,key,name,columns=None,changes=None,signature=None):
    spec=json.loads(json.dumps(state['models'][key]))
    spec.update(folder=f'outputs/v17_search/{name}',fresh_folder=f'outputs/v17_search/{name}',existing_only=False,
                v17_support_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    spec.pop('fresh_restore_float32',None)
    if columns is not None:
        spec['columns']=columns
    spec['parameters'].update(changes or {})
    spec.update(signature or {})
    result=[]
    for fraction in [.5,1.]:
        c=json.loads(json.dumps(state))
        node=name
        c['models'][node]=spec
        c['weights'][node]=state['weights'][key]*fraction
        c['weights'][key]=state['weights'][key]*(1-fraction)
        c['version']=f'{name}_fraction_{fraction}'
        result.append(c)
    return result


def best_key(state,kind):
    keys=[key for key,m in state['models'].items() if m['kind']==kind and state['weights'][key]>0]
    return max(keys,key=lambda k:(state['weights'][k],len(state['models'][k]['columns'])))


def stage(ctx,baseline,name,candidates):
    baseline_scores=ctx.scores(baseline)
    rows=[]
    for c in candidates:
        scores=ctx.scores(c)
        rows.append(dict(experiment=c['version'],fold1_auc=scores[0],fold2_auc=scores[1],
                         baseline_fold1_auc=baseline_scores[0],baseline_fold2_auc=baseline_scores[1],
                         improvement=float(np.mean(scores)-np.mean(baseline_scores))))
        pd.DataFrame(rows).to_csv(OUT/f'{name}_screening.csv',index=False)
        print(name+' 两折对照：'+json.dumps(rows[-1]),flush=True)
    i=int(np.argmax([r['improvement'] for r in rows]))
    best=rows[i]
    both=best['fold1_auc']>baseline_scores[0] and best['fold2_auc']>baseline_scores[1]
    report=dict(screening=rows,selected=best['experiment'],screening_improvement=best['improvement'],stage_promoted=False,
                baseline_version=baseline['version'])
    if best['improvement']>.0001 or (best['improvement']>0 and both):
        retained,full=ctx.complete(candidates[i],baseline,name)
        report.update(cv=full['cv'],fresh_split=full['fresh_split'],stage_promoted=full['promoted'])
    else:
        retained=baseline
        print(name+' 未通过两折筛选，保留基准',flush=True)
    save_json(OUT/f'{name}_stage_report.json',report)
    save_json(OUT/f'after_{name}.json',retained)
    return retained


def finalize(ctx,state):
    reference=read_json('v16_candidate_config.json')
    values,fold_ids,oof=[],np.zeros(len(ctx.y),dtype=int),np.full(len(ctx.y),np.nan)
    for f,(_,b) in enumerate(ctx.folds,1):
        pred,old=ctx.blend(state,f'fold_{f}'),ctx.blend(reference,f'fold_{f}')
        oof[b],fold_ids[b]=pred,f
        values.append(dict(fold=f,auc=float(roc_auc_score(ctx.y.iloc[b],pred)),baseline_auc=float(roc_auc_score(ctx.y.iloc[b],old))))
    assert np.isfinite(oof).all() and ((oof>=0)&(oof<=1)).all()
    cv=dict(folds=values,mean_auc=float(np.mean([r['auc'] for r in values])),oof_auc=float(roc_auc_score(ctx.y,oof)),
            mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in values])))
    _,b=ctx.fresh
    fresh=dict(seed=2027,selected_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,'seed2027'))),
               baseline_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(reference,'seed2027'))))
    selected=state['version']
    state.update(version='v17_local_candidate',selected_stage_version=selected,cv=cv,fresh_split=fresh,
                 source_report='outputs/v17_search/report.json')
    save_json('v17_candidate_config.json',state)
    names=['cat_peer','cat_bins','xgb_bins','peer_time','lightgbm_refine']
    reports={name:read_json(f'outputs/v17_search/{name}_stage_report.json') for name in names}
    save_json(OUT/'report.json',dict(cv=cv,fresh_split=fresh,stages=reports,weights=state['weights'],
                                   promoted=cv['mean_improvement']>0 and fresh['selected_auc']>fresh['baseline_auc']))
    pd.DataFrame(dict(client_id=ctx.index,target=ctx.y.to_numpy(),fold=fold_ids,prediction=oof)).to_csv(OUT/'selected_oof.csv',index=False)
    for row in read_json('online_results.json'):
        assert hashlib.sha256((BASE/row['file']).read_bytes()).hexdigest()==row['sha256']
    labels=dict(cat_peer='CatBoost关联特征',cat_bins='CatBoost数值分割',xgb_bins='XGBoost数值分割',
                peer_time='关联账单时间范围',lightgbm_refine='新版LightGBM参数')
    lines=['# 第十七轮验证记录','','第16版为本轮基准。相同客户划分下先两折筛选，再核对五折和另一历史划分。','',
           '| 方向 | 两折最佳平均变化 | 五折平均 AUC | 是否纳入 |','|---|---:|---:|---|']
    for name,r in reports.items():
        score=f'{r["cv"]["mean_auc"]:.9f}' if 'cv' in r else '未扩大训练'
        lines.append(f'| {labels[name]} | {r["screening_improvement"]:+.9f} | {score} | {"是" if r["stage_promoted"] else "否"} |')
    lines+=['',f'最终候选五折平均 AUC：{cv["mean_auc"]:.9f}；另一历史划分：{fresh["selected_auc"]:.9f}。','',
            'CV和另一划分均参与选择，不是独立新测试或线上成绩。第七版、第16版文件保持原样；没有自动提交。','']
    (BASE/'第十七轮验证说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print('本轮验证完成：'+json.dumps(dict(cv=cv,fresh_split=fresh),ensure_ascii=False),flush=True)
