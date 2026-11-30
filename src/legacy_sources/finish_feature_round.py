# -*- coding: utf-8 -*-
"""为新的特征实验保存客户折外预测、对照分数和完整来源，不修改旧版。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import BASE,clone,digest,read_json,save_json


def finish(ctx,retained,reference,number,out,names,baseline_source,title,description,document_name=None):
    state=clone(retained)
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
    state.update(version=f'v{number}_local_candidate',selected_stage_version=state['version'],cv=cv,fresh_split=fresh,
                 source_report=out.relative_to(BASE).as_posix()+'/report.json')
    save_json(f'v{number}_candidate_config.json',state)
    stages={name:read_json(out/f'{name}_stage_report.json') for name in names}
    promoted=cv['mean_improvement']>1e-6 and fresh['selected_auc']-fresh['baseline_auc']>1e-6
    save_json(out/'report.json',dict(cv=cv,fresh_split=fresh,stages=stages,weights=state['weights'],
                                   promoted=promoted,baseline_candidate=baseline_source))
    pd.DataFrame(dict(client_id=ctx.index,target=ctx.y.to_numpy(),fold=fold_ids,prediction=oof)).to_csv(out/'selected_oof.csv',index=False)
    for path,sha in read_json(out/'runner_manifest.json')['preserved_files'].items():
        assert digest(BASE/path)==sha
    lines=[f'# {title}','',f'本轮基准：`{baseline_source}`。','']+description+['',
           '| 阶段 | 初筛平均变化 | 五折平均AUC | 是否纳入 |','|---|---:|---:|---|']
    for name,r in stages.items():
        score=f'{r["cv"]["mean_auc"]:.9f}' if 'cv' in r else '未扩大训练'
        lines.append(f'| {name} | {r["screening_improvement"]:+.9f} | {score} | {"是" if r["stage_promoted"] else "否"} |')
    lines+=['',f'最终五折平均 {cv["mean_auc"]:.9f}；另一历史划分 {fresh["selected_auc"]:.9f}。','',
            '验证参与选择，来自同批历史客户，不是独立新测试或线上得分。旧版配置和CSV保留，未自动上传。','']
    (BASE/(document_name or f'第{number}轮验证说明.md')).write_text('\n'.join(lines),encoding='utf-8')
    print(f'第{number}轮完成：'+str(dict(cv=cv,fresh_split=fresh,promoted=promoted)),flush=True)
    return state
