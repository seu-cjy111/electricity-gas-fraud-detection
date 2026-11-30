# -*- coding: utf-8 -*-
"""首轮补齐模型后，复算同批候选中已有完整预测的配比，不触发新训练。"""
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import BASE,clone,digest,fingerprint,read_json,save_json

TAGS=[f'fold_{f}' for f in range(1,6)]+['seed2027']


def fully_cached(candidate):
    for key,model in candidate['models'].items():
        if candidate['weights'][key]<=0:
            continue
        for tag in TAGS:
            folder=BASE/model['fresh_folder' if tag=='seed2027' else 'folder']
            if not all((folder/f'{tag}{suffix}').exists() for suffix in ['.csv','_metrics.json']):
                return False
    return True


def evaluate(ctx,baseline,candidates,min_gain=1e-6):
    old=ctx.scores(baseline,folds=(1,2,3,4,5))
    _,b=ctx.fresh
    old_fresh=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(baseline,'seed2027')))
    rows,passing=[],[]
    for index,c in enumerate(candidates):
        if not fully_cached(c):
            continue
        values=ctx.scores(c,folds=(1,2,3,4,5))
        fresh=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(c,'seed2027')))
        row=dict(candidate_index=index,experiment=c['version'],mean_auc=float(np.mean(values)),fresh_auc=fresh,
                 improvement=float(np.mean(values)-np.mean(old)),fresh_gain=fresh-old_fresh,
                 fold_wins=sum(a>b for a,b in zip(values,old)))
        rows.append(row)
        if row['improvement']>min_gain and row['fresh_gain']>min_gain:
            passing.append(row)
    selected=max(passing,key=lambda r:r['mean_auc'])['candidate_index'] if passing else None
    return rows,selected


def confirm(ctx,baseline,native_retained,name,candidates,out):
    out.mkdir(parents=True,exist_ok=True)
    after=out/f'after_{name}_weights.json'
    report_path=out/f'{name}_weights_stage_report.json'
    signature=fingerprint(candidates)
    if after.exists() and report_path.exists():
        report=read_json(report_path)
        assert report['baseline_sha256']==fingerprint(baseline)
        assert report['candidate_sha256']==signature and report['retained_sha256']==digest(after)
        return read_json(after)
    rows,selected=evaluate(ctx,baseline,candidates)
    pd.DataFrame(rows).to_csv(out/f'{name}_complete_weight_scores.csv',index=False)
    retained=clone(baseline)
    if selected is not None:
        # evaluate只允许已有全部预测的候选进入，因此此复核不会补训模型。
        assert fully_cached(candidates[selected])
        retained,full=ctx.complete(candidates[selected],baseline,name+'_weight_confirmation')
        assert full['promoted']
    else:
        full=None
        assert abs(native_retained['cv']['mean_auc']-baseline['cv']['mean_auc'])<1e-12, '遗漏了已通过的原候选'
    native=read_json(out/f'{name}_stage_report.json')
    report=dict(baseline_sha256=fingerprint(baseline),candidate_sha256=signature,
                native_selected=native['selected'],screening_improvement=native['screening_improvement'],
                full_prediction_weight_scores=rows,selection_uses_all_five_folds_and_alternative=True,
                stage_promoted=bool(full is not None),selected=retained['version'])
    if full is not None:
        report.update(cv=full['cv'],fresh_split=full['fresh_split'])
    save_json(after,retained)
    report['retained_sha256']=digest(after)
    save_json(report_path,report)
    print(name+' 完整预测配比复核：'+str(dict(cached_variants=len(rows),promoted=report['stage_promoted'])),flush=True)
    return retained
