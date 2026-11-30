"""Bounded customer-disjoint searches using the frozen customer-bag trainer."""
from pathlib import Path
import sys
import time
import hashlib
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import roc_auc_score
import probe_multiple_instance_v90 as native
from refine_v22_weights import Experiment
from v18_support import BASE,clone,digest,read_json,save_json
from blend_methods_v12 import combine

GRIDS={'add':[.025,.05,.1,.2],'replace':[.25,.5,1.]}


def mixture(ctx,state,tag,prediction,fraction,strategy,parent):
    assert strategy in GRIDS and 0<=fraction<=1
    values,weights,seen=[],[],{}
    def add(p,w):
        if w<=0:
            return
        p=np.asarray(p,dtype='float64')
        sha=hashlib.sha256(p.tobytes()).hexdigest()
        if sha in seen:
            i=seen[sha]
            assert np.array_equal(values[i],p)
            weights[i]+=w
        else:
            seen[sha]=len(values)
            values.append(p)
            weights.append(w)
    for key,model in state['models'].items():
        w=state['weights'][key]
        w=w*(1-fraction) if strategy=='add' else w*(1-fraction) if key==parent else w
        if w>0:
            add(ctx.prediction(model,tag),w)
    add(prediction,fraction if strategy=='add' else state['weights'][parent]*fraction)
    assert abs(sum(weights)-1)<1e-12
    return combine(np.column_stack(values),weights,state['blend_method'])


def run(number,input_module,preflight_path,runner):
    mixing=read_json('outputs/continuous_search/bill_variant_mixture_preflight.json')
    assert mixing['passed'] and mixing['search_code_sha256']==digest(Path(__file__))
    preflight=read_json(preflight_path)
    assert preflight['passed'] and preflight['feature_code_sha256']==digest(Path(input_module.__file__))
    original=read_json('outputs/v90_bag_probe/runner_manifest.json')
    assert digest(BASE/'probe_multiple_instance_v90.py')==original['code']['probe_multiple_instance_v90.py']
    assert digest(BASE/'multiple_instance_objective_v90.py')==original['code']['multiple_instance_objective_v90.py']
    inputs=input_module.load('train')
    out=BASE/f'outputs/v{number}_bill_variant'
    out.mkdir(parents=True,exist_ok=True)
    recorded=read_json(out/'runner_manifest.json') if (out/'runner_manifest.json').exists() else None
    source=recorded['baseline_source'] if recorded else read_json('best_cv_config.json')['source_candidate']
    state=read_json(source)
    ctx=Experiment()
    assert inputs['client_index'].equals(ctx.index) and ctx.X is None
    parents=[k for k,m in state['models'].items() if state['weights'][k]>0
             and (m.get('bag_level_signature') or m.get('bag_variant_signature'))]
    parent=max(parents,key=lambda k:state['weights'][k])
    kept=list(recorded['preserved_files']) if recorded else [p.relative_to(BASE).as_posix()
        for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))]
    files=[runner.relative_to(BASE).as_posix(),'bill_variant_search.py',Path(input_module.__file__).name,
           'probe_multiple_instance_v90.py','multiple_instance_objective_v90.py','bill_level_features_v89.py',
           'refine_v22_weights.py','v19_search.py','v18_support.py','blend_methods_v12.py']
    versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                  sklearn=sklearn.__version__,lightgbm=native.shared_data.v2.lgb.__version__)
    assert versions==original['versions']
    frozen=dict(baseline_source=source,baseline_sha256=digest(BASE/source),parent_branch=parent,
        input_module=input_module.__name__,input_manifest=read_json(input_module.OUT/'train_manifest.json'),
        code={p:digest(BASE/p) for p in files},versions=versions,parameters=clone(native.PARAMS),
        maximum_iterations=900,early_stopping_rounds=120,strategies=GRIDS,
        screening_minimum_mean_gain=1e-5,full_minimum_mean_gain=1e-5,
        full_minimum_alternative_gain=1e-5,minimum_full_fold_wins=4,
        preserved_files={p:digest(BASE/p) for p in kept},full_inference_integration_required_if_promoted=True)
    if recorded:
        assert recorded==frozen,'Changed code or inputs require a new experiment'
    else:
        save_json(out/'runner_manifest.json',frozen)
    old=ctx.scores(state,folds=(1,2,3,4,5))
    _,b=ctx.fresh
    fresh_old=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,'seed2027')))
    assert abs(np.mean(old)-state['cv']['mean_auc'])<1e-12
    assert abs(fresh_old-state['fresh_split']['selected_auc'])<1e-12
    prior_out=native.OUT
    native.OUT=out
    try:
        pred={tag:native.fit(ctx,inputs,tag,frozen)['bag'] for tag in ['fold_1','fold_2']}
        rows=[]
        for strategy,grid in GRIDS.items():
            for fraction in grid:
                scores=[]
                for f in [1,2]:
                    _,b=ctx.folds[f-1]
                    p=mixture(ctx,state,f'fold_{f}',pred[f'fold_{f}'],fraction,strategy,parent)
                    scores.append(float(roc_auc_score(ctx.y.iloc[b],p)))
                row=dict(strategy=strategy,fraction=fraction,screening_scores=scores,
                         screening_gain=float(np.mean(scores)-np.mean(old[:2])))
                rows.append(row)
                print(row,flush=True)
        save_json(out/'screening.json',rows)
        full,chosen=[],None
        if max(r['screening_gain'] for r in rows)>1e-5:
            for tag in ['fold_3','fold_4','fold_5','seed2027']:
                pred[tag]=native.fit(ctx,inputs,tag,frozen)['bag']
            for row in rows:
                scores=[]
                for f in range(1,6):
                    _,b=ctx.folds[f-1]
                    p=mixture(ctx,state,f'fold_{f}',pred[f'fold_{f}'],row['fraction'],row['strategy'],parent)
                    scores.append(float(roc_auc_score(ctx.y.iloc[b],p)))
                _,b=ctx.fresh
                p=mixture(ctx,state,'seed2027',pred['seed2027'],row['fraction'],row['strategy'],parent)
                fresh=float(roc_auc_score(ctx.y.iloc[b],p))
                full.append(dict(**row,fold_aucs=scores,mean_auc=float(np.mean(scores)),alternative_auc=fresh,
                    mean_gain=float(np.mean(scores)-np.mean(old)),alternative_gain=fresh-fresh_old,
                    fold_wins=sum(a>z for a,z in zip(scores,old))))
            passing=[r for r in full if r['mean_gain']>1e-5 and r['alternative_gain']>1e-5 and r['fold_wins']>=4]
            if passing:
                chosen=max(passing,key=lambda r:r['mean_auc'])
        assert ctx.X is None
        assert all(digest(BASE/p)==sha for p,sha in frozen['code'].items())
        assert all(digest(BASE/p)==sha for p,sha in frozen['preserved_files'].items())
        result=dict(baseline_source=source,parent_branch=parent,input_module=input_module.__name__,screening=rows,
            full_confirmations=full,promotion_ready=chosen,promoted=False,best_pointer_changed=False,
            full_inference_integration_required=chosen is not None,uploaded_by_agent=False,
            completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
        save_json(out/'report.json',result)
        save_json(out/'progress.json',dict(status='completed',promotion_ready=chosen is not None))
        print({k:v for k,v in result.items() if k not in ['screening','full_confirmations']},flush=True)
    finally:
        native.OUT=prior_out
