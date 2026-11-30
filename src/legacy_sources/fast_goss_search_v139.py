"""Bounded client-level GOSS search with prospective two-fold selection."""
from pathlib import Path
import sys,time,json,hashlib,gc
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from new_rounds_v46_support import load_pool
from window_client_features_v102 import additions
from v18_support import clone
from bill_variant_search import mixture

OUT=BASE/'outputs/v139_goss_probe';SOURCE='v122_candidate_config.json'
PARENT='v102_lgb_customer_windows';WEIGHTS=[.025,.05,.1,.2]


def read(p):return json.loads((BASE/p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256((BASE/p).read_bytes()).hexdigest()
def hash_array(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def hash_ids(ids):return hashlib.sha256('\n'.join(map(str,ids)).encode()).hexdigest()
def save(p,value):
    p=BASE/p;p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(p)
def guard(p,value):
    if (BASE/p).exists():assert read(p)==value,'Changed experiment; use a new directory'
    else:save(p,value)


def make_specs(state):
    result=[]
    for leaves,minimum,reg in [(63,150,10.),(31,300,20.)]:
        spec=clone(state['models'][PARENT]);name=f'v139_goss_leaves{leaves}'
        spec.update(folder=f'outputs/v139_goss_probe/{name}',fresh_folder=f'outputs/v139_goss_probe/{name}',existing_only=False,
            round_runner_sha256=sha(__file__),fit_options=dict(early_stopping_rounds=100))
        spec['parameters'].update(data_sample_strategy='goss',top_rate=.2,other_rate=.1,
            subsample=1.,subsample_freq=0,learning_rate=.035,num_leaves=leaves,min_child_samples=minimum,
            colsample_bytree=.75,reg_lambda=reg,reg_alpha=.5,cat_smooth=10.,cat_l2=10.,
            max_bin=127,n_jobs=4,n_estimators=1400,deterministic=True,force_col_wise=True)
        result.append((name,spec))
    return result


def fit(ctx,X,name,spec,tag,manifest):
    folder=BASE/spec['folder'];folder.mkdir(parents=True,exist_ok=True)
    a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
    sig=dict(model=spec,split_seed=2027 if tag=='seed2027' else 42,
        train_ids_sha256=hash_ids(ctx.index[a]),valid_ids_sha256=hash_ids(ctx.index[b]),
        matrix_sha256=manifest['matrix_sha256'],training_target_sha256=hash_array(ctx.y.iloc[a].to_numpy()))
    guard(folder/f'{tag}_configuration.json',sig)
    path=folder/f'{tag}.csv';model=folder/f'{tag}.txt';mp=folder/f'{tag}_metrics.json'
    if not path.exists():
        start=time.time();xa=X.iloc[a].copy();xb=X.iloc[b].copy()
        for c in spec['categorical']:
            levels=sorted(xa[c].dropna().unique());xa[c]=pd.Categorical(xa[c],categories=levels);xb[c]=pd.Categorical(xb[c],categories=levels)
        save(OUT/'progress.json',dict(status='training',model=name,tag=tag,started_at=time.strftime('%Y-%m-%d %H:%M:%S')))
        print(f'{name} {tag}: {len(a)} clients; {len(X.columns)} fields.',flush=True)
        fitted=lgb.LGBMClassifier(**spec['parameters'])
        fitted.fit(xa,ctx.y.iloc[a],eval_set=[(xb,ctx.y.iloc[b])],eval_metric='auc',
            callbacks=[lgb.early_stopping(100,first_metric_only=True,verbose=False),lgb.log_evaluation(150)])
        pred=fitted.predict_proba(xb)[:,1].astype('float64')
        fitted.booster_.save_model(str(model),num_iteration=fitted.best_iteration_)
        replay=lgb.Booster(model_file=str(model)).predict(xb,num_threads=4)
        assert np.allclose(pred,replay,rtol=0,atol=1e-12)
        assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
        pd.DataFrame(dict(client_id=ctx.index[b],target=ctx.y.iloc[b].to_numpy(),prediction=pred)).to_csv(path,index=False)
        metrics=dict(auc=float(roc_auc_score(ctx.y.iloc[b],pred)),best_iteration=int(fitted.best_iteration_),
            elapsed_seconds=round(time.time()-start,2),model_sha256=sha(model),prediction_sha256=sha(path),saved_model_replay_passed=True)
        save(mp,metrics);print(json.dumps(metrics),flush=True)
        del xa,xb,fitted;gc.collect()
    metrics=read(mp);assert sha(model)==metrics['model_sha256'] and sha(path)==metrics['prediction_sha256']
    frame=pd.read_csv(path).set_index('client_id');assert frame.index.is_unique and len(frame)==len(b)
    frame=frame.loc[ctx.index[b]];assert np.array_equal(frame.target.to_numpy(),ctx.y.iloc[b].to_numpy())
    return frame.prediction.to_numpy()


def main():
    OUT.mkdir(parents=True,exist_ok=True);state=read(SOURCE);ctx=Experiment();specs=make_specs(state)
    plan=dict(baseline=SOURCE,baseline_sha256=sha(SOURCE),specs=dict(specs),weights=WEIGHTS,
        screen_tags=['fold_1','fold_2'],clear_first_fold_loss=-.0002,screen_minimum_mean_gain=.00001,
        full_minimum_mean_gain=.00002,full_minimum_alternative_gain=.00002,minimum_positive_folds=3,
        selection='At most one model/weight frozen by two-fold mean before remaining folds; no confirmation reselection.',
        official_parameter_reference='https://lightgbm.readthedocs.io/en/v4.6.0/Parameters.html#data_sample_strategy',
        uploaded_by_agent=False)
    guard(OUT/'predeclared_plan.json',plan)
    save(OUT/'progress.json',dict(status='loading_cached_features',started_at=time.strftime('%Y-%m-%d %H:%M:%S')))
    load_pool(ctx);ctx.X=ctx.X.join(additions(),validate='one_to_one');X=ctx.X.loc[ctx.index,state['models'][PARENT]['columns']].copy()
    assert X.columns.is_unique and 'target' not in X
    codes=['fast_goss_search_v139.py','new_rounds_v46_support.py','window_client_features_v102.py','refine_v22_weights.py','v19_search.py','v18_support.py','v10_search_common.py','bill_variant_search.py','blend_methods_v12.py']
    codes+=list(state['models'][PARENT]['corrected_date_feature_signature']['specification']['feature_code'])
    manifest=dict(plan=plan,code={p:sha(p) for p in dict.fromkeys(codes)},matrix_sha256=hash_array(X.to_numpy()),
        client_ids_sha256=hash_ids(ctx.index),columns=list(X),versions=dict(lightgbm=lgb.__version__,numpy=np.__version__,pandas=pd.__version__),
        preserved_files={p.relative_to(BASE).as_posix():sha(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))})
    if (OUT/'runner_manifest.json').exists():manifest['preserved_files']=read(OUT/'runner_manifest.json')['preserved_files']
    guard(OUT/'runner_manifest.json',manifest)
    old=ctx.scores(state,folds=(1,2,3,4,5));assert abs(np.mean(old)-state['cv']['mean_auc'])<1e-12
    screen=[]
    for name,spec in specs:
        rows=[dict(model=name,weight=w,fold_aucs=[],fold_gains=[]) for w in WEIGHTS]
        for f in [1,2]:
            tag=f'fold_{f}';_,b=ctx.folds[f-1];p=fit(ctx,X,name,spec,tag,manifest)
            for r in rows:
                prediction=mixture(ctx,state,tag,p,r['weight'],'add',PARENT)
                auc=float(roc_auc_score(ctx.y.iloc[b],prediction));r['fold_aucs'].append(auc);r['fold_gains'].append(auc-old[f-1]);r['mean_gain']=float(np.mean(r['fold_gains']))
            save(OUT/'screening_progress.json',screen+rows)
            if f==1 and max(r['mean_gain'] for r in rows)<plan['clear_first_fold_loss']:
                for r in rows:r['pruned']='All weights clearly negative on first fold'
                break
        screen+=rows;save(OUT/'screening.json',screen);print('GOSS screen:',json.dumps(rows),flush=True)
    eligible=[r for r in screen if len(r['fold_aucs'])==2 and r['mean_gain']>plan['screen_minimum_mean_gain']]
    chosen=max(eligible,key=lambda r:r['mean_gain']) if eligible else None
    guard(OUT/'selected_recipe.json',dict(selected=chosen,frozen_before_confirmation=True))
    results=[]
    if chosen:
        spec=dict(specs)[chosen['model']]
        for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
            _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
            p=fit(ctx,X,chosen['model'],spec,tag,manifest)
            prediction=mixture(ctx,state,tag,p,chosen['weight'],'add',PARENT)
            auc=float(roc_auc_score(ctx.y.iloc[b],prediction));baseline=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,tag)))
            results.append(dict(tag=tag,auc=auc,baseline_auc=baseline,gain=auc-baseline));save(OUT/'confirmation_progress.json',results)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>plan['full_minimum_mean_gain'] and results[-1]['gain']>plan['full_minimum_alternative_gain'] and sum(r['gain']>0 for r in results[:5])>=3)
    assert all(sha(p)==h for p,h in manifest['code'].items()) and all(sha(p)==h for p,h in manifest['preserved_files'].items())
    candidate=None
    if passed:
        candidate=clone(state);w=chosen['weight'];candidate['models'][chosen['model']]=dict(specs)[chosen['model']]
        for k in state['weights']:candidate['weights'][k]*=1-w
        candidate['weights'][chosen['model']]=w;candidate['version']=chosen['model']+f'_add{w}'
        save(OUT/'candidate_for_integration.json',candidate)
    report=dict(completed=True,screening=screen,selected_recipe=chosen,confirmation=results,passed_local_gate=passed,
        formal_promotion=False,inference_integration_required=passed,candidate_saved=candidate is not None,baseline_preserved=True,uploaded_by_agent=False)
    save(OUT/'report.json',report);save(OUT/'progress.json',dict(status='completed',passed_local_gate=passed));print('GOSS done:',json.dumps(report),flush=True)


if __name__=='__main__':main()
