"""Fast two-stage customer-bag probes from verified, identical-fold prefixes."""
from pathlib import Path
import sys,time,json,hashlib,gc,argparse
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from v18_support import clone,digest,read_json,save_json
from bill_variant_search import mixture
from refined_bag_objective_v129 import risk
from weighted_customer_objective_v144 import WeightedCustomerObjective

OUT=BASE/'outputs/v144_warm_probe';PREFIX=BASE/'outputs/v122_advanced_probe'
WEIGHTS=[.025,.05,.1,.2]


def guard(p,value):
    if p.exists():assert read_json(p)==value,'Changed experiment requires a new directory'
    else:save_json(p,value)


def progress(**kw):save_json(OUT/'progress.json',dict(**kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S')))


def fit(ctx,inputs,branch,tag,frozen):
    folder=OUT/branch['name'];folder.mkdir(exist_ok=True)
    a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
    old=read_json(PREFIX/f'{tag}_configuration.json');metrics=read_json(PREFIX/f'{tag}_metrics.json')
    parent_model=PREFIX/f'{tag}_model.txt'
    assert old['train_client_indices_sha256']==hashlib.sha256(a.tobytes()).hexdigest()
    assert old['valid_client_indices_sha256']==hashlib.sha256(b.tobytes()).hexdigest()
    assert old['frozen']['input_manifest']==frozen['input_manifest']
    assert old['frozen']['temperature']==.5 and old['frozen']['parameters']==frozen['prefix_parameters']
    assert digest(parent_model)==metrics['model_sha256'] and digest(PREFIX/f'{tag}.csv')==metrics['prediction_sha256']
    declaration=dict(frozen=frozen,branch=branch,tag=tag,train_indices_sha256=old['train_client_indices_sha256'],valid_indices_sha256=old['valid_client_indices_sha256'],
        prefix_model_sha256=metrics['model_sha256'],prefix_configuration_sha256=digest(PREFIX/f'{tag}_configuration.json'),prefix_metrics_sha256=digest(PREFIX/f'{tag}_metrics.json'))
    guard(folder/f'{tag}_configuration.json',declaration)
    path=folder/f'{tag}.csv';mp=folder/f'{tag}_metrics.json';model_path=folder/f'{tag}_model.txt'
    if not(path.exists() and mp.exists()):
        start=time.time();n=len(ctx.index)
        tr=np.full(n,-1,dtype='int32');va=np.full(n,-1,dtype='int32');tr[a]=np.arange(len(a));va[b]=np.arange(len(b))
        cid=inputs['cid'];ri=np.flatnonzero(tr[cid]>=0);vi=np.flatnonzero(va[cid]>=0)
        local_train=tr[cid[ri]];local_valid=va[cid[vi]]
        assert not np.intersect1d(cid[ri],cid[vi]).size
        xa=inputs['features'].iloc[ri].copy();xb=inputs['features'].iloc[vi].copy()
        ya=ctx.y.iloc[a].to_numpy();yb=ctx.y.iloc[b].to_numpy();base=float(np.log(ya.mean()/(1-ya.mean())))
        assert abs(base-metrics['base_margin'])<1e-14
        prefix=lgb.Booster(model_file=str(parent_model));assert prefix.current_iteration()==metrics['best_iteration']
        assert prefix.feature_name()==xa.columns.tolist()
        parent_raw=prefix.predict(xb,raw_score=True,num_threads=6)
        check=risk(parent_raw,local_valid,len(b),base,.5,'coverage')
        saved=pd.read_csv(PREFIX/f'{tag}.csv').set_index('client_id').loc[ctx.index[b]]
        assert np.array_equal(saved.target,yb) and np.allclose(check,saved.bag,rtol=0,atol=1e-12)
        params=clone(branch['parameters'])
        params['objective']=WeightedCustomerObjective(local_train,ya,base,branch['temperature'],branch['positive_weight'])
        da=lgb.Dataset(xa,label=ya[local_train],categorical_feature=inputs['categorical'])
        db=lgb.Dataset(xb,label=yb[local_valid],reference=da,categorical_feature=inputs['categorical'])
        def metric(raw,data):
            assert np.array_equal(data.get_label(),yb[local_valid])
            p=risk(raw,local_valid,len(b),base,branch['temperature'],'coverage')
            return 'customer_auc',float(roc_auc_score(yb,p)),True
        progress(status='training',branch=branch['name'],tag=tag,prefix_rounds=prefix.current_iteration(),new_round_cap=240)
        print(f'Warm tail {branch["name"]} {tag}: verified {prefix.current_iteration()}-tree prefix; at most 240 new trees.',flush=True)
        history={}
        fitted=lgb.train(params,da,num_boost_round=240,valid_sets=[db],feval=metric,init_model=prefix,
            callbacks=[lgb.early_stopping(60,first_metric_only=True),lgb.log_evaluation(50),lgb.record_evaluation(history)])
        raw=fitted.predict(xb,num_iteration=fitted.best_iteration,raw_score=True,num_threads=6)
        prediction=risk(raw,local_valid,len(b),base,branch['temperature'],'coverage')
        fitted.save_model(str(model_path),num_iteration=fitted.best_iteration)
        reload=lgb.Booster(model_file=str(model_path));replayed=reload.predict(xb,raw_score=True,num_threads=6)
        assert np.allclose(raw,replayed,rtol=0,atol=1e-12)
        pd.DataFrame(dict(client_id=ctx.index[b],target=yb,prediction=prediction)).to_csv(path,index=False)
        m=dict(best_iteration=int(fitted.best_iteration),new_best_iterations=int(fitted.best_iteration-prefix.current_iteration()),
            new_evaluated_iterations=len(history['valid_0']['customer_auc']),prefix_iterations=prefix.current_iteration(),
            auc=float(roc_auc_score(yb,prediction)),elapsed_seconds=round(time.time()-start,2),base_margin=base,
            model_sha256=digest(model_path),prediction_sha256=digest(path),saved_model_replay_passed=True,
            prefix_replay_passed=True,disjoint_customers=True)
        save_json(mp,m);print('Warm result:',json.dumps(m),flush=True)
        del xa,xb,da,db,prefix,fitted,reload;gc.collect()
    m=read_json(mp);assert digest(path)==m['prediction_sha256'] and digest(model_path)==m['model_sha256']
    frame=pd.read_csv(path).set_index('client_id');assert frame.index.is_unique and len(frame)==len(b)
    frame=frame.loc[ctx.index[b]];assert np.array_equal(frame.target,ctx.y.iloc[b])
    return frame.prediction.to_numpy()


def main(wait143):
    OUT.mkdir(parents=True,exist_ok=True)
    if wait143:
        progress(status='waiting_for_143_completion');start=time.time()
        while True:
            p=BASE/'outputs/continuous_search/complementary143_state.json'
            if p.exists():
                stage=read_json(p)
                if stage['phase']=='completed':break
                if stage['phase']=='failed':raise RuntimeError(stage)
            if time.time()-start>7200:raise RuntimeError('Previous stage did not close; inspect before duplicating it.')
            time.sleep(2)
    source=read_json(OUT/'runner_manifest.json')['source'] if (OUT/'runner_manifest.json').exists() else read_json('best_cv_config.json')['source_candidate']
    state=read_json(source);ctx=Experiment()
    import bill_window_inputs_v122 as module
    original=read_json(PREFIX/'runner_manifest.json');params=clone(original['parameters'])
    params.update(objective='weighted_customer_bag_v144',num_leaves=31,lambda_l2=20.,learning_rate=.02,num_threads=6)
    branches=[dict(name='v144_weight2_tau05',parameters=params,temperature=.5,positive_weight=2.),
              dict(name='v144_weight2_tau035',parameters=params,temperature=.35,positive_weight=2.)]
    codes=['warm_tail_search_v144.py','weighted_customer_objective_v144.py','refined_bag_objective_v129.py','multiple_instance_objective_v90.py',
           'bill_window_inputs_v122.py','bill_window_records_v122.py','bill_coverage_selection_v121.py','bill_variant_search.py','refine_v22_weights.py','blend_methods_v12.py']
    plan=dict(source=source,source_sha256=digest(BASE/source),branches=branches,weights=WEIGHTS,
        stage_rounds=240,early_stopping_rounds=60,screen_folds=[1,2],first_fold_clear_loss=-.0002,
        minimum_screen_gain=.00001,minimum_mean_gain=.00002,minimum_alternative_gain=.00002,minimum_positive_folds=3,
        prefix='v122 exact same-fold saved best model; new training stage has independently reset sampling state.',
        no_claim_of_equivalence_to_uninterrupted_training=True,full_runtime_integration_required_if_passing=True,uploaded_by_agent=False)
    guard(OUT/'predeclared_plan.json',plan)
    frozen=dict(source=source,plan=plan,input_manifest=read_json(module.OUT/'train_manifest.json'),prefix_parameters=original['parameters'],
        code={p:digest(BASE/p) for p in codes},prefix_source_manifest_sha256=digest(PREFIX/'runner_manifest.json'),
        versions=dict(lightgbm=lgb.__version__,numpy=np.__version__,pandas=pd.__version__),
        preserved_files={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))})
    if (OUT/'runner_manifest.json').exists():frozen['preserved_files']=read_json(OUT/'runner_manifest.json')['preserved_files']
    guard(OUT/'runner_manifest.json',frozen)
    qa=read_json(BASE/'outputs/continuous_search/weighted144_preflight.json');assert qa['passed'] and qa['objective_sha256']==digest(BASE/'weighted_customer_objective_v144.py')
    inputs=module.load('train');assert inputs['client_index'].equals(ctx.index)
    inputs['categorical']=module.CATEGORICAL
    old=ctx.scores(state,folds=(1,2,3,4,5));screen=[]
    for branch in branches:
        rows=[dict(branch=branch['name'],weight=w,scores=[],gains=[]) for w in WEIGHTS]
        for f in [1,2]:
            tag=f'fold_{f}';_,b=ctx.folds[f-1];p=fit(ctx,inputs,branch,tag,frozen)
            for r in rows:
                auc=float(roc_auc_score(ctx.y.iloc[b],mixture(ctx,state,tag,p,r['weight'],'add','v122_extension_bag')))
                r['scores'].append(auc);r['gains'].append(auc-old[f-1]);r['mean_gain']=float(np.mean(r['gains']))
            save_json(OUT/'screening_progress.json',screen+rows)
            if f==1 and max(r['mean_gain'] for r in rows)<plan['first_fold_clear_loss']:
                for r in rows:r['pruned']='All weights clearly declined on first fold'
                break
        screen+=rows;save_json(OUT/'screening.json',screen);print('Warm screen:',json.dumps(rows),flush=True)
    eligible=[r for r in screen if len(r['scores'])==2 and r['mean_gain']>plan['minimum_screen_gain']]
    chosen=max(eligible,key=lambda r:r['mean_gain']) if eligible else None
    guard(OUT/'selected_recipe.json',dict(selected=chosen,frozen_before_confirmation=True));results=[]
    if chosen:
        branch=next(b for b in branches if b['name']==chosen['branch'])
        for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
            _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
            p=fit(ctx,inputs,branch,tag,frozen)
            auc=float(roc_auc_score(ctx.y.iloc[b],mixture(ctx,state,tag,p,chosen['weight'],'add','v122_extension_bag')))
            baseline=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,tag)))
            results.append(dict(tag=tag,auc=auc,baseline_auc=baseline,gain=auc-baseline));save_json(OUT/'confirmation_progress.json',results)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>plan['minimum_mean_gain'] and results[-1]['gain']>plan['minimum_alternative_gain'] and sum(r['gain']>0 for r in results[:5])>=3)
    assert all(digest(BASE/p)==h for p,h in frozen['code'].items()) and all(digest(BASE/p)==h for p,h in frozen['preserved_files'].items())
    save_json(OUT/'report.json',dict(completed=True,source=source,selected=chosen,confirmation=results,passed_local_gate=passed,inference_integration_required=passed,formal_promotion=False,uploaded_by_agent=False))
    progress(status='completed_probe',passed_local_gate=passed,inference_integration_required=passed)
    print('Warm search closed:',json.dumps(read_json(OUT/'report.json')),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--wait143',action='store_true')
    try:main(parser.parse_args().wait143)
    except Exception as error:progress(status='failed',error=repr(error));raise
