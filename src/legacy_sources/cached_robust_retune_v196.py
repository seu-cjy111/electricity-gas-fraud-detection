"""Weighted trimmed/median consensus of frozen193 foundation predictions; no fitting."""
from pathlib import Path
import sys,time,json
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from cached_dynamic_pruning_v194 import row_weights,score_standard,forward
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
from full_prediction_cache_v150 import source as verified_source
OUT=BASE/'outputs/v196_robust_fusion'
def robust(ranks,weights,method,trim=0.):
    order=np.argsort(ranks,axis=1,kind='stable');values=np.take_along_axis(ranks,order,axis=1);w=np.take_along_axis(weights,order,axis=1);c=np.cumsum(w,axis=1)
    if method=='median':return values[np.arange(len(values)),np.argmax(c>=.5,axis=1)]
    assert method=='trimmed' and 0<=trim<.5
    kept=np.maximum(np.minimum(c,1-trim)-np.maximum(c-w,trim),0);total=kept.sum(axis=1);assert (total>0).all();return (kept*values).sum(axis=1)/total
def preflight():
    p=np.array([[.1,.2,.9],[.7,.7,.7]]);w=np.array([[.2,.5,.3],[.2,.5,.3]])
    assert np.allclose(robust(p,w,'median'),[.2,.7])
    assert np.allclose(robust(p,w,'trimmed',.2),[.19/.6,.7])
    assert np.allclose(robust(p,w,'trimmed',0),(p*w).sum(axis=1))
    for method,trim in [('median',0),('trimmed',.2)]:
        a=robust(p,w,method,trim);assert np.allclose(a,robust(p[:,[2,0,1]],w[:,[2,0,1]],method,trim))
        assert np.allclose(a,robust(np.column_stack([p,[1.,0.]]),np.column_stack([w,[0.,0.]]),method,trim))
    print('Robust196 preflight passed: analytic weighted median/trim, zero-weight outliers, permutation and constant inputs.',flush=True)
def main():
    preflight();start=time.monotonic();OUT.mkdir(exist_ok=True);ctx=Experiment();base=read_json('v166_candidate_config.json');cfg=read_json('outputs/submission_v193/candidate_configuration.json');previous=read_json('outputs/v195_robust_fusion/report.json');keys=[k for k,w in cfg['updated_base_weights'].items() if w>0];w=np.asarray([cfg['updated_base_weights'][k] for k in keys]);assert len(keys)==44
    rules=[dict(name=f'trim_{t}',method='trimmed',trim=t) for t in [.075,.1,.125,.15,.2]]
    recipes=[dict(rule=r,blend=a) for r in rules for a in [.4,.5,.6,.75,1.] if not(r['trim']==.1 and a==.5)];p178=read_json('outputs/v178_reliability/plan.json');p180=read_json('outputs/v180_dart_reliability/plan.json')
    plan=dict(baseline='v195_robust_fusion',source195_sha256=digest(BASE/'outputs/submission_v195/submission_v195.csv'),source195_config_sha256=digest(BASE/'outputs/submission_v195/candidate_configuration.json'),source193_sha256=digest(BASE/'outputs/submission_v193/submission_v193.csv'),source193_config_sha256=digest(BASE/'outputs/submission_v193/candidate_configuration.json'),recipes=recipes,feature_sha256=cfg['feature_sha256'],
        selection='Select one best mean gain on folds1/2; freeze before remaining cached folds and2027; require positive mean and alternate vs195.',
        fixed193_dynamic_weights_preserved=True,no_training=True,no_automatic_upload=True,no_arbitrary_gain_threshold=True,independent_new_test=False,code_sha256=digest(Path(__file__)),row_weight_code_sha256=digest(BASE/'cached_dynamic_pruning_v194.py'))
    guard(OUT/'plan.json',plan);guard(OUT/'preflight.json',dict(passed=True,code_sha256=plan['code_sha256']));assert digest(BASE/'outputs/v174_cross_fuel/features.pkl')==plan['feature_sha256'];frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index];u=support(frame,cfg['monthly_shape']);g=gate(frame,cfg['dart_shape']);cache={}
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))}
    def data(tag):
        if tag not in cache:
            _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];ranks=pd.DataFrame({k:ctx.prediction(base['models'][k],tag) for k in keys}).rank(pct=True).to_numpy();ww=row_weights(w,keys,cfg['conditional_reduction'],u[b],g[b]);standard=score_standard(ranks,ww)
            m=pd.Series(ctx.prediction(p178['model'],tag)).rank(pct=True).to_numpy();d=pd.Series(ctx.prediction(p180['dart_model'],tag)).rank(pct=True).to_numpy();baseline_consensus=robust(ranks,ww,'trimmed',.1);baseline_standard=standard+.5*(baseline_consensus-standard);score=forward(baseline_standard,m,d,u[b],g[b]);auc=float(roc_auc_score(ctx.y.iloc[b],score));known=next(r for r in previous['confirmation'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12
            consensus={r['name']:robust(ranks,ww,r['method'],r['trim']) for r in rules};cache[tag]=dict(query=b,standard=standard,consensus=consensus,monthly=m,dart=d,u=u[b],g=g[b],auc=auc)
        return cache[tag]
    def assess(recipe,tag):
        d=data(tag);s=d['standard']+recipe['blend']*(d['consensus'][recipe['rule']['name']]-d['standard']);score=forward(s,d['monthly'],d['dart'],d['u'],d['g']);auc=float(roc_auc_score(ctx.y.iloc[d['query']],score));return dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc'])
    rows=[]
    for recipe in recipes:
        r=[assess(recipe,t) for t in ['fold_1','fold_2']];rows.append(dict(recipe=recipe,results=r,mean_gain=float(np.mean([x['gain'] for x in r]))))
    save_json(OUT/'screening.json',rows);eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:results=[assess(selected['recipe'],t) for t in [f'fold_{f}' for f in range(1,6)]+['seed2027']]
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0);report=dict(selected=selected,confirmation=results,validated_positive=passed,candidates_tested=len(recipes),elapsed_seconds=round(time.monotonic()-start,2),no_training=True,independent_new_test=False);save_json(OUT/'report.json',report)
    if passed:export(plan,cfg,selected['recipe'],results,keys,w,preserved)
    assert all(digest(BASE/p)==h for p,h in preserved.items()) and digest(Path(__file__))==plan['code_sha256'] and digest(BASE/'cached_dynamic_pruning_v194.py')==plan['row_weight_code_sha256'];print(json.dumps(report,ensure_ascii=False),flush=True)
def export(plan,cfg,recipe,results,keys,w,preserved):
    source=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert source is not None and all(digest(Path(v['path']))==v['sha256'] for v in source['meta']['models'].values());r175=read_json('outputs/submission_v175/conditional_verification.json');r180=read_json('outputs/submission_v180/conditional_verification.json');assert digest(BASE/'outputs/submission_v175/joint_monthly_full.txt')==r175['new_model_sha256'] and digest(BASE/'outputs/submission_v180/v180_dart_neural_tree.txt')==r180['new_model_sha256']
    ids=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']).client_id.to_numpy();ranks=source['frame'].loc[ids,keys].rank(pct=True).to_numpy();frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids];u=support(frame,cfg['monthly_shape']);g=gate(frame,cfg['dart_shape']);ww=row_weights(w,keys,cfg['conditional_reduction'],u,g);standard=score_standard(ranks,ww)
    m=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();d=pd.read_csv(BASE/'outputs/submission_v180/v180_dart_neural_tree_customer_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();old=pd.read_csv(BASE/'outputs/submission_v195/submission_v195.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();baseline_consensus=robust(ranks,ww,'trimmed',.1);baseline_standard=standard+.5*(baseline_consensus-standard);assert np.allclose(forward(baseline_standard,m,d,u,g),old,rtol=0,atol=1e-12)
    rule=recipe['rule'];consensus=robust(ranks,ww,rule['method'],rule['trim']);mixed=standard+recipe['blend']*(consensus-standard);score=forward(mixed,m,d,u,g)
    from verify_robust_trim_v195 import slow_trim
    reference_indices=np.random.default_rng(196).choice(len(ids),1024,replace=False);reference=np.asarray([slow_trim(ranks[i],ww[i],rule['trim']) for i in reference_indices]);assert np.allclose(reference,consensus[reference_indices],rtol=0,atol=1e-12);assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1
    out=BASE/'outputs/submission_v196';out.mkdir(exist_ok=True);declaration=dict(source195_sha256=plan['source195_sha256'],source195_config_sha256=plan['source195_config_sha256'],base193_configuration=cfg,robust_recipe=recipe,source193_sha256=plan['source193_sha256'],source193_config_sha256=plan['source193_config_sha256'],plan_sha256=digest(OUT/'plan.json'),report_sha256=digest(OUT/'report.json'),no_training=True,independent_new_test=False);guard(out/'candidate_configuration.json',declaration)
    output=out/'submission_v196.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False);saved=pd.read_csv(output,float_precision='round_trip');assert len(saved)==58069 and saved.client_id.is_unique and saved.columns.tolist()==['client_id','target'] and np.array_equal(saved.client_id,ids) and np.array_equal(saved.target.to_numpy(),score);assert all(digest(BASE/p)==h for p,h in preserved.items())
    receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,source195_full_forward_replayed=True,new196_full_forward_replayed=True,primitive_analytic_tests_passed=True,actual_test_customers_slow_reference_checked=1024,source_models_hash_checked=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),no_models_retrained=True,five_fold_mean_auc=float(np.mean([r['auc'] for r in results[:5]])),mean_gain_vs195=float(np.mean([r['gain'] for r in results[:5]])),alternative_auc=results[-1]['auc'],alternative_gain_vs195=results[-1]['gain'],independent_new_test=False,uploaded_by_agent=False);save_json(out/'candidate_verification.json',receipt);save_json(out/'candidate_metadata.json',dict(configuration=declaration,verification=receipt));pointer=dict(version='v196_robust_fusion',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],status='prepared_locally_not_uploaded',source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc']);save_json('latest_submission.json',pointer);save_json('latest_conditional_submission.json',pointer);print('Verified196 '+json.dumps(receipt),flush=True)
if __name__=='__main__':main()
