"""Targeted reliability-conditioned reduction of148 after global192 failed confirmation."""
from pathlib import Path
import sys,time,json
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from conditional_baseline_v181 import Baseline180
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
from blend_methods_v12 import combine
from full_prediction_cache_v150 import source as verified_source
OUT=BASE/'outputs/v193_conditional_reduction';TARGET='v148_monthly_lgb'
def gates(u,g):return dict(soft_monthly=u,active_monthly=(u>0).astype(float),dart_support=g,outside_monthly=(u==0).astype(float))
def changed_standard(ranks,w,ix,drop):
    standard=sum(w[j]*ranks[:,j] for j in range(len(w)));return (standard-drop*w[ix]*ranks[:,ix])/(1-drop*w[ix])
def explicit_standard(ranks,w,ix,drop):
    den=1-drop*w[ix];answer=np.zeros(len(drop));total=np.zeros(len(drop))
    for j in range(len(w)):
        weight=w[j]*(1-drop if j==ix else np.ones(len(drop)))/den;answer+=weight*ranks[:,j];total+=weight
    assert np.allclose(total,1,rtol=0,atol=1e-12);return answer
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);ctx=Experiment();base=read_json('v166_candidate_config.json');cfg=read_json('outputs/submission_v191/candidate_configuration.json');previous=read_json('outputs/v191_third_pruning/report.json');ref=Baseline180(ctx)
    keys=[k for k,w in cfg['updated_base_weights'].items() if w>0];w=np.asarray([cfg['updated_base_weights'][k] for k in keys]);ix=keys.index(TARGET);assert len(keys)==44
    recipes=[dict(gate=g,fraction=f) for g in ['soft_monthly','active_monthly','dart_support','outside_monthly'] for f in [.25,.5,.75,1.]]
    plan=dict(baseline='v191_third_pruning',source191_sha256=digest(BASE/'outputs/submission_v191/submission_v191.csv'),source191_config_sha256=digest(BASE/'outputs/submission_v191/candidate_configuration.json'),target=TARGET,recipes=recipes,
        hypothesis='Global reduction of148 was not stable in192; test whether reduction only in customers covered by the newer monthly branch avoids overlap.',
        selection='Freeze best folds1/2 candidate, then check remaining cached folds and2027; mean and alternate must improve vs191.',previous192_confirmation_seen=True,no_training=True,no_automatic_upload=True,no_arbitrary_gain_threshold=True,independent_new_test=False,code_sha256=digest(Path(__file__)))
    guard(OUT/'plan.json',plan);preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))};cache={}
    def data(tag):
        if tag not in cache:
            d=ref.data(tag);b=d['query'];raw=np.column_stack([ctx.prediction(base['models'][k],tag) for k in keys]);ranks=pd.DataFrame(raw).rank(pct=True).to_numpy();s=sum(w[j]*ranks[:,j] for j in range(len(w)));effect=(1-ref.a[b])*(1-ref.d[b]);score=d['score']+effect*(s-ctx.blend(base,tag));auc=float(roc_auc_score(ctx.y.iloc[b],score));known=next(r for r in previous['confirmation'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12
            cache[tag]=dict(query=b,ranks=ranks,standard=s,score=score,effect=effect,auc=auc,gates=gates(ref.a[b]/.3,ref.d[b]/.05))
        return cache[tag]
    def assess(recipe,tag):
        d=data(tag);drop=recipe['fraction']*d['gates'][recipe['gate']];new=changed_standard(d['ranks'],w,ix,drop);score=d['score']+d['effect']*(new-d['standard']);auc=float(roc_auc_score(ctx.y.iloc[d['query']],score));return dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc'])
    rows=[]
    for recipe in recipes:
        r=[assess(recipe,t) for t in ['fold_1','fold_2']];rows.append(dict(recipe=recipe,results=r,mean_gain=float(np.mean([x['gain'] for x in r]))))
    save_json(OUT/'screening.json',rows);eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:results=[assess(selected['recipe'],tag) for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']]
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0);report=dict(selected=selected,confirmation=results,validated_positive=passed,candidates_tested=len(recipes),elapsed_seconds=round(time.monotonic()-start,2),no_training=True,independent_new_test=False);save_json(OUT/'report.json',report)
    if passed:
        for row in results:
            d=data(row['tag']);drop=selected['recipe']['fraction']*d['gates'][selected['recipe']['gate']];s=explicit_standard(d['ranks'],w,ix,drop);p=d['score']+d['effect']*(s-d['standard']);assert abs(roc_auc_score(ctx.y.iloc[d['query']],p)-row['auc'])<1e-12
        export(plan,selected['recipe'],results,keys,w,ix,preserved)
    assert all(digest(BASE/p)==h for p,h in preserved.items()) and digest(Path(__file__))==plan['code_sha256'];print(json.dumps(report,ensure_ascii=False),flush=True)
def export(plan,recipe,results,keys,w,ix,preserved):
    source=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert source is not None and all(digest(Path(v['path']))==v['sha256'] for v in source['meta']['models'].values())
    r175=read_json('outputs/submission_v175/conditional_verification.json');r180=read_json('outputs/submission_v180/conditional_verification.json');assert digest(BASE/'outputs/submission_v175/joint_monthly_full.txt')==r175['new_model_sha256'] and digest(BASE/'outputs/submission_v180/v180_dart_neural_tree.txt')==r180['new_model_sha256']
    p180=read_json('outputs/v180_dart_reliability/plan.json');fp=BASE/'outputs/v174_cross_fuel/features.pkl';assert digest(fp)==p180['feature_sha256'];ids=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']).client_id.to_numpy();frame=pd.read_pickle(fp).loc[ids]
    s178=read_json('outputs/v178_reliability/selection.json')['selected'];s180=read_json('outputs/v180_dart_reliability/selection.json')['selected'];u=support(frame,s178['recipe']);g=gate(frame,s180['recipe']);ranks=source['frame'].loc[ids,keys].rank(pct=True).to_numpy();standard=sum(w[j]*ranks[:,j] for j in range(len(w)))
    monthly=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();dart=pd.read_csv(BASE/'outputs/submission_v180/v180_dart_neural_tree_customer_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy()
    def forward(s):
        first=s+.3*u*(monthly-s);return first+.05*g*(dart-first)
    baseline=pd.read_csv(BASE/'outputs/submission_v191/submission_v191.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();assert np.allclose(forward(standard),baseline,rtol=0,atol=1e-12)
    drop=recipe['fraction']*gates(u,g)[recipe['gate']];new=changed_standard(ranks,w,ix,drop);explicit=explicit_standard(ranks,w,ix,drop);assert np.allclose(new,explicit,rtol=0,atol=1e-12);score=forward(explicit);assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1
    out=BASE/'outputs/submission_v193';out.mkdir(exist_ok=True);cfg=dict(updated_base_weights=dict(zip(keys,w.tolist())),conditional_reduction=dict(target=TARGET,recipe=recipe),monthly_cap=.3,dart_cap=.05,monthly_shape=s178['recipe'],dart_shape=s180['recipe'],source191_sha256=plan['source191_sha256'],plan_sha256=digest(OUT/'plan.json'),report_sha256=digest(OUT/'report.json'),feature_sha256=p180['feature_sha256'],no_training=True,independent_new_test=False);guard(out/'candidate_configuration.json',cfg)
    output=out/'submission_v193.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False);saved=pd.read_csv(output,float_precision='round_trip');assert len(saved)==58069 and saved.client_id.is_unique and saved.columns.tolist()==['client_id','target'] and np.array_equal(saved.client_id,ids) and np.array_equal(saved.target.to_numpy(),score);assert all(digest(BASE/p)==h for p,h in preserved.items())
    receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,all_six_cv_scores_explicit_row_weight_replayed=True,source191_full_forward_replayed=True,new193_full_forward_replayed=True,row_weights_nonnegative_and_normalized=True,source_models_hash_checked=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),no_models_retrained=True,five_fold_mean_auc=float(np.mean([r['auc'] for r in results[:5]])),mean_gain_vs191=float(np.mean([r['gain'] for r in results[:5]])),alternative_auc=results[-1]['auc'],alternative_gain_vs191=results[-1]['gain'],independent_new_test=False,uploaded_by_agent=False)
    save_json(out/'candidate_verification.json',receipt);save_json(out/'candidate_metadata.json',dict(configuration=cfg,verification=receipt));pointer=dict(version='v193_conditional_reduction',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],status='prepared_locally_not_uploaded',source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc']);save_json('latest_submission.json',pointer);save_json('latest_conditional_submission.json',pointer);print('Verified193 '+json.dumps(receipt),flush=True)
if __name__=='__main__':main()
