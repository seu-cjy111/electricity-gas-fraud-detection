"""Fit-free ablation on dynamic foundation weights of online-confirmed193."""
from pathlib import Path
import sys,time,json
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate as dart_gate
from cached_conditional_reduction_v193 import gates as reduction_gates
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
from full_prediction_cache_v150 import source as verified_source
OUT=BASE/'outputs/v194_dynamic_pruning'
def row_weights(w,keys,cfg,u,g):
    ix=keys.index(cfg['target']);r=cfg['recipe'];drop=r['fraction']*reduction_gates(u,g)[r['gate']];den=1-drop*w[ix];answer=np.broadcast_to(w,(len(u),len(w))).copy()
    for j in range(len(w)):answer[:,j]=w[j]*(1-drop if j==ix else np.ones(len(u)))/den
    assert answer.min()>=0 and np.allclose(answer.sum(axis=1),1,rtol=0,atol=1e-12);return answer
def score_standard(ranks,weights):return sum(weights[:,j]*ranks[:,j] for j in range(ranks.shape[1]))
def forward(s,m,d,u,g):
    first=s+.3*u*(m-s);return first+.05*g*(d-first)
def reduce_weights(weights,indices,fraction):
    mass=sum(weights[:,j] for j in indices);den=1-fraction*mass;answer=weights.copy();answer[:,indices]*=1-fraction;answer/=den[:,None]
    assert answer.min()>=0 and np.allclose(answer.sum(axis=1),1,rtol=0,atol=1e-12);return answer
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);ctx=Experiment();base=read_json('v166_candidate_config.json');cfg=read_json('outputs/submission_v193/candidate_configuration.json');previous=read_json('outputs/v193_conditional_reduction/report.json');keys=[k for k,w in cfg['updated_base_weights'].items() if w>0];w=np.asarray([cfg['updated_base_weights'][k] for k in keys]);assert len(keys)==44
    p178=read_json('outputs/v178_reliability/plan.json');p180=read_json('outputs/v180_dart_reliability/plan.json');recipes=[dict(name='single_'+k,keys=[k],fraction=f) for k in keys for f in [.25,.5,1.]]
    for threshold in [.0005,.001,.002,.005,.01]:
        group=[k for k in keys if cfg['updated_base_weights'][k]<=threshold]
        if group:
            for f in [.25,.5,1.]:recipes.append(dict(name=f'dust_{threshold}',keys=group,fraction=f))
    recipes=list({(tuple(r['keys']),r['fraction']):r for r in recipes}.values())
    plan=dict(baseline='v193_conditional_reduction',source193_sha256=digest(BASE/'outputs/submission_v193/submission_v193.csv'),source193_config_sha256=digest(BASE/'outputs/submission_v193/candidate_configuration.json'),recipes=recipes,feature_sha256=cfg['feature_sha256'],
        selection='Select one best folds1/2 reduction, freeze, then check remaining cached folds and2027. Require positive mean and alternate vs193.',existing193_rowwise_reduction_preserved=True,no_training=True,no_automatic_upload=True,no_arbitrary_gain_threshold=True,independent_new_test=False,code_sha256=digest(Path(__file__)))
    guard(OUT/'plan.json',plan);assert digest(BASE/'outputs/v174_cross_fuel/features.pkl')==plan['feature_sha256'];frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index];u=support(frame,cfg['monthly_shape']);g=dart_gate(frame,cfg['dart_shape']);cache={}
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))}
    def data(tag):
        if tag not in cache:
            _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];ranks=pd.DataFrame({k:ctx.prediction(base['models'][k],tag) for k in keys}).rank(pct=True).to_numpy();ww=row_weights(w,keys,cfg['conditional_reduction'],u[b],g[b]);standard=score_standard(ranks,ww)
            m=pd.Series(ctx.prediction(p178['model'],tag)).rank(pct=True).to_numpy();d=pd.Series(ctx.prediction(p180['dart_model'],tag)).rank(pct=True).to_numpy();score=forward(standard,m,d,u[b],g[b]);auc=float(roc_auc_score(ctx.y.iloc[b],score));known=next(r for r in previous['confirmation'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12
            cache[tag]=dict(query=b,ranks=ranks,weights=ww,standard=standard,monthly=m,dart=d,u=u[b],g=g[b],score=score,auc=auc,effect=(1-.3*u[b])*(1-.05*g[b]))
        return cache[tag]
    def predict(r,tag):
        d=data(tag);ix=[keys.index(k) for k in r['keys']];mass=sum(d['weights'][:,j] for j in ix);removed=sum(d['weights'][:,j]*d['ranks'][:,j] for j in ix);s=(d['standard']-r['fraction']*removed)/(1-r['fraction']*mass);return d['score']+d['effect']*(s-d['standard'])
    rows=[]
    for recipe in recipes:
        results=[]
        for tag in ['fold_1','fold_2']:
            d=data(tag);auc=float(roc_auc_score(ctx.y.iloc[d['query']],predict(recipe,tag)));results.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc']))
        rows.append(dict(recipe=recipe,results=results,mean_gain=float(np.mean([r['gain'] for r in results]))))
    save_json(OUT/'screening.json',rows);eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
            d=data(tag);auc=float(roc_auc_score(ctx.y.iloc[d['query']],predict(selected['recipe'],tag)));results.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc']))
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0);report=dict(selected=selected,confirmation=results,validated_positive=passed,candidates_tested=len(recipes),elapsed_seconds=round(time.monotonic()-start,2),no_training=True,independent_new_test=False);save_json(OUT/'report.json',report)
    if passed:
        ix=[keys.index(k) for k in selected['recipe']['keys']]
        for row in results:
            d=data(row['tag']);ww=reduce_weights(d['weights'],ix,selected['recipe']['fraction']);score=forward(score_standard(d['ranks'],ww),d['monthly'],d['dart'],d['u'],d['g']);assert abs(roc_auc_score(ctx.y.iloc[d['query']],score)-row['auc'])<1e-12
        export(plan,cfg,selected['recipe'],results,keys,w,preserved)
    assert all(digest(BASE/p)==h for p,h in preserved.items()) and digest(Path(__file__))==plan['code_sha256'];print(json.dumps(report,ensure_ascii=False),flush=True)
def export(plan,cfg,recipe,results,keys,w,preserved):
    source=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert source is not None and all(digest(Path(v['path']))==v['sha256'] for v in source['meta']['models'].values());r175=read_json('outputs/submission_v175/conditional_verification.json');r180=read_json('outputs/submission_v180/conditional_verification.json');assert digest(BASE/'outputs/submission_v175/joint_monthly_full.txt')==r175['new_model_sha256'] and digest(BASE/'outputs/submission_v180/v180_dart_neural_tree.txt')==r180['new_model_sha256']
    ids=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']).client_id.to_numpy();ranks=source['frame'].loc[ids,keys].rank(pct=True).to_numpy();frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids];u=support(frame,cfg['monthly_shape']);g=dart_gate(frame,cfg['dart_shape']);ww=row_weights(w,keys,cfg['conditional_reduction'],u,g)
    m=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();d=pd.read_csv(BASE/'outputs/submission_v180/v180_dart_neural_tree_customer_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();old=pd.read_csv(BASE/'outputs/submission_v193/submission_v193.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();assert np.allclose(forward(score_standard(ranks,ww),m,d,u,g),old,rtol=0,atol=1e-12)
    nw=reduce_weights(ww,[keys.index(k) for k in recipe['keys']],recipe['fraction']);score=forward(score_standard(ranks,nw),m,d,u,g);assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1
    out=BASE/'outputs/submission_v194';out.mkdir(exist_ok=True);declaration=dict(base193_configuration=cfg,extra_reduction=recipe,source193_sha256=plan['source193_sha256'],source193_config_sha256=plan['source193_config_sha256'],plan_sha256=digest(OUT/'plan.json'),report_sha256=digest(OUT/'report.json'),no_training=True,independent_new_test=False);guard(out/'candidate_configuration.json',declaration)
    output=out/'submission_v194.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False);saved=pd.read_csv(output,float_precision='round_trip');assert len(saved)==58069 and saved.client_id.is_unique and saved.columns.tolist()==['client_id','target'] and np.array_equal(saved.client_id,ids) and np.array_equal(saved.target.to_numpy(),score);assert all(digest(BASE/p)==h for p,h in preserved.items())
    receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,all_six_cv_scores_explicit_weights_replayed=True,source193_full_forward_replayed=True,new194_full_forward_replayed=True,row_weights_nonnegative_and_normalized=True,source_models_hash_checked=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),no_models_retrained=True,five_fold_mean_auc=float(np.mean([r['auc'] for r in results[:5]])),mean_gain_vs193=float(np.mean([r['gain'] for r in results[:5]])),alternative_auc=results[-1]['auc'],alternative_gain_vs193=results[-1]['gain'],independent_new_test=False,uploaded_by_agent=False);save_json(out/'candidate_verification.json',receipt);save_json(out/'candidate_metadata.json',dict(configuration=declaration,verification=receipt));pointer=dict(version='v194_dynamic_pruning',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],status='prepared_locally_not_uploaded',source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc']);save_json('latest_submission.json',pointer);save_json('latest_conditional_submission.json',pointer);print('Verified194 '+json.dumps(receipt),flush=True)
if __name__=='__main__':main()
