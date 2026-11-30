"""Independent sequential-tail-removal reference on actual195 weights and customers."""
from pathlib import Path
import sys,time
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from cached_dynamic_pruning_v194 import row_weights,score_standard,forward
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
from cached_robust_fusion_v195 import robust
from v18_support import read_json,save_json,digest
from full_prediction_cache_v150 import source as verified_source
OUT=BASE/'outputs/submission_v195'
def slow_trim(values,weights,trim):
    order=np.argsort(values,kind='stable');values=values[order];w=weights[order].copy()
    left=trim
    for j in range(len(w)):
        taken=min(float(w[j]),left);w[j]-=taken;left-=taken
        if left<=1e-15:break
    left=trim
    for j in range(len(w)-1,-1,-1):
        taken=min(float(w[j]),left);w[j]-=taken;left-=taken
        if left<=1e-15:break
    assert np.isclose(w.sum(),1-2*trim,rtol=0,atol=1e-12);return np.dot(w,values)/w.sum()
def main():
    start=time.monotonic();plan=read_json('outputs/v195_robust_fusion/plan.json');report=read_json('outputs/v195_robust_fusion/report.json');receipt=read_json(OUT/'candidate_verification.json');assert report['validated_positive']
    recipe=report['selected']['recipe'];assert recipe['rule']['method']=='trimmed';trim=recipe['rule']['trim'];cfg=read_json('outputs/submission_v193/candidate_configuration.json');base=read_json('v166_candidate_config.json');keys=[k for k,w in cfg['updated_base_weights'].items() if w>0];w=np.asarray([cfg['updated_base_weights'][k] for k in keys]);ctx=Experiment()
    assert digest(BASE/'cached_robust_fusion_v195.py')==plan['code_sha256'] and digest(BASE/'cached_dynamic_pruning_v194.py')==plan['row_weight_code_sha256'] and digest(BASE/'outputs/v174_cross_fuel/features.pkl')==plan['feature_sha256']
    frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index];u=support(frame,cfg['monthly_shape']);g=gate(frame,cfg['dart_shape']);p178=read_json('outputs/v178_reliability/plan.json');p180=read_json('outputs/v180_dart_reliability/plan.json');rng=np.random.default_rng(195);replays=[]
    for known in report['confirmation']:
        tag=known['tag'];_,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];ranks=pd.DataFrame({k:ctx.prediction(base['models'][k],tag) for k in keys}).rank(pct=True).to_numpy();ww=row_weights(w,keys,cfg['conditional_reduction'],u[b],g[b]);standard=score_standard(ranks,ww);fast=robust(ranks,ww,'trimmed',trim);ix=rng.choice(len(b),min(1000,len(b)),replace=False)
        reference=np.asarray([slow_trim(ranks[i],ww[i],trim) for i in ix]);assert np.allclose(fast[ix],reference,rtol=0,atol=1e-12)
        m=pd.Series(ctx.prediction(p178['model'],tag)).rank(pct=True).to_numpy();d=pd.Series(ctx.prediction(p180['dart_model'],tag)).rank(pct=True).to_numpy();s=standard+recipe['blend']*(fast-standard);score=forward(s,m,d,u[b],g[b]);auc=float(roc_auc_score(ctx.y.iloc[b],score));assert abs(auc-known['auc'])<1e-12
        replays.append(dict(tag=tag,auc=auc,slow_reference_customers=len(ix),max_reference_difference=float(np.max(np.abs(fast[ix]-reference)))))
    source=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert source is not None and all(digest(Path(v['path']))==v['sha256'] for v in source['meta']['models'].values())
    v175=read_json('outputs/submission_v175/conditional_verification.json');v180=read_json('outputs/submission_v180/conditional_verification.json');assert digest(BASE/'outputs/submission_v175/joint_monthly_full.txt')==v175['new_model_sha256'] and digest(BASE/'outputs/submission_v180/v180_dart_neural_tree.txt')==v180['new_model_sha256']
    ids=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']).client_id.to_numpy();ranks=source['frame'].loc[ids,keys].rank(pct=True).to_numpy();frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids];u=support(frame,cfg['monthly_shape']);g=gate(frame,cfg['dart_shape']);ww=row_weights(w,keys,cfg['conditional_reduction'],u,g);standard=score_standard(ranks,ww);fast=robust(ranks,ww,'trimmed',trim);ix=rng.choice(len(ids),2000,replace=False);slow=np.asarray([slow_trim(ranks[i],ww[i],trim) for i in ix]);assert np.allclose(fast[ix],slow,rtol=0,atol=1e-12)
    m=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();d=pd.read_csv(BASE/'outputs/submission_v180/v180_dart_neural_tree_customer_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();baseline=pd.read_csv(BASE/'outputs/submission_v193/submission_v193.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();assert np.allclose(forward(standard,m,d,u,g),baseline,rtol=0,atol=1e-12)
    s=standard+recipe['blend']*(fast-standard);score=forward(s,m,d,u,g);output=OUT/'submission_v195.csv';saved=pd.read_csv(output,float_precision='round_trip');assert len(saved)==58069 and saved.client_id.is_unique and np.array_equal(saved.client_id,ids) and saved.columns.tolist()==['client_id','target'] and np.isfinite(saved.target).all() and saved.target.between(0,1).all() and np.allclose(saved.target,score,rtol=0,atol=1e-12) and digest(output)==receipt['sha256']
    result=dict(file=str(output.resolve()),sha256=receipt['sha256'],rows=58069,all_six_scores_replayed=replays,sequential_weight_removal_reference_passed=True,reference_customers_checked=sum(r['slow_reference_customers'] for r in replays)+2000,test_reference_customers=2000,max_test_reference_difference=float(np.max(np.abs(fast[ix]-slow))),source193_reconstructed=True,whole_submission_recomputed=True,models_hash_checked=True,no_training=True,elapsed_seconds=round(time.monotonic()-start,2),verifier_code_sha256=digest(Path(__file__)),uploaded_by_agent=False)
    save_json(OUT/'independent_trim_replay.json',result);print({k:v for k,v in result.items() if k!='all_six_scores_replayed'},flush=True)
if __name__=='__main__':main()
