"""Cached, explicitly post-confirmation search of smooth shared-month reliability."""
from pathlib import Path
import sys,time,json
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
from full_prediction_cache_v150 import source as verified_source
OUT=BASE/'outputs/v177_reliability'
def support(frame,recipe):
    months=frame.JOINT174_shared_months.to_numpy(dtype='float64');residual=frame.JOINT174_residual_pair_share.fillna(0).to_numpy(dtype='float64');coverage=frame.JOINT174_shared_span_coverage.fillna(0).to_numpy(dtype='float64')
    if recipe['type']=='hard':w=(months>=recipe['start']).astype(float)
    else:w=np.clip((months-recipe['start'])/(recipe['full']-recipe['start']),0,1)
    if recipe.get('smooth_residual'):w*=np.clip((residual-.5)/.4,0,1)
    else:w*=residual>=.75
    w*=coverage>=.5
    assert np.isfinite(w).all() and w.min()>=0 and w.max()<=1
    return w
def status(phase,**kw):
    v=dict(current_round=177,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False,**kw)
    save_json('outputs/continuous_search/reliability177_state.json',v)
    (BASE/'训练实时进度.md').write_text('# 冲榜实时进度\n\n'+v['updated_at']+'（北京时间）\n\n第177轮：复用全部模型，检查条件融合的平滑可靠性与邻近比例。阶段：'+phase+'。\n\n线上已确认175版0.909331906；不自动上传。全部历史划分已反复用于选择，本轮明确为缓存调权，不是独立新验证。\n',encoding='utf-8')
    print(json.dumps(v,ensure_ascii=False),flush=True)
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);status('loading_cached_predictions')
    base=read_json('v166_candidate_config.json');p175=read_json('outputs/v175_conditional_cross/plan.json');r175=read_json('outputs/v175_conditional_cross/report.json');assert r175['validated_positive']
    recipes=[dict(name=f'hard{n}',type='hard',start=n) for n in [48,60,72]]+[
        dict(name=f'ramp{a}_{b}',type='ramp',start=a,full=b) for a,b in [(36,84),(48,72),(48,96),(60,108)]]+[
        dict(name=f'ramp{a}_{b}_soft_season',type='ramp',start=a,full=b,smooth_residual=True) for a,b in [(36,84),(48,96)]]
    plan=dict(baseline='v175_conditional_cross',baseline_csv_sha256=digest(BASE/'outputs/submission_v175/submission_v175.csv'),
        recipes=recipes,weights=[.125,.15,.2,.25],model=p175['model'],feature_sha256=p175['feature_sha256'],code_sha256=digest(Path(__file__)),
        selection='All cached five folds and2027 participate in tuning. Require mean>175 and alternate>175; choose maximum five-fold mean among eligible. No new training or independent confirmation.',
        previous_174_and_175_results_seen=True,no_training=True,no_neural_training=True,no_automatic_upload=True)
    guard(OUT/'plan.json',plan);assert digest(BASE/'outputs/v174_cross_fuel/features.pkl')==plan['feature_sha256']
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))}
    ctx=Experiment();frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index];gates=[support(frame,r) for r in recipes]
    oldgate=support(frame,dict(type='hard',start=60));data={}
    for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
        _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
        old=ctx.blend(base,tag);new=pd.Series(ctx.prediction(plan['model'],tag)).rank(pct=True).to_numpy();difference=new-old
        baseline=old+.1*oldgate[b]*difference;auc=float(roc_auc_score(ctx.y.iloc[b],baseline));saved=next(r for r in r175['confirmation'] if r['tag']==tag)
        assert abs(auc-saved['auc'])<1e-12
        data[tag]=dict(b=b,y=ctx.y.iloc[b].to_numpy(),original=old,difference=difference,baseline=baseline,auc=auc)
    rows=[]
    for ri,recipe in enumerate(recipes):
        for weight in plan['weights']:
            scores=[]
            for tag,d in data.items():
                score=d['original']+weight*gates[ri][d['b']]*d['difference'];auc=float(roc_auc_score(d['y'],score))
                scores.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc']))
            rows.append(dict(recipe=recipe,weight=weight,results=scores,mean_gain=float(np.mean([r['gain'] for r in scores[:5]])),alternate_gain=scores[-1]['gain']))
    save_json(OUT/'search.json',rows);eligible=[r for r in rows if r['mean_gain']>0 and r['alternate_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None
    guard(OUT/'selection.json',dict(selected=selected,post_confirmation_tuning=True));report=dict(selected=selected,positive=bool(selected),elapsed_seconds=round(time.monotonic()-start,2),recipes_tested=len(rows),no_training=True,post_confirmation_tuning=True,independent_new_test=False)
    save_json(OUT/'report.json',report)
    if selected:export(plan,selected,preserved)
    assert all(digest(BASE/p)==h for p,h in preserved.items());status('completed',positive=bool(selected),selected=selected)
def export(plan,selected,preserved):
    status('exporting_from_verified_forecasts');out=BASE/'outputs/submission_v177';out.mkdir(exist_ok=True)
    source=BASE/'outputs/submission_v175';verification=read_json(source/'conditional_verification.json');configuration=read_json(source/'conditional_configuration.json')
    assert digest(source/'submission_v175.csv')==verification['sha256']==plan['baseline_csv_sha256']
    assert digest(source/'joint_monthly_full.txt')==verification['new_model_sha256'] and all(digest(Path(v['path']))==v['sha256'] for v in configuration['source_models'].values())
    old=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert old is not None
    sample=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']);ids=sample.client_id.to_numpy()
    base=pd.read_csv(BASE/'outputs/submission_v166/submission_v166.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy()
    forecast=source/'joint_monthly_forecasts.csv';pred=pd.read_csv(forecast,float_precision='round_trip').set_index('client_id').loc[ids,'prediction'];rank=pred.rank(pct=True).to_numpy()
    # The source verified full model was replayed against these forecasts before175 export.
    oldrank=base+.1*support(pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids],dict(type='hard',start=60))*(rank-base)
    oldcsv=pd.read_csv(source/'submission_v175.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();assert np.array_equal(oldrank,oldcsv)
    features=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids];reliability=support(features,selected['recipe']);score=base+selected['weight']*reliability*(rank-base)
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1 and np.array_equal(score[reliability==0],base[reliability==0])
    declaration=dict(plan_sha256=digest(OUT/'plan.json'),selected=selected,source_forecast_sha256=digest(forecast),source175_verification_sha256=digest(source/'conditional_verification.json'),source175_model_sha256=verification['new_model_sha256'],post_confirmation_tuning=True,independent_new_test=False)
    guard(out/'conditional_configuration.json',declaration);output=out/'submission_v177.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False)
    replay=pd.read_csv(output,float_precision='round_trip');assert replay.columns.tolist()==['client_id','target'] and replay.client_id.is_unique and len(replay)==58069 and np.array_equal(replay.client_id,ids) and np.array_equal(replay.target.to_numpy(),score)
    assert all(digest(BASE/p)==h for p,h in preserved.items())
    receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,source175_reconstructed=True,source_models_hash_checked=True,no_models_retrained=True,
        enabled_clients=int((reliability>0).sum()),output_recomputed=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),five_fold_mean_auc=float(np.mean([r['auc'] for r in selected['results'][:5]])),
        mean_gain_vs175=selected['mean_gain'],alternative_auc=selected['results'][-1]['auc'],alternative_gain_vs175=selected['alternate_gain'],post_confirmation_tuning=True,independent_new_test=False,uploaded_by_agent=False)
    save_json(out/'conditional_verification.json',receipt);save_json(out/'conditional_metadata.json',dict(configuration=declaration,verification=receipt))
    pointer=dict(version='v177_reliability',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc'],status='prepared_locally_not_uploaded',post_confirmation_tuning=True)
    save_json('latest_conditional_submission.json',pointer);save_json('latest_submission.json',pointer);print('Verified177 '+json.dumps(receipt),flush=True)
if __name__=='__main__':main()
