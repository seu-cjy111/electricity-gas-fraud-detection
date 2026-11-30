"""One full DART tree plus exact verified178 baseline; no base or neural refits."""
from pathlib import Path
from types import SimpleNamespace
import sys,time,json,gc,shutil,importlib
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
from cached_dart_reliability_v180 import gate
from cached_reliability_v177 import support
from full_prediction_cache_v150 import source as verified_source
import embedding_tree_runtime_v159 as runtime
OUT=BASE/'outputs/submission_v180'
def progress(phase,**kw):
    v=dict(current_round=180,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False,**kw);save_json('outputs/continuous_search/export180_state.json',v)
    current=read_json('outputs/continuous_search/current_run.json');current.update(current_round=180,phase=phase,controller_state='outputs/continuous_search/export180_state.json',updated_at=v['updated_at']);save_json('outputs/continuous_search/current_run.json',current)
    (BASE/'训练实时进度.md').write_text('# 冲榜实时进度\n\n'+v['updated_at']+'（北京时间）\n\n第180版全量生成：'+phase+'。\n\n只补训一个360轮DART分支，其余模型及神经表示全部复用。相对178版五折平均提高0.000004140、另一划分提高0.000002196，属于很微弱的历史调权收益，不是独立新验证。\n\n已保留177/178版，线上最好仍为177版0.909375986；不自动上传。\n',encoding='utf-8')
    print(json.dumps(v,ensure_ascii=False),flush=True)
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);report=read_json('outputs/v180_dart_reliability/report.json');assert report['positive'];selected=report['selected'];plan=read_json('outputs/v180_dart_reliability/plan.json');spec=plan['dart_model'];runtime.validate(spec)
    assert digest(BASE/'outputs/submission_v178/submission_v178.csv')==plan['baseline_csv_sha256'] and digest(BASE/'outputs/v174_cross_fuel/features.pkl')==plan['feature_sha256']
    old=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert old is not None
    old_models={k:dict(path=x['path'],sha256=x['sha256']) for k,x in old['meta']['models'].items()};assert len(old_models)==47 and all(digest(Path(x['path']))==x['sha256'] for x in old_models.values())
    meta175=read_json('outputs/submission_v175/conditional_verification.json');assert digest(BASE/'outputs/submission_v175/joint_monthly_full.txt')==meta175['new_model_sha256']
    config178=read_json('outputs/submission_v178/conditional_configuration.json');forecasts=BASE/'outputs/submission_v175/joint_monthly_forecasts.csv';assert digest(forecasts)==config178['source_forecast_sha256']
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv')) if p.parent!=OUT}
    declaration=dict(kind='support_gated_dart_on_conditional178',model=spec,selected=selected,source178_sha256=plan['baseline_csv_sha256'],source180_plan_sha256=digest(BASE/'outputs/v180_dart_reliability/plan.json'),old_models=old_models,
        source174_model_sha256=meta175['new_model_sha256'],source174_forecasts_sha256=digest(forecasts),
        code={p:digest(BASE/p) for p in ['export_dart_conditional_v180.py','cached_dart_reliability_v180.py','cached_reliability_v177.py','embedding_tree_runtime_v159.py']},post_confirmation_tuning=True,independent_new_test=False)
    guard(OUT/'conditional_configuration.json',declaration);progress('loading_full_cached_features')
    from make_submission_v7 import full_features
    train,y=full_features('train');test,_=full_features('test');train_index=train.index;test_index=test.index;combined=pd.concat([train,test]);del train,test;gc.collect()
    ctx=SimpleNamespace(index=combined.index,X=combined,load_features=lambda:combined)
    from new_rounds_v46_support import load_pool
    load_pool(ctx);del combined;gc.collect()
    for module in ['window_client_features_v102','monthly_profile_features_v148']:ctx.X=ctx.X.join(importlib.import_module(module).additions(),validate='one_to_one')
    raw=ctx.X[spec['neural_embedding_feature_signature']['raw_columns']].copy();ctx.X=None;gc.collect();train=raw.loc[train_index];test=raw.loc[test_index];del raw;gc.collect()
    truth=pd.read_csv(BASE/'train/client_train.csv').set_index('client_id').target;assert np.array_equal(truth.loc[train.index].to_numpy(),np.asarray(y))
    parent_entry=old['meta']['models']['v159_neural_representation_lgb'];cache=Path(parent_entry['feature_metadata']['train']['path']).parent
    assert all(digest(Path(x['path']))==x['sha256'] for x in parent_entry['feature_metadata'].values())
    key='v180_dart_neural_tree';dest=OUT/f'{key}_features';dest.mkdir(exist_ok=True)
    copied={}
    for role in ['train','test']:
        for suffix in ['_indices.npy','.npy','.npy.json']:
            src=cache/f'{role}{suffix}';target=dest/src.name
            if target.exists():assert digest(src)==digest(target)
            else:shutil.copy2(src,target)
            copied[str(target.relative_to(BASE))]=digest(target)
    # The frozen runtime checks checkpoint/index/extractor/output hashes on these copied caches.
    guard(OUT/'copied_neural_cache.json',dict(source=str(cache),files=copied,no_neural_retraining=True))
    inputs=old['manifest']['inputs'];versions=old['manifest']['versions'];progress('training_one_full_dart_branch',rounds=360)
    pred,entry=runtime.component(key,spec,360,selected['weight'],OUT,inputs,versions,y,train,test)
    prediction=pd.Series(pred,index=test.index);runtime.verify_component(spec,entry,prediction)
    sample=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']);ids=sample.client_id.to_numpy()
    baseline=pd.read_csv(BASE/'outputs/submission_v178/submission_v178.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();features=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids]
    s178=read_json('outputs/v178_reliability/selection.json')['selected'];original=pd.read_csv(BASE/'outputs/submission_v166/submission_v166.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();oldrank=pd.read_csv(forecasts,float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy()
    assert np.array_equal(baseline,original+s178['weight']*support(features,s178['recipe'])*(oldrank-original))
    reliability=gate(features,selected['recipe']);rank=prediction.loc[ids].rank(pct=True).to_numpy();score=baseline+selected['weight']*reliability*(rank-baseline)
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1 and np.array_equal(score[reliability==0],baseline[reliability==0])
    output=OUT/'submission_v180.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False)
    check=pd.read_csv(output,float_precision='round_trip');assert len(check)==58069 and check.client_id.is_unique and np.array_equal(check.client_id,ids) and check.columns.tolist()==['client_id','target'] and np.array_equal(check.target.to_numpy(),score)
    replay=runtime.lgb.Booster(model_file=entry['path']).predict(runtime.joined(test,np.load(dest/'test.npy')))
    assert np.allclose(pred,replay,rtol=0,atol=1e-12)
    assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in declaration['code'].items())
    receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,source178_reconstructed=True,old_models_hash_checked=True,new_full_models_trained=1,new_model_save_reload_replayed=True,
        new_model=entry,enabled_clients=int((reliability>0).sum()),output_recomputed=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),
        five_fold_mean_auc=float(np.mean([r['auc'] for r in selected['results'][:5]])),mean_gain_vs178=selected['mean_gain'],alternative_auc=selected['results'][-1]['auc'],alternative_gain_vs178=selected['alternate_gain'],
        elapsed_seconds=round(time.monotonic()-start,1),post_confirmation_tuning=True,independent_new_test=False,uploaded_by_agent=False)
    save_json(OUT/'conditional_verification.json',receipt);save_json(OUT/'conditional_metadata.json',dict(configuration=declaration,verification=receipt))
    pointer=dict(version='v180_dart_conditional',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc'],status='prepared_locally_not_uploaded',post_confirmation_tuning=True)
    save_json('latest_conditional_submission.json',pointer);save_json('latest_submission.json',pointer);progress('completed',file=str(output),sha256=receipt['sha256']);print(json.dumps({k:v for k,v in receipt.items() if k!='new_model'}),flush=True)
if __name__=='__main__':main()
