"""Guarded full204 weighted student; same nested hard-negative procedure."""
from pathlib import Path
from types import SimpleNamespace
import sys,time,gc,importlib
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from v18_support import read_json,save_json,digest,clone
from fast_goss_search_v139 import guard,hash_array,hash_ids
import embedding_tree_runtime_v159 as original
import hard_negative_runtime_v204 as hard
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
from cached_interval_support_v200 import quality
OUT=BASE/'outputs/submission_v204'

def progress(phase,**kw):
    v=dict(current_round=204,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False,**kw);save_json('outputs/continuous_search/export204_state.json',v);c=read_json('outputs/continuous_search/current_run.json');c.update(current_round=204,phase=phase,controller_state='outputs/continuous_search/export204_state.json',updated_at=v['updated_at']);save_json('outputs/continuous_search/current_run.json',c)
    (BASE/'训练实时进度.md').write_text('# 冲榜实时进度\n\n'+v['updated_at']+'（北京时间）\n\n第204版全量生成：'+phase+'。\n\n在全训练集内部重建两个教师和难负样本权重，再补一个全量分类树；不重训神经编码器。线上最好仍为200版0.909706246，不自动上传。\n',encoding='utf-8');print(v,flush=True)

def main():
    start=time.monotonic();report=read_json('outputs/v204_hard_search/report.json');assert report['validated_positive'];plan=read_json('outputs/v204_hard_search/plan.json');spec=plan['model'];sig=original.validate(spec);selected=report['selected'];OUT.mkdir(exist_ok=True)
    source=BASE/'outputs/submission_v200/submission_v200.csv';assert digest(source)==plan['baseline_csv_sha256'];prior_receipt=read_json('outputs/submission_v200/independent_replay.json');assert prior_receipt['csv_sha256']==digest(source) and prior_receipt['max_absolute_difference']==0
    parent200=read_json('outputs/submission_v200/candidate_configuration.json');assert all(digest(BASE/p)==h for p,h in parent200['code'].items())
    parent196=read_json('outputs/submission_v196/candidate_configuration.json')['base193_configuration'];assert digest(BASE/'outputs/v174_cross_fuel/features.pkl')==parent196['feature_sha256'] and digest(BASE/'outputs/v199_interval_features/features.pkl')==parent200['model']['interval_feature_signature']['features_sha256']
    assert digest(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv')=='c139489af237c63744fca473868807239c82979917d8297c0b39b4cc49f51fe5'
    assert spec['hard_negative_signature']['runtime_sha256']==digest(BASE/'hard_negative_runtime_v204.py') and spec['hard_negative_signature']['teacher']==hard.TEACHER
    rounds_by_fold=[read_json(BASE/spec['folder']/f'fold_{i}_metrics.json')['best_iteration'] for i in range(1,6)];rounds=int(np.median(rounds_by_fold));code=['export_hard_negative_v204.py','hard_negative_runtime_v204.py','search_hard_negative_v204.py','embedding_tree_runtime_v159.py','cached_interval_support_v200.py']
    declaration=dict(kind='hard_negative_weighted_tree_to200',model=spec,selected=selected,rounds=rounds,rounds_by_fold=rounds_by_fold,baseline200_sha256=digest(source),baseline200_config_sha256=digest(BASE/'outputs/submission_v200/candidate_configuration.json'),report_sha256=digest(BASE/'outputs/v204_hard_search/report.json'),code={p:digest(BASE/p) for p in code},independent_new_test=False);guard(OUT/'candidate_configuration.json',declaration);progress('loading_full_cached_features')
    from make_submission_v7 import full_features
    train,y=full_features('train');test,_=full_features('test');ti=train.index;vi=test.index;combined=pd.concat([train,test]);del train,test;gc.collect();ctx=SimpleNamespace(index=combined.index,X=combined,load_features=lambda:combined)
    from new_rounds_v46_support import load_pool
    load_pool(ctx);del combined;gc.collect()
    for name in ['window_client_features_v102','monthly_profile_features_v148','cross_fuel_monthly_v174']:ctx.X=ctx.X.join(importlib.import_module(name).additions(),validate='one_to_one')
    raw=ctx.X[sig['raw_columns']].copy();ctx.X=None;gc.collect();train=raw.loc[ti];test=raw.loc[vi];del raw;gc.collect();truth=pd.read_csv(BASE/'train/client_train.csv').set_index('client_id').target;assert np.array_equal(truth.loc[ti],np.asarray(y))
    weights=hard.training_weights(train,np.asarray(y),ti,np.arange(len(ti)),np.array([],dtype=int),sig['raw_columns'],spec['categorical'],'full_train',progress);weights_sha=digest(hard.OUT/'full_train/manifest.json')
    meta=read_json('outputs/submission_v166/submission_metadata.json');entry=meta['models']['v159_neural_representation_lgb'];assert all(digest(Path(v['path']))==v['sha256'] for v in entry['feature_metadata'].values());cache=Path(entry['feature_metadata']['train']['path']).parent;prefix=Path(sig['full_encoder']['path']);assert digest(prefix)==sig['full_encoder']['sha256']
    za=original.representations(prefix,np.arange(len(ti),dtype='int64'),cache,'train');zb=original.representations(prefix,np.arange(len(vi),dtype='int64'),cache,'test','test');xa=original.joined(train,za);xb=original.joined(test,zb);original.categorical(xa,xb,spec['categorical']);del train,test,za,zb;gc.collect()
    guard(OUT/'full_fit_configuration.json',dict(model=spec,rounds=rounds,train_ids_sha256=hash_ids(ti),test_ids_sha256=hash_ids(vi),labels_sha256=hash_array(np.asarray(y)),train_matrix_sha256=hash_array(xa.to_numpy()),test_matrix_sha256=hash_array(xb.to_numpy()),training_weights_sha256=hash_array(weights),weights_manifest_sha256=weights_sha))
    path=OUT/'hard_negative_full.txt'
    if not path.exists():
        progress('training_one_weighted_full_student',rounds=rounds);params=clone(spec['parameters']);params['n_estimators']=rounds;model=original.lgb.LGBMClassifier(**params);model.fit(xa,y,sample_weight=weights);model.booster_.save_model(str(path));del model;gc.collect()
    model=original.lgb.Booster(model_file=str(path));assert model.current_iteration()==rounds and model.feature_name()==spec['columns'];pred=model.predict(xb);assert np.array_equal(pred,original.lgb.Booster(model_file=str(path)).predict(xb));forecast=OUT/'hard_negative_customer_forecasts.csv';pd.DataFrame(dict(client_id=vi,prediction=pred)).to_csv(forecast,index=False)
    ids=pd.read_csv(BASE/'SampleSubmission.csv').client_id.to_numpy();baseline=pd.read_csv(source,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();rank=pd.Series(pred,index=vi).loc[ids].rank(pct=True).to_numpy()
    if selected['mode']=='add':score=baseline+selected['weight']*(rank-baseline);enabled=np.ones(len(ids),dtype=bool)
    else:
        assert selected['mode']=='replace_monthly';parent196=read_json('outputs/submission_v196/candidate_configuration.json')['base193_configuration'];f=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids];u=support(f,parent196['monthly_shape']);g=gate(f,parent196['dart_shape']);cfg200=read_json('outputs/submission_v200/candidate_configuration.json');q=quality(pd.read_pickle(BASE/'outputs/v199_interval_features/features.pkl').loc[ids],cfg200['selected']['rule']);effective=.3*u*(1-.05*g)*(1-cfg200['selected']['weight']*q);oldrank=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();score=baseline+selected['weight']*effective*(rank-oldrank);enabled=effective>0;assert np.array_equal(score[~enabled],baseline[~enabled])
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1;output=OUT/'submission_v204.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False);saved=pd.read_csv(output,float_precision='round_trip');assert saved.columns.tolist()==['client_id','target'] and len(saved)==58069 and saved.client_id.is_unique and np.array_equal(saved.client_id,ids) and np.array_equal(saved.target.to_numpy(),score)
    preserved=read_json('outputs/v204_hard_search/manifest.json')['preserved_files'];assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in declaration['code'].items());results=report['confirmation'];receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,enabled_clients=int(enabled.sum()),source200_unchanged=True,new_full_student=dict(path=str(path.resolve()),sha256=digest(path),rounds=rounds),new_full_teachers=read_json(hard.OUT/'full_train/manifest.json')['teachers'],full_training_weights_manifest_sha256=weights_sha,full_forecast=dict(path=str(forecast.resolve()),sha256=digest(forecast)),new_model_save_reload_replayed=True,old_artifacts_unchanged=True,no_neural_retraining=True,five_fold_mean_auc=float(np.mean([r['auc'] for r in results[:5]])),mean_gain_vs200=float(np.mean([r['gain'] for r in results[:5]])),alternative_auc=results[-1]['auc'],alternative_gain_vs200=results[-1]['gain'],elapsed_seconds=round(time.monotonic()-start,1),independent_new_test=False,uploaded_by_agent=False)
    save_json(OUT/'candidate_verification.json',receipt);save_json(OUT/'candidate_metadata.json',dict(configuration=declaration,verification=receipt));pointer=dict(version='v204_hard_negative',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],status='prepared_locally_not_uploaded',source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc']);save_json('latest_submission.json',pointer);save_json('latest_conditional_submission.json',pointer);progress('completed',file=str(output),sha256=receipt['sha256']);print({k:v for k,v in receipt.items() if k not in ['new_full_teachers']},flush=True)

if __name__=='__main__':main()
