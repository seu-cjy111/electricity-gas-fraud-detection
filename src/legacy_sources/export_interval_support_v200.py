"""Export200 only after its frozen six cached split checks pass against196."""
from pathlib import Path
from types import SimpleNamespace
import sys,time,json,gc,importlib,shutil
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_array,hash_ids
from full_prediction_cache_v150 import source as verified_source
from cached_dynamic_pruning_v194 import row_weights,score_standard,forward
from cached_robust_fusion_v195 import robust
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
from cached_interval_support_v200 import quality
import embedding_tree_runtime_v159 as runtime
OUT=BASE/'outputs/submission_v200'

def progress(phase,**kw):
    v=dict(current_round=200,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False,**kw);save_json('outputs/continuous_search/export200_state.json',v)
    c=read_json('outputs/continuous_search/current_run.json');c.update(current_round=200,phase=phase,controller_state='outputs/continuous_search/export200_state.json',updated_at=v['updated_at']);save_json('outputs/continuous_search/current_run.json',c)
    (BASE/'训练实时进度.md').write_text('# 冲榜实时进度\n\n'+v['updated_at']+'（北京时间）\n\n第200版全量生成：'+phase+'。\n\n账期覆盖季节拟合分支通过本地复查，只补一个全量树，复用已有神经表示和196版分数。线上最好仍为196版0.909694065。不自动上传。\n',encoding='utf-8');print(v,flush=True)

def main():
    start=time.monotonic();report=read_json('outputs/v200_interval_support/report.json');assert report['validated_positive'];selected=report['selected']['recipe'];plan=read_json('outputs/v199_interval_search/plan.json');spec=plan['model'];runtime.validate(spec);OUT.mkdir(exist_ok=True)
    assert digest(BASE/'outputs/submission_v196/submission_v196.csv')==plan['baseline_csv_sha256']
    support_plan=read_json('outputs/v200_interval_support/plan.json');assert support_plan['code_sha256']==digest(BASE/'cached_interval_support_v200.py') and support_plan['source199_plan_sha256']==digest(BASE/'outputs/v199_interval_search/plan.json') and support_plan['source_model']==spec
    for tag,v in report['prediction_hashes'].items():
        root=BASE/spec['folder'];assert digest(root/f'{tag}.txt')==v['model_sha256'] and digest(root/f'{tag}.csv')==v['prediction_sha256']
    sig=spec['interval_feature_signature'];assert digest(BASE/'interval_seasonal_features_v199.py')==sig['builder_sha256'] and digest(BASE/'outputs/v199_interval_features/manifest.json')==sig['manifest_sha256'] and digest(BASE/'outputs/v199_interval_features/features.pkl')==sig['features_sha256']
    old=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert old is not None and all(digest(Path(v['path']))==v['sha256'] for v in old['meta']['models'].values())
    v175=read_json('outputs/submission_v175/conditional_verification.json');v180=read_json('outputs/submission_v180/conditional_verification.json');assert digest(BASE/'outputs/submission_v175/joint_monthly_full.txt')==v175['new_model_sha256'] and digest(BASE/'outputs/submission_v180/v180_dart_neural_tree.txt')==v180['new_model_sha256']
    rounds_by_fold=[read_json(BASE/spec['folder']/f'fold_{i}_metrics.json')['best_iteration'] for i in range(1,6)];rounds=int(np.median(rounds_by_fold))
    declaration=dict(kind='support_gated_interval_expert_added_to196',model=spec,selected=selected,rounds=rounds,rounds_by_fold=rounds_by_fold,
        baseline196_sha256=plan['baseline_csv_sha256'],baseline196_config_sha256=digest(BASE/'outputs/submission_v196/candidate_configuration.json'),report_sha256=digest(BASE/'outputs/v200_interval_support/report.json'),support_plan_sha256=digest(BASE/'outputs/v200_interval_support/plan.json'),source199_report_sha256=digest(BASE/'outputs/v199_interval_search/report.json'),
        code={p:digest(BASE/p) for p in ['export_interval_support_v200.py','cached_interval_support_v200.py','search_interval_seasonal_v199.py','interval_seasonal_features_v199.py','conditional_baseline_v196.py','embedding_tree_runtime_v159.py']},independent_new_test=False)
    guard(OUT/'candidate_configuration.json',declaration);preserved=read_json('outputs/v199_interval_search/manifest.json')['preserved_files'];progress('loading_full_cached_features')
    from make_submission_v7 import full_features
    train,y=full_features('train');test,_=full_features('test');ti=train.index;vi=test.index;combined=pd.concat([train,test]);del train,test;gc.collect();ctx=SimpleNamespace(index=combined.index,X=combined,load_features=lambda:combined)
    from new_rounds_v46_support import load_pool
    load_pool(ctx);del combined;gc.collect()
    for module in ['window_client_features_v102','monthly_profile_features_v148','cross_fuel_monthly_v174','interval_seasonal_features_v199']:ctx.X=ctx.X.join(importlib.import_module(module).additions(),validate='one_to_one')
    raw=ctx.X[spec['neural_embedding_feature_signature']['raw_columns']].copy();ctx.X=None;gc.collect();train=raw.loc[ti];test=raw.loc[vi];del raw;gc.collect()
    truth=pd.read_csv(BASE/'train/client_train.csv').set_index('client_id').target;assert np.array_equal(truth.loc[ti].to_numpy(),np.asarray(y))
    guard(OUT/'full_matrix_manifest.json',dict(train_ids_sha256=hash_ids(ti),test_ids_sha256=hash_ids(vi),target_sha256=hash_array(np.asarray(y)),train_sha256=hash_array(train.to_numpy()),test_sha256=hash_array(test.to_numpy())))
    parent=old['meta']['models']['v159_neural_representation_lgb'];cache=Path(parent['feature_metadata']['train']['path']).parent;assert all(digest(Path(v['path']))==v['sha256'] for v in parent['feature_metadata'].values())
    key='v199_interval_features_tree';dest=OUT/f'{key}_features';dest.mkdir(exist_ok=True)
    for role in ['train','test']:
        for suffix in ['_indices.npy','.npy','.npy.json']:
            src=cache/f'{role}{suffix}';target=dest/src.name
            if target.exists():assert digest(target)==digest(src)
            else:shutil.copy2(src,target)
    progress('training_one_full_tree',rounds=rounds);pred,entry=runtime.component(key,spec,rounds,selected['weight'],OUT,old['manifest']['inputs'],old['manifest']['versions'],y,train,test);runtime.verify_component(spec,entry,pd.Series(pred,index=test.index))
    booster=runtime.lgb.Booster(model_file=entry['path']);matrix=runtime.joined(test,np.load(dest/'test.npy'));cats=[c for c in matrix if c in spec['categorical']];assert len(cats)==len(booster.pandas_categorical)
    for col,levels in zip(cats,booster.pandas_categorical):matrix[col]=pd.Categorical(matrix[col],categories=levels)
    assert np.allclose(pred,booster.predict(matrix),rtol=0,atol=1e-12)
    ids=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']).client_id.to_numpy();parent196=read_json('outputs/submission_v196/candidate_configuration.json');cfg=parent196['base193_configuration'];keys=[k for k,w in cfg['updated_base_weights'].items() if w>0];w=np.array([cfg['updated_base_weights'][k] for k in keys]);ranks=old['frame'].loc[ids,keys].rank(pct=True).to_numpy();frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ids];u=support(frame,cfg['monthly_shape']);g=gate(frame,cfg['dart_shape']);ww=row_weights(w,keys,cfg['conditional_reduction'],u,g);s=score_standard(ranks,ww);br=parent196['robust_recipe'];s+=br['blend']*(robust(ranks,ww,'trimmed',br['rule']['trim'])-s)
    m=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();d=pd.read_csv(BASE/'outputs/submission_v180/v180_dart_neural_tree_customer_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();baseline=pd.read_csv(BASE/'outputs/submission_v196/submission_v196.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();assert np.allclose(forward(s,m,d,u,g),baseline,rtol=0,atol=1e-12)
    rank=pd.Series(pred,index=vi).loc[ids].rank(pct=True).to_numpy()
    q=quality(pd.read_pickle(BASE/'outputs/v199_interval_features/features.pkl').loc[ids],selected['rule'])
    if selected['mode']=='add':score=baseline+selected['weight']*q*(rank-baseline)
    else:assert selected['mode']=='replace_monthly';score=baseline+selected['weight']*q*.3*u*(1-.05*g)*(rank-m)
    assert np.isfinite(score).all() and score.min()>=0 and score.max()<=1 and np.array_equal(score[q==0],baseline[q==0])
    output=OUT/'submission_v200.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False);saved=pd.read_csv(output,float_precision='round_trip');assert len(saved)==58069 and saved.client_id.is_unique and saved.columns.tolist()==['client_id','target'] and np.array_equal(saved.client_id,ids) and np.array_equal(saved.target.to_numpy(),score)
    assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in declaration['code'].items())
    results=report['confirmation'];receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,enabled_clients=int((q>0).sum()),inactive_clients_unchanged=True,source196_full_replayed=True,source_model_hashes_checked=True,new_models_trained=1,new_model=entry,new_model_save_reload_replayed=True,output_recomputed=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),five_fold_mean_auc=float(np.mean([r['auc'] for r in results[:5]])),mean_gain_vs196=float(np.mean([r['gain'] for r in results[:5]])),alternative_auc=results[-1]['auc'],alternative_gain_vs196=results[-1]['gain'],elapsed_seconds=round(time.monotonic()-start,1),independent_new_test=False,uploaded_by_agent=False)
    save_json(OUT/'candidate_verification.json',receipt);save_json(OUT/'candidate_metadata.json',dict(configuration=declaration,verification=receipt));pointer=dict(version='v200_interval_support',file=output.relative_to(BASE).as_posix(),sha256=receipt['sha256'],status='prepared_locally_not_uploaded',source_cv_mean_auc=receipt['five_fold_mean_auc'],source_alternative_auc=receipt['alternative_auc']);save_json('latest_submission.json',pointer);save_json('latest_conditional_submission.json',pointer);progress('completed',file=str(output),sha256=receipt['sha256']);print(json.dumps({k:v for k,v in receipt.items() if k!='new_model'}),flush=True)

if __name__=='__main__':main()
