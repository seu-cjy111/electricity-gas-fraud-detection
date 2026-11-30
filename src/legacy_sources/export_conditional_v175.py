"""Reconstruct v166 exactly, fit one new v174 full branch, apply frozen support gate."""
from pathlib import Path
from types import SimpleNamespace
import sys,time,gc,json,importlib
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from v18_support import read_json,save_json,digest,clone
from fast_goss_search_v139 import guard,hash_ids,hash_array
from full_prediction_cache_v150 import source as verified_source
import embedding_tree_runtime_v159 as runtime
OUT=BASE/'outputs/submission_v175'
def progress(phase,**kw):
    v=dict(round=175,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False,**kw)
    save_json('outputs/continuous_search/export175_state.json',v)
    (BASE/'训练实时进度.md').write_text('# 冲榜实时进度\n\n'+v['updated_at']+'（北京时间）\n\n第175版提交文件生成阶段：'+phase+'。\n\n条件融合已完成五折及另一划分验证，两项均提高。复用166版47个全量模型和已有神经表示，只补训1个新树分支；不自动上传。\n',encoding='utf-8')
    print(json.dumps(v,ensure_ascii=False),flush=True)
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);report=read_json('outputs/v175_conditional_cross/report.json');assert report['validated_positive']
    plan=read_json('outputs/v175_conditional_cross/plan.json');selected=report['selected'];assert selected==read_json('outputs/v175_conditional_cross/fixed_selection.json')['selected']
    base=read_json('v166_candidate_config.json');assert digest(BASE/'v166_candidate_config.json')==plan['source_sha256'];assert base['blend_method']=='rank'
    baseline_root=BASE/'outputs/submission_v166';baseline_csv=baseline_root/'submission_v166.csv'
    old=verified_source(baseline_root/'submission_metadata.json');assert old is not None
    source_models={k:dict(path=v['path'],sha256=v['sha256']) for k,v in old['meta']['models'].items()}
    assert len(source_models)==47 and all(digest(Path(v['path']))==v['sha256'] for v in source_models.values())
    sample=pd.read_csv(BASE/'SampleSubmission.csv',usecols=['client_id']);ids=sample.client_id.to_numpy();baseline=pd.read_csv(baseline_csv,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy()
    spec=plan['model'];sig=runtime.validate(spec);fs=spec['cross_fuel_monthly_signature']
    assert digest(BASE/'cross_fuel_monthly_v174.py')==fs['builder_sha256'] and digest(BASE/'outputs/v174_cross_fuel/manifest.json')==fs['manifest_sha256'] and digest(BASE/'outputs/v174_cross_fuel/features.pkl')==fs['feature_sha256']==plan['feature_sha256']
    rounds_by_fold=[read_json(BASE/spec['folder']/f'fold_{f}_metrics.json')['best_iteration'] for f in range(1,6)];rounds=int(np.median(rounds_by_fold))
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv')) if p.parent!=OUT}
    config=dict(kind='conditional_rank_blend',source='v166_candidate_config.json',source_sha256=digest(BASE/'v166_candidate_config.json'),model=spec,
        selected=selected,gate=plan['gates'][selected['gate']],rounds=rounds,rounds_by_fold=rounds_by_fold,report_sha256=digest(BASE/'outputs/v175_conditional_cross/report.json'),
        baseline_csv_sha256=digest(baseline_csv),baseline_components_sha256=old['component_sha256'],source_models=source_models,
        code={p:digest(BASE/p) for p in ['export_conditional_v175.py','quick_conditional_cross_v175.py','cross_fuel_monthly_v174.py','embedding_tree_runtime_v159.py','new_rounds_v46_support.py']},
        prior_174_confirmation_seen=True,independent_new_test=False,uploaded_by_agent=False)
    guard(OUT/'conditional_configuration.json',config)
    progress('loading_full_cached_features')
    from make_submission_v7 import full_features
    train,y=full_features('train');test,_=full_features('test')
    original_train_index=train.index;original_test_index=test.index
    combined=pd.concat([train,test]);del train,test;gc.collect()
    ctx=SimpleNamespace(index=combined.index,X=combined,load_features=lambda:combined)
    from new_rounds_v46_support import load_pool
    load_pool(ctx);del combined;gc.collect()
    for module in ['window_client_features_v102','monthly_profile_features_v148','cross_fuel_monthly_v174']:
        ctx.X=ctx.X.join(importlib.import_module(module).additions(),validate='one_to_one')
    raw=ctx.X[sig['raw_columns']].copy();ctx.X=None;gc.collect()
    train=raw.loc[original_train_index];test=raw.loc[original_test_index];del raw;gc.collect()
    truth=pd.read_csv(BASE/'train/client_train.csv').set_index('client_id').target
    assert np.array_equal(truth.loc[train.index].to_numpy(),np.asarray(y))
    assert np.array_equal(np.load(BASE/'outputs/v157_attention_arrays/train/client_ids.npy'),train.index.to_numpy(dtype=str))
    assert np.array_equal(np.load(BASE/'outputs/v157_attention_arrays/test/client_ids.npy'),test.index.to_numpy(dtype=str))
    parent_entry=old['meta']['models']['v159_neural_representation_lgb'];cache_info=parent_entry['feature_metadata']
    assert all(digest(Path(x['path']))==x['sha256'] for x in cache_info.values())
    cache=Path(cache_info['train']['path']).parent;assert cache==Path(cache_info['test']['path']).parent
    prefix=Path(sig['full_encoder']['path']);zt=runtime.representations(prefix,np.arange(len(train),dtype='int64'),cache,'train');zs=runtime.representations(prefix,np.arange(len(test),dtype='int64'),cache,'test','test')
    xa=runtime.joined(train,zt);xb=runtime.joined(test,zs);runtime.categorical(xa,xb,spec['categorical']);del train,test,zt,zs;gc.collect()
    guard(OUT/'new_tree_configuration.json',dict(model=spec,rounds=rounds,train_ids_sha256=hash_ids(xa.index),test_ids_sha256=hash_ids(xb.index),training_target_sha256=hash_array(np.asarray(y)),training_matrix_sha256=hash_array(xa.to_numpy()),test_matrix_sha256=hash_array(xb.to_numpy())))
    path=OUT/'joint_monthly_full.txt'
    if not path.exists():
        params=clone(spec['parameters']);params['n_estimators']=rounds
        model=runtime.lgb.LGBMClassifier(**params);progress('training_one_full_branch',rounds=rounds)
        model.fit(xa,y);model.booster_.save_model(str(path));del model;gc.collect()
    model=runtime.lgb.Booster(model_file=str(path));assert model.current_iteration()==rounds and model.feature_name()==spec['columns']
    pred=model.predict(xb);reloaded=runtime.lgb.Booster(model_file=str(path)).predict(xb);assert np.array_equal(pred,reloaded)
    pd.DataFrame(dict(client_id=xb.index,prediction=pred)).to_csv(OUT/'joint_monthly_forecasts.csv',index=False)
    new=pd.Series(pred,index=xb.index).loc[ids].rank(pct=True).to_numpy()
    from cross_fuel_monthly_v174 import additions
    f=additions().loc[ids];g=config['gate'];gate=(f.JOINT174_shared_months.ge(g['months'])&f.JOINT174_shared_span_coverage.ge(g['coverage'])&f.JOINT174_residual_pair_share.ge(g['residual'])).to_numpy()
    if selected['strategy']=='add':score=baseline+gate*selected['weight']*(new-baseline)
    else:
        parent_rank=old['frame'].loc[ids,'v159_neural_representation_lgb'].rank(pct=True).to_numpy()
        score=baseline+gate*selected['weight']*base['weights']['v159_neural_representation_lgb']*(new-parent_rank)
    assert np.array_equal(score[~gate],baseline[~gate]) and np.isfinite(score).all() and score.min()>=0 and score.max()<=1
    output=OUT/'submission_v175.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False)
    saved=pd.read_csv(output,float_precision='round_trip');assert len(saved)==58069 and saved.client_id.is_unique and saved.columns.tolist()==['client_id','target'] and np.array_equal(saved.client_id,ids) and np.array_equal(saved.target.to_numpy(),score)
    replay_rank=pd.Series(runtime.lgb.Booster(model_file=str(path)).predict(xb),index=xb.index).loc[ids].rank(pct=True).to_numpy()
    assert np.array_equal(new,replay_rank) and all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in config['code'].items())
    mean=float(np.mean([r['auc'] for r in report['confirmation'][:5]]));gain=float(np.mean([r['gain'] for r in report['confirmation'][:5]]))
    receipt=dict(file=str(output.resolve()),sha256=digest(output),rows=58069,all_test_customers_present=True,template_order_matches=True,
        source_ensemble_reconstructed=True,source_47_models_hash_checked=True,new_full_models_trained=1,reused_neural_representations=True,
        new_model_sha256=digest(path),new_model_save_reload_replayed=True,output_recomputed=True,enabled_clients=int(gate.sum()),
        inactive_customers_equal_baseline=True,old_artifacts_unchanged=True,old_artifacts_checked=len(preserved),five_fold_mean_auc=mean,five_fold_mean_gain=gain,
        alternative_auc=report['confirmation'][-1]['auc'],alternative_gain=report['confirmation'][-1]['gain'],prior_174_confirmation_seen=True,
        independent_new_test=False,elapsed_seconds=round(time.monotonic()-start,1),uploaded_by_agent=False)
    save_json(OUT/'conditional_verification.json',receipt);save_json(OUT/'conditional_metadata.json',dict(configuration=config,verification=receipt))
    pointer=dict(version='v175_conditional_cross',file=str(output.relative_to(BASE)).replace('\\','/'),sha256=receipt['sha256'],status='prepared_locally_not_uploaded',source_cv_mean_auc=mean,source_alternative_auc=receipt['alternative_auc'],protocol='fixed_customer_support_gate',generic_retrainer_supported=False)
    save_json('latest_conditional_submission.json',pointer);save_json('latest_submission.json',pointer)
    progress('completed',file=str(output),sha256=receipt['sha256'],enabled_clients=int(gate.sum()));print(json.dumps(receipt),flush=True)
if __name__=='__main__':main()
