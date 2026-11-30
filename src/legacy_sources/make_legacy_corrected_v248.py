"""Expand verified test-alias correction into four frozen legacy core models; no new fitting."""
from pathlib import Path
from types import SimpleNamespace
from datetime import datetime,timezone,timedelta
import sys,time,gc
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb
from make_submission_v7 import full_features
from audit_legacy_core_v247 import load_core,categorical
from full_prediction_cache_v150 import source as verified_source
from cached_dynamic_pruning_v194 import row_weights,score_standard,forward
from cached_robust_retune_v196 import robust
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
from cached_interval_support_v200 import quality
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids
import embedding_tree_runtime_v159 as neural
OUT=BASE/'outputs/submission_v248'

def status(phase,**kw):
    v=dict(current_round=248,phase=phase,updated_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds'),**kw)
    save_json('outputs/continuous_search/legacy248_state.json',v);print(v,flush=True)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    report=read_json('outputs/v247_legacy_corruption_probe/report.json');check=read_json('outputs/v247_legacy_corruption_probe/independent_check.json')
    assert report['validated_corruption_harm'] and check['passed'] and check['validated_corruption_harm']
    audit=read_json('outputs/v246_feature_cache_audit/report.json');assert audit['training_values_bitwise_unchanged']
    assert digest(audit['override_path'])==audit['override_sha256']
    current=read_json('best_online_submission.json');assert current['public_auc']==.909974379
    parent=BASE/'outputs/submission_v246/submission_v246.csv';receipt=read_json('outputs/submission_v246/candidate_verification.json')
    assert digest(parent)==receipt['sha256']==current['sha256']
    source=verified_source(BASE/'outputs/submission_v166/submission_metadata.json');assert source is not None
    metadata=source['meta'];cfg=read_json('outputs/submission_v196/candidate_configuration.json');foundation=cfg['base193_configuration']
    chosen=report['models_replayed'];ids=pd.read_csv(BASE/'SampleSubmission.csv').client_id
    plan=dict(baseline=246,baseline_csv_sha256=digest(parent),models=chosen,
        feature_audit_sha256=digest(BASE/'outputs/v246_feature_cache_audit/report.json'),
        diagnostic_sha256=digest(BASE/'outputs/v247_legacy_corruption_probe/report.json'),
        diagnostic_independent_check_sha256=digest(BASE/'outputs/v247_legacy_corruption_probe/independent_check.json'),
        method='Recompute four legacy predictions on verified corrected test aliases; replay robust196 core; propagate through200 convex blend and222 global.95 factor.',
        no_training=True,no_test_labels=True,training_and_published_local_cv_unchanged=True,
        other_components_preserved=True,code={p:digest(BASE/p) for p in ['make_legacy_corrected_v248.py','audit_legacy_core_v247.py','cached_dynamic_pruning_v194.py','cached_robust_retune_v196.py']})
    guard(OUT/'plan.json',plan)
    status('loading_existing_test_features')
    initial,_=full_features('test');ctx=SimpleNamespace(index=initial.index,X=initial,load_features=lambda:initial)
    core=load_core(ctx);assert ctx.index.equals(pd.Index(ids))
    patch=pd.read_pickle(audit['override_path']).loc[ctx.index]
    models=[];new={}
    for key in chosen:
        spec=metadata['config']['models'][key];entry=metadata['models'][key]
        assert digest(entry['path'])==entry['sha256']
        model=lgb.Booster(model_file=entry['path']);rawcols=[c for c in spec['columns'] if not c.startswith('NN159_')]
        frame=core[rawcols].copy()
        if len(rawcols)!=len(spec['columns']):
            meta=entry['feature_metadata']['test'];assert digest(meta['path'])==meta['sha256']
            fm=read_json(meta['path']);array_path=Path(meta['path']).with_suffix('')
            assert digest(array_path)==fm['output_sha256']
            z=np.load(array_path);assert z.shape==(len(ids),96)
            frame=frame.join(pd.DataFrame(z,index=frame.index,columns=neural.LATENT),validate='one_to_one')
        frame=frame[spec['columns']];categorical(frame,spec,model)
        before=model.predict(frame,num_threads=4);old=source['frame'].loc[ids,key].to_numpy()
        error=float(np.max(np.abs(before-old)));assert error<1e-12,(key,error)
        assert np.array_equal(pd.Series(before).rank(pct=True),pd.Series(old).rank(pct=True))
        for col in audit['aliases']:
            if col in frame:frame[col]=patch[col].to_numpy(dtype='float32')
        after=model.predict(frame,num_threads=4);assert np.isfinite(after).all() and ((after>=0)&(after<=1)).all()
        path=OUT/(key+'_forecasts.csv')
        pd.DataFrame(dict(client_id=ids,original=old,corrected=after)).to_csv(path,index=False)
        new[key]=after;models.append(dict(key=key,path=entry['path'],model_sha256=entry['sha256'],
            old_prediction_max_error=error,forecasts=str(path.resolve()),forecasts_sha256=digest(path),
            prediction_changed_clients=int((before!=after).sum())))
        status('corrected_legacy_model_replayed',key=key,changed_clients=models[-1]['prediction_changed_clients'])
        del frame,model;gc.collect()
    keys=[key for key,w in foundation['updated_base_weights'].items() if w>0]
    weights=np.array([foundation['updated_base_weights'][key] for key in keys])
    original=source['frame'].loc[ids,keys].rank(pct=True).to_numpy();repaired=original.copy()
    for key,p in new.items():repaired[:,keys.index(key)]=pd.Series(p).rank(pct=True).to_numpy()
    fpath=BASE/'outputs/v174_cross_fuel/features.pkl';assert digest(fpath)==foundation['feature_sha256']
    f=pd.read_pickle(fpath).loc[ids];u=support(f,foundation['monthly_shape']);g=gate(f,foundation['dart_shape'])
    ww=row_weights(weights,keys,foundation['conditional_reduction'],u,g);r=cfg['robust_recipe']
    def consensus(table):
        s=score_standard(table,ww);return s+r['blend']*(robust(table,ww,'trimmed',r['rule']['trim'])-s)
    monthly=pd.read_csv(BASE/'outputs/submission_v175/joint_monthly_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy()
    dart=pd.read_csv(BASE/'outputs/submission_v180/v180_dart_neural_tree_customer_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy()
    old196=forward(consensus(original),monthly,dart,u,g);new196=forward(consensus(repaired),monthly,dart,u,g)
    original196=pd.read_csv(BASE/'outputs/submission_v196/submission_v196.csv',float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy()
    assert np.max(np.abs(old196-original196))<1e-12
    cfg200=read_json('outputs/submission_v200/candidate_configuration.json')
    q=quality(pd.read_pickle(BASE/'outputs/v199_interval_features/features.pkl').loc[ids],cfg200['selected']['rule'])
    multiplier=.95*(1-cfg200['selected']['weight']*q)
    baseline=pd.read_csv(parent,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy()
    score=baseline+multiplier*(new196-old196)
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    output=OUT/'submission_v248.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False)
    pd.DataFrame(dict(client_id=ids,parent_score=baseline,original196=old196,corrected196=new196,
        propagation=multiplier,target=score)).to_csv(OUT/'forward_replay.csv',index=False)
    save_json(OUT/'candidate_configuration.json',dict(plan_sha256=digest(OUT/'plan.json'),models=models,
        dynamic_base_configuration_sha256=digest(BASE/'outputs/submission_v196/candidate_configuration.json'),
        original_component_matrix_sha256=source['component_sha256'],source_metadata_sha256=source['metadata_sha256'],
        replay_path=str((OUT/'forward_replay.csv').resolve()),replay_sha256=digest(OUT/'forward_replay.csv')))
    saved=pd.read_csv(output,float_precision='round_trip');assert saved.client_id.equals(ids) and len(saved)==58069 and saved.client_id.is_unique
    assert np.array_equal(saved.target,score)
    save_json(OUT/'candidate_verification.json',dict(file=str(output.resolve()),sha256=digest(output),rows=58069,
        five_fold_mean_auc=receipt['five_fold_mean_auc'],alternative_auc=receipt['alternative_auc'],
        cv_metrics_inherited_from246=True,no_new_local_model_gain_claimed=True,counterfactual_diagnostic_passed=True,
        online_gain_unknown=True,source196_replayed=True,source_models_unchanged=True,no_training=True,
        corrected_legacy_models=chosen,uploaded_by_agent=False,elapsed_seconds=round(time.monotonic()-start,1)))
    assert all(digest(BASE/p)==h for p,h in plan['code'].items())
    status('generated_pending_independent_check',file=str(output.resolve()),sha256=digest(output))

if __name__=='__main__':main()
