# -*- coding: utf-8 -*-
"""核对最新候选文件、全部测试客户、融合复算和旧版文件校验值。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from blend_methods_v12 import combine

BASE=Path(__file__).resolve().parent


def read_json(path):
    return json.loads((BASE/path).read_text(encoding='utf-8'))


def main():
    latest=read_json('latest_submission.json')
    assert latest['status']=='prepared_locally'
    file=(BASE/latest['file']).resolve()
    assert file.is_relative_to(BASE)
    out=file.parent
    meta=read_json(out/'submission_metadata.json')
    cfg=read_json(meta['source_candidate'])
    assert meta['config']==cfg and latest['sha256']==meta['sha256']
    manifest=read_json(out/'training_manifest.json')
    assert manifest['config']==cfg
    assert manifest['source_sha256']==hashlib.sha256((BASE/meta['source_candidate']).read_bytes()).hexdigest()
    assert hashlib.sha256(file.read_bytes()).hexdigest()==meta['sha256']
    sub=pd.read_csv(file,float_precision='round_trip')
    sample=pd.read_csv(BASE/'SampleSubmission.csv')
    test=pd.read_csv(BASE/'test/client_test.csv',usecols=['client_id'])
    assert len(sub)==len(sample)==len(test)==58069
    assert sub.columns.tolist()==sample.columns.tolist()==['client_id','target']
    assert sub.client_id.is_unique and sub.client_id.equals(sample.client_id)
    assert set(sub.client_id)==set(test.client_id)
    assert np.isfinite(sub.target).all() and sub.target.between(0,1).all()
    components=pd.read_csv(out/'component_predictions.csv',float_precision='round_trip').set_index('client_id')
    assert components.index.is_unique and len(components)==len(sub)
    components=components.loc[sub.client_id]
    keys=list(meta['weights'])
    rebuilt=combine(components[keys].to_numpy(),[meta['weights'][k] for k in keys],meta['blend_method'])
    assert np.allclose(rebuilt,sub.target.to_numpy(),atol=1e-12,rtol=0)
    for key,model in meta['models'].items():
        assert hashlib.sha256(Path(model['path']).read_bytes()).hexdigest()==model['sha256']
        assert model['weight']==meta['weights'][key]
        assert model['rounds']==manifest['rounds'][key]==int(np.median(manifest['rounds_by_fold'][key]))
        if cfg['models'][key].get('seasonal_bag_signature'):
            from seasonal_bag_runtime_v152 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['seasonal_bag_signature']
            for name in ['seasonal_bag_runtime_v152.py',sig['input_module']+'.py']+list(sig['dependency_code']):
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('attention_bag_signature'):
            from attention_bag_runtime_v157 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            for name in ['attention_bag_runtime_v157.py']+list(cfg['models'][key]['attention_bag_signature']['dependency_code']):
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('neural_embedding_feature_signature'):
            from embedding_tree_runtime_v159 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            for name in ['embedding_tree_runtime_v159.py','extract_attention_representation.py','attention_bag_worker_v157.py','attention_bag_runtime_v157.py']:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('attention_continuation_signature'):
            from attention_continuation_runtime_v162 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            for name in cfg['models'][key]['attention_continuation_signature']['code']:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('warm_bag_signature'):
            from warm_bag_runtime_v144 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            for name in ['warm_bag_runtime_v144.py','weighted_customer_objective_v144.py','refined_bag_objective_v129.py','warm_tail_search_v144.py']:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('bag_tuning_signature'):
            from bag_tuning_runtime_v95 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['bag_tuning_signature']
            names=['bag_tuning_runtime_v95.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                   'bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('bag_neighbor_signature'):
            from bag_neighbor_runtime_v98 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['bag_neighbor_signature']
            names=['bag_neighbor_runtime_v98.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                   'bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('refined_bag_signature'):
            from refined_bag_runtime_v129 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['refined_bag_signature']
            names=['refined_bag_runtime_v129.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('extension_bag_signature'):
            from extension_bag_runtime_v121 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['extension_bag_signature']
            names=['extension_bag_runtime_v121.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('advanced_bag_signature'):
            from advanced_bag_runtime_v107 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['advanced_bag_signature']
            names=['advanced_bag_runtime_v107.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('structural_bag_signature'):
            from structural_bag_runtime_v103 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['structural_bag_signature']
            names=['structural_bag_runtime_v103.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('bag_future_signature'):
            from bag_future_runtime_v99 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['bag_future_signature']
            names=['bag_future_runtime_v99.py','tempered_bag_objective_v95.py',
                   'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                   'bill_variant_search.py','probe_multiple_instance_v90.py',
                   sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('bag_variant_signature'):
            from bag_variant_runtime_v92 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            sig=cfg['models'][key]['bag_variant_signature']
            names=['bag_variant_runtime_v92.py','multiple_instance_objective_v90.py',
                   'bill_level_features_v89.py','bill_variant_search.py',
                   'probe_multiple_instance_v90.py',sig['input_module']+'.py']+list(sig['dependency_code'])
            for name in names:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('bag_level_signature'):
            from bag_full_runtime_v90 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            for name in ['bill_level_features_v89.py','multiple_instance_objective_v90.py','bag_full_runtime_v90.py']:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('bill_level_signature'):
            from bill_full_runtime_v89 import verify_component
            verify_component(cfg['models'][key],model,components[key])
            for name in ['bill_level_features_v89.py','bill_level_runtime_v89.py','bill_full_runtime_v89.py']:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if cfg['models'][key].get('pairwise_objective_signature'):
            from pairwise_model_runtime import validated_signature
            signature=validated_signature(cfg['models'][key])
            assert model['pairwise_objective_signature']==signature
            assert model['prediction_transform']==signature['prediction_transform']=='sigmoid_of_raw_margin'
            for name in ['pairwise_auc_objective.py','pairwise_model_runtime.py']:
                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()
        if 'peer_feature_signature' in cfg['models'][key]:
            assert cfg['models'][key]['peer_feature_signature']==read_json('outputs/v13_peer/feature_manifest.json')
        if 'peer_time_feature_signature' in cfg['models'][key]:
            assert cfg['models'][key]['peer_time_feature_signature']==read_json('outputs/v17_search/time_feature_manifest.json')
        if 'peer_consumption_feature_signature' in cfg['models'][key]:
            assert cfg['models'][key]['peer_consumption_feature_signature']==read_json('outputs/v20_peer_consumption/feature_manifest.json')
        if 'reading_continuity_feature_signature' in cfg['models'][key]:
            assert cfg['models'][key]['reading_continuity_feature_signature']==read_json('outputs/v21_reading_continuity/feature_manifest.json')
        if 'anomaly_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v28_anomaly_features'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['anomaly_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
            for name,sha in feature_manifest['models'].items():
                path=(feature_root/name).resolve()
                assert path.is_relative_to(feature_root.resolve())
                assert hashlib.sha256(path.read_bytes()).hexdigest()==sha
        if 'meter_graph_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v29_meter_graph'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['meter_graph_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
        if 'corrected_date_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v32_corrected_dates'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['corrected_date_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
        if 'billing_cadence_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v36_billing_cadence'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['billing_cadence_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
        if 'lifecycle_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v41_lifecycle_features'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['lifecycle_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
        if 'flat_reading_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v46_flat_reading_features'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['flat_reading_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
        if 'meter_reconciliation_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v50_meter_reconciliation'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['meter_reconciliation_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
        if 'persistent_usage_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v88_persistent_usage_features'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['persistent_usage_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
            assert hashlib.sha256((BASE/'persistent_usage_features_v88.py').read_bytes()).hexdigest()==feature_manifest['specification']['code_sha256']
        if cfg['models'][key].get('monthly_profile_feature_signature'):
            feature_manifest=read_json('outputs/v148_monthly_profiles/feature_manifest.json')
            assert cfg['models'][key]['monthly_profile_feature_signature']==feature_manifest
            assert hashlib.sha256((BASE/'monthly_profile_features_v148.py').read_bytes()).hexdigest()==feature_manifest['specification']['implementation_sha256']
            assert hashlib.sha256((BASE/'outputs/v148_monthly_profiles/features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
            assert manifest['code']['monthly_profile_features_v148.py']==feature_manifest['specification']['implementation_sha256']
        if 'window_client_feature_signature' in cfg['models'][key]:
            feature_root=BASE/'outputs/v102_window_client_features'
            feature_manifest=read_json(feature_root/'feature_manifest.json')
            assert cfg['models'][key]['window_client_feature_signature']==feature_manifest
            assert hashlib.sha256((feature_root/'features.pkl').read_bytes()).hexdigest()==feature_manifest['features_sha256']
            assert hashlib.sha256((BASE/'window_client_features_v102.py').read_bytes()).hexdigest()==feature_manifest['specification']['code_sha256']
            assert all(hashlib.sha256((BASE/p).read_bytes()).hexdigest()==h for p,h in feature_manifest['specification']['dependencies'].items())
    online=read_json('online_results.json')
    for row in online:
        assert hashlib.sha256((BASE/row['file']).read_bytes()).hexdigest()==row['sha256']
    best_online=read_json('best_online_submission.json')
    assert best_online['public_auc']==max(r['public_auc'] for r in online)
    assert best_online in online
    reported=[r for r in online if r['file']==latest['file'] and r['sha256']==latest['sha256']]
    result=dict(file=str(file),rows=len(sub),columns=sub.columns.tolist(),unique_clients=True,
                template_order_matches=True,all_test_clients_present=True,scores_finite_in_range=True,
                component_blend_recomputed=True,models_hash_checked=True,previous_submissions_unchanged=True,
                source_candidate=meta['source_candidate'],source_cv_mean_auc=meta['source_cv_mean_auc'],
                source_alternative_split_auc=meta['source_alternative_split_auc'],score_type=meta['score_type'],
                min_score=float(sub.target.min()),max_score=float(sub.target.max()),sha256=meta['sha256'],
                prepared_locally_not_uploaded=not bool(reported),known_online_records=len(online),
                known_online_public_auc=max(r['public_auc'] for r in reported) if reported else None,
                uploaded_by_agent=False)
    (out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
