# -*- coding: utf-8 -*-
"""按数据、特征、参数、训练轮数和软件版本匹配已完成的全量模型。"""
from pathlib import Path
import hashlib
import json

BASE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def effective(spec,rounds):
    p=spec['parameters'].copy()
    p['iterations' if spec['kind']=='catboost' else 'n_estimators']=int(rounds)
    p.pop('early_stopping_rounds',None)
    return p


def find_model(spec,rounds,inputs,versions,exclude=None):
    paths=sorted((BASE/'outputs').glob('submission_v*/submission_metadata.json'),key=lambda p:p.stat().st_mtime_ns,reverse=True)
    feature_files=['baseline_v1.py','validate_v2.py','validate_v3.py','iterate_v4.py','test_v5_cv.py',
                   'make_submission_v7.py','submission_features_v7.py']
    for marker,filename in [('_v13_peer_','meter_peer_features_v13.py'),('_v17_peer_time_','peer_time_features_v17.py'),
                            ('_v20_peer_consumption_','peer_consumption_features_v20.py'),
                            ('_v21_reading_continuity_','reading_continuity_features_v21.py'),
                            ('_v28_anomaly_','anomaly_features_v28.py'),
                            ('_v29_meter_graph_','meter_graph_features_v29.py'),
                            ('_v32_corrected_date_','corrected_date_features_v32.py'),
                            ('_v36_billing_cadence_','billing_cadence_features_v36.py'),
                            ('_v41_lifecycle_','lifecycle_features_v41.py'),
                            ('_v46_flat_reading_','flat_reading_features_v46.py'),
                            ('_v50_meter_reconciliation_','meter_reconciliation_features_v50.py'),
                            ('_v88_persistent_usage_','persistent_usage_features_v88.py'),
                            ('_v102_window_','window_client_features_v102.py'),
                            ('_v148_monthly_','monthly_profile_features_v148.py'),
                            ('_v10_time_','energy_time_features_v10.py'),('_v11_composition_','composition_features_v11.py')]:
        if any(marker in c for c in spec['columns']):
            feature_files.append(filename)
    if spec.get('bill_level_signature'):
        feature_files.extend(['bill_level_features_v89.py','bill_level_runtime_v89.py','bill_full_runtime_v89.py'])
    if spec.get('bag_level_signature'):
        feature_files.extend(['bill_level_features_v89.py','multiple_instance_objective_v90.py','bag_full_runtime_v90.py'])
    if spec.get('bag_variant_signature'):
        sig=spec['bag_variant_signature']
        feature_files.extend(['bag_variant_runtime_v92.py','multiple_instance_objective_v90.py',
                              'bill_level_features_v89.py','bill_variant_search.py',
                              'probe_multiple_instance_v90.py',sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('bag_tuning_signature'):
        sig=spec['bag_tuning_signature']
        feature_files.extend(['bag_tuning_runtime_v95.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                              'bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('bag_neighbor_signature'):
        sig=spec['bag_neighbor_signature']
        feature_files.extend(['bag_neighbor_runtime_v98.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                              'bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('window_client_feature_signature'):
        feature_files.extend(['window_client_features_v102.py','bill_window_records_v101.py','bill_window_features_v101.py','bill_neighbor_features_v98.py'])
    if spec.get('refined_bag_signature'):
        sig=spec['refined_bag_signature']
        feature_files.extend(['refined_bag_runtime_v129.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('seasonal_bag_signature'):
        sig=spec['seasonal_bag_signature']
        feature_files.extend(['seasonal_bag_runtime_v152.py',sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('attention_bag_signature'):
        feature_files.extend(['attention_bag_runtime_v157.py']+list(spec['attention_bag_signature']['dependency_code']))
    if spec.get('neural_embedding_feature_signature'):
        feature_files.extend(['embedding_tree_runtime_v159.py','extract_attention_representation.py','attention_bag_worker_v157.py','attention_bag_runtime_v157.py'])
    if spec.get('attention_continuation_signature'):
        feature_files.extend(list(spec['attention_continuation_signature']['code']))
    if spec.get('warm_bag_signature'):
        sig=spec['warm_bag_signature']
        feature_files.extend(['warm_bag_runtime_v144.py','weighted_customer_objective_v144.py','refined_bag_objective_v129.py','warm_tail_search_v144.py',sig['input_module']+'.py'])
        feature_files.extend(list(sig['prefix_specification']['extension_bag_signature']['dependency_code']))
    if spec.get('extension_bag_signature'):
        sig=spec['extension_bag_signature']
        feature_files.extend(['extension_bag_runtime_v121.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('advanced_bag_signature'):
        sig=spec['advanced_bag_signature']
        feature_files.extend(['advanced_bag_runtime_v107.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('structural_bag_signature'):
        sig=spec['structural_bag_signature']
        feature_files.extend(['structural_bag_runtime_v103.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    if spec.get('bag_future_signature'):
        sig=spec['bag_future_signature']
        feature_files.extend(['bag_future_runtime_v99.py','tempered_bag_objective_v95.py',
                              'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                              'bill_variant_search.py','probe_multiple_instance_v90.py',
                              sig['input_module']+'.py']+list(sig['dependency_code']))
    for path in paths:
        if exclude is not None and path.parent.resolve()==Path(exclude).resolve():
            continue
        manifest_path=path.parent/'training_manifest.json'
        if not manifest_path.exists():
            continue
        meta=json.loads(path.read_text(encoding='utf-8'))
        manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('inputs')!=inputs or manifest.get('versions')!=versions:
            continue
        recorded=manifest.get('code',{})
        if any(f in recorded and recorded[f]!=sha(BASE/f) for f in feature_files):
            continue
        if spec.get('pairwise_objective_signature') and any(
                recorded.get(f)!=sha(BASE/f) for f in ['pairwise_auc_objective.py','pairwise_model_runtime.py']):
            continue
        cfg=meta.get('config',{})
        candidates=[]
        if 'models' in cfg:
            for key,m in cfg['models'].items():
                entry=meta.get('models',{}).get(key)
                if isinstance(entry,dict):
                    candidates.append((key,m,entry['rounds'],Path(entry['path']),entry['sha256']))
        elif cfg.get('version')=='v7_xgboost_ensemble_candidate':
            p=cfg['previous_config']
            for kind in ['lightgbm','catboost','xgboost']:
                source=cfg if kind=='xgboost' else p
                m=dict(kind=kind,columns=source[f'{kind}_columns'],parameters=source[f'{kind}_parameters'],categorical=source['categorical_columns'])
                extension=dict(lightgbm='txt',catboost='cbm',xgboost='ubj')[kind]
                candidates.append((kind,m,meta['full_train_rounds'][kind],path.parent/f'{kind}_full_train.{extension}',meta['models'][kind]))
        for key,m,count,model_path,digest in candidates:
            if (m['kind']!=spec['kind'] or m['columns']!=spec['columns'] or m['categorical']!=spec['categorical']
                    or effective(m,count)!=effective(spec,rounds)):
                continue
            if any(m.get(field)!=spec.get(field) for field in ['peer_feature_signature','peer_time_feature_signature',
                                                              'peer_consumption_feature_signature','reading_continuity_feature_signature',
                                                              'anomaly_feature_signature','meter_graph_feature_signature',
                                                              'corrected_date_feature_signature','billing_cadence_feature_signature','lifecycle_feature_signature','flat_reading_feature_signature','meter_reconciliation_feature_signature','persistent_usage_feature_signature','target_peer_encoder','pairwise_objective_signature','bill_level_signature','bag_level_signature','bag_variant_signature','bag_tuning_signature','bag_neighbor_signature','bag_future_signature','structural_bag_signature','advanced_bag_signature','extension_bag_signature','refined_bag_signature','window_client_feature_signature','monthly_profile_feature_signature','warm_bag_signature','seasonal_bag_signature','attention_bag_signature','neural_embedding_feature_signature','attention_continuation_signature']):
                continue
            model_path=model_path.resolve()
            if not model_path.is_relative_to(BASE) or not model_path.exists() or sha(model_path)!=digest:
                continue
            return dict(path=str(model_path),sha256=digest,source_metadata=str(path),source_model_key=key,
                        source_manifest_sha256=sha(manifest_path))
    return None
