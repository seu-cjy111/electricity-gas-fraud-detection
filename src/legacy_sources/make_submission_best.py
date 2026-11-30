# -*- coding: utf-8 -*-
"""用已验证的最佳本地配置生成独立提交文件，不自动上传。

复用数据、参数、特征及轮数一致的历史全量模型；新分支单独全量训练。
输出目录按候选配置编号确定，保留历史提交文件。
"""
from pathlib import Path
import gc
import hashlib
import json
import re
import shutil
import time
import numpy as np
import pandas as pd
import make_submission_v4 as data
from make_submission_v7 import full_features
from test_xgboost_route import xgb
from blend_methods_v12 import combine
from full_model_cache import find_model

BASE=Path(__file__).resolve().parent


def read_json(path):
    return json.loads((BASE/path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parameters(model,rounds):
    p=model['parameters'].copy()
    if model['kind']=='catboost':
        p['iterations']=rounds
    else:
        p['n_estimators']=rounds
    p.pop('early_stopping_rounds',None)
    return p


def main(source=None):
    started=time.time()
    if source is None:
        pointer=read_json('best_cv_config.json')
        source=pointer['source_candidate']
    assert re.fullmatch(r'v[0-9]+_candidate_config\.json',source)
    config=read_json(source)
    assert 'models' in config
    number=re.match(r'v([0-9]+)_',source).group(1)
    out=BASE/f'outputs/submission_v{number}'
    out.mkdir(parents=True,exist_ok=True)
    models={key:m for key,m in config['models'].items() if config['weights'][key]>0}
    assert all(re.fullmatch(r'[a-zA-Z0-9_]+',key) for key in models)
    assert not any(m.get('target_peer_encoder') for m in models.values()), '带标签编码的方案需要专用全量交叉拟合生成器'
    rounds_by_fold={key:[read_json(f'{m["folder"]}/fold_{i}_metrics.json')['best_iteration'] for i in range(1,6)] for key,m in models.items()}
    rounds={key:int(np.median(values)) for key,values in rounds_by_fold.items()}
    weights={key:config['weights'][key] for key in models}
    assert abs(sum(weights.values())-1)<1e-12
    old_meta=read_json('outputs/submission_v7/submission_metadata.json')
    old_config=old_meta['config']
    p=old_config['previous_config']
    old_specs=dict(lightgbm=dict(kind='lightgbm',parameters=p['lightgbm_parameters'],columns=p['lightgbm_columns'],categorical=p['categorical_columns']),
                   catboost=dict(kind='catboost',parameters=p['catboost_parameters'],columns=p['catboost_columns'],categorical=p['categorical_columns']),
                   xgboost=dict(kind='xgboost',parameters=old_config['xgboost_parameters'],columns=old_config['xgboost_columns'],categorical=old_config['categorical_columns']))
    old_paths=dict(lightgbm=BASE/'outputs/submission_v7/lightgbm_full_train.txt',
                   catboost=BASE/'outputs/submission_v7/catboost_full_train.cbm',
                   xgboost=BASE/'outputs/submission_v7/xgboost_full_train.ubj')
    inputs=['train/client_train.csv','train/invoice_train.csv','test/client_test.csv','test/invoice_test.csv','SampleSubmission.csv']
    versions=dict(pandas=pd.__version__,numpy=np.__version__,lightgbm=data.v2.lgb.__version__,
                  catboost=data.catboost.__version__,xgboost=xgb.__version__)
    code=['make_submission_best.py','make_submission_v7.py','submission_features_v7.py','baseline_v1.py',
          'validate_v2.py','validate_v3.py','iterate_v4.py','test_v5_cv.py','blend_methods_v12.py','meter_peer_features_v13.py',
          'full_model_cache.py','peer_time_features_v17.py']
    if any('_v20_peer_consumption_' in c for m in models.values() for c in m['columns']):
        code.append('peer_consumption_features_v20.py')
    if any('_v21_reading_continuity_' in c for m in models.values() for c in m['columns']):
        code.append('reading_continuity_features_v21.py')
    if any('_v28_anomaly_' in c for m in models.values() for c in m['columns']):
        code.append('anomaly_features_v28.py')
    if any('_v29_meter_graph_' in c for m in models.values() for c in m['columns']):
        code.append('meter_graph_features_v29.py')
    if any('_v32_corrected_date_' in c for m in models.values() for c in m['columns']):
        code.append('corrected_date_features_v32.py')
    if any('_v36_billing_cadence_' in c for m in models.values() for c in m['columns']):
        code.append('billing_cadence_features_v36.py')
    if any('_v41_lifecycle_' in c for m in models.values() for c in m['columns']):
        code.append('lifecycle_features_v41.py')
    if any('_v46_flat_reading_' in c for m in models.values() for c in m['columns']):
        code.append('flat_reading_features_v46.py')
    if any('_v50_meter_reconciliation_' in c for m in models.values() for c in m['columns']):
        code.append('meter_reconciliation_features_v50.py')
    if any('_v88_persistent_usage_' in c for m in models.values() for c in m['columns']):
        code.append('persistent_usage_features_v88.py')
    if any(m.get('bag_tuning_signature') for m in models.values()):
        code.extend(['bag_tuning_runtime_v95.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                     'bill_variant_search.py','probe_multiple_instance_v90.py'])
        from bag_tuning_runtime_v95 import validated as validate_tuning
        for spec in models.values():
            if spec.get('bag_tuning_signature'):
                sig=validate_tuning(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('bag_neighbor_signature') for m in models.values()):
        code.extend(['bag_neighbor_runtime_v98.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                     'bill_variant_search.py','probe_multiple_instance_v90.py'])
        from bag_neighbor_runtime_v98 import validated as validate_tuning
        for spec in models.values():
            if spec.get('bag_neighbor_signature'):
                sig=validate_tuning(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any('_v102_window_' in c for m in models.values() for c in m['columns']):
        code.extend(['window_client_features_v102.py','bill_window_records_v101.py','bill_window_features_v101.py','bill_neighbor_features_v98.py'])
    if any(m.get('refined_bag_signature') for m in models.values()):
        from refined_bag_runtime_v129 import validated as validate_structural
        code.extend(['refined_bag_runtime_v129.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py'])
        for spec in models.values():
            if spec.get('refined_bag_signature'):
                sig=validate_structural(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('extension_bag_signature') for m in models.values()):
        from extension_bag_runtime_v121 import validated as validate_structural
        code.extend(['extension_bag_runtime_v121.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py'])
        for spec in models.values():
            if spec.get('extension_bag_signature'):
                sig=validate_structural(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('advanced_bag_signature') for m in models.values()):
        from advanced_bag_runtime_v107 import validated as validate_structural
        code.extend(['advanced_bag_runtime_v107.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py'])
        for spec in models.values():
            if spec.get('advanced_bag_signature'):
                sig=validate_structural(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('structural_bag_signature') for m in models.values()):
        from structural_bag_runtime_v103 import validated as validate_structural
        code.extend(['structural_bag_runtime_v103.py','structural_bag_objectives_v103.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py'])
        for spec in models.values():
            if spec.get('structural_bag_signature'):
                sig=validate_structural(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('bag_future_signature') for m in models.values()):
        code.extend(['bag_future_runtime_v99.py','tempered_bag_objective_v95.py',
                     'multiple_instance_objective_v90.py','bill_level_features_v89.py',
                     'bill_variant_search.py','probe_multiple_instance_v90.py'])
        from bag_future_runtime_v99 import validated as validate_tuning
        for spec in models.values():
            if spec.get('bag_future_signature'):
                sig=validate_tuning(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('bag_variant_signature') for m in models.values()):
        code.extend(['bag_variant_runtime_v92.py','multiple_instance_objective_v90.py',
                     'bill_level_features_v89.py','bill_variant_search.py','probe_multiple_instance_v90.py'])
        from bag_variant_runtime_v92 import validated as validate_variant
        for spec in models.values():
            if spec.get('bag_variant_signature'):
                sig=validate_variant(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('bag_level_signature') for m in models.values()):
        code.extend(['bill_level_features_v89.py','multiple_instance_objective_v90.py','bag_full_runtime_v90.py'])
        from bag_full_runtime_v90 import validated as validate_bag
        for spec in models.values():
            if spec.get('bag_level_signature'):
                validate_bag(spec)
    if any(m.get('bill_level_signature') for m in models.values()):
        code.extend(['bill_level_features_v89.py','bill_level_runtime_v89.py','bill_full_runtime_v89.py'])
        from bill_full_runtime_v89 import validated as validate_bill
        for spec in models.values():
            if spec.get('bill_level_signature'):
                validate_bill(spec)
    if any(m.get('pairwise_objective_signature') for m in models.values()):
        from pairwise_model_runtime import validated_signature
        for spec in models.values():
            validated_signature(spec)
        code += ['pairwise_auc_objective.py','pairwise_model_runtime.py']
    if any(m.get('warm_bag_signature') for m in models.values()):
        from warm_bag_runtime_v144 import validate as validate_warm
        for spec in models.values():
            if spec.get('warm_bag_signature'):validate_warm(spec)
        code.extend(['warm_bag_runtime_v144.py','weighted_customer_objective_v144.py','refined_bag_objective_v129.py','warm_tail_search_v144.py'])
    if any(m.get('monthly_profile_feature_signature') for m in models.values()):
        code.append('monthly_profile_features_v148.py')
    code.append('full_prediction_cache_v150.py')
    if any(m.get('seasonal_bag_signature') for m in models.values()):
        from seasonal_bag_runtime_v152 import validated as validate_seasonal
        code.append('seasonal_bag_runtime_v152.py')
        for spec in models.values():
            if spec.get('seasonal_bag_signature'):
                sig=validate_seasonal(spec)
                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))
    if any(m.get('attention_bag_signature') for m in models.values()):
        from attention_bag_runtime_v157 import validate as validate_attention
        code.append('attention_bag_runtime_v157.py')
        for spec in models.values():
            if spec.get('attention_bag_signature'):
                sig=validate_attention(spec)
                code.extend(list(sig['dependency_code']))
    if any(m.get('neural_embedding_feature_signature') for m in models.values()):
        from embedding_tree_runtime_v159 import validate as validate_embedding
        code.extend(['embedding_tree_runtime_v159.py','extract_attention_representation.py','attention_bag_worker_v157.py','attention_bag_runtime_v157.py'])
        for spec in models.values():
            if spec.get('neural_embedding_feature_signature'):validate_embedding(spec)
    if any(m.get('attention_continuation_signature') for m in models.values()):
        from attention_continuation_runtime_v162 import validate as validate_continuation
        for spec in models.values():
            if spec.get('attention_continuation_signature'):code.extend(list(validate_continuation(spec)['code']))
    manifest=dict(source_candidate=source,source_sha256=digest(BASE/source),config=config,rounds=rounds,
                  rounds_by_fold=rounds_by_fold,selection='median_of_five_cv_best_iterations',versions=versions,
                  inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in inputs},
                  code={f:digest(BASE/f) for f in code})
    guard=out/'training_manifest.json'
    if guard.exists():
        assert read_json(guard)==manifest,'输入或配置已改变，请使用新的输出目录'
    else:
        guard.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    old_manifest=read_json('outputs/submission_v7/training_manifest.json')
    can_reuse_inputs=(old_manifest['inputs']==manifest['inputs'] and old_manifest['versions']==versions
                      and all(digest(BASE/path)==value for path,value in old_manifest['code'].items()))
    print(f'准备最佳候选 {source}，{len(models)} 个有效模型，训练轮数：{rounds}',flush=True)
    train,y=full_features('train')
    test,_=full_features('test')
    if any('_v13_peer_' in c for m in models.values() for c in m['columns']):
        from meter_peer_features_v13 import additions
        features=additions()
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v20_peer_consumption_' in c for m in models.values() for c in m['columns']):
        from peer_consumption_features_v20 import additions
        features=additions()
        for spec in models.values():
            if 'peer_consumption_feature_signature' in spec:
                assert spec['peer_consumption_feature_signature']==read_json('outputs/v20_peer_consumption/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v17_peer_time_' in c for m in models.values() for c in m['columns']):
        from peer_time_features_v17 import additions
        features=additions()
        for spec in models.values():
            if 'peer_time_feature_signature' in spec:
                assert spec['peer_time_feature_signature']==read_json('outputs/v17_search/time_feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v21_reading_continuity_' in c for m in models.values() for c in m['columns']):
        from reading_continuity_features_v21 import additions
        features=additions()
        for spec in models.values():
            if 'reading_continuity_feature_signature' in spec:
                assert spec['reading_continuity_feature_signature']==read_json('outputs/v21_reading_continuity/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v28_anomaly_' in c for m in models.values() for c in m['columns']):
        from anomaly_features_v28 import additions
        features=additions()
        for spec in models.values():
            if 'anomaly_feature_signature' in spec:
                assert spec['anomaly_feature_signature']==read_json('outputs/v28_anomaly_features/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v29_meter_graph_' in c for m in models.values() for c in m['columns']):
        from meter_graph_features_v29 import additions
        features=additions()
        for spec in models.values():
            if 'meter_graph_feature_signature' in spec:
                assert spec['meter_graph_feature_signature']==read_json('outputs/v29_meter_graph/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v32_corrected_date_' in c for m in models.values() for c in m['columns']):
        from corrected_date_features_v32 import additions
        features=additions()
        for spec in models.values():
            if 'corrected_date_feature_signature' in spec:
                assert spec['corrected_date_feature_signature']==read_json('outputs/v32_corrected_dates/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v36_billing_cadence_' in c for m in models.values() for c in m['columns']):
        from billing_cadence_features_v36 import additions
        features=additions()
        for spec in models.values():
            if 'billing_cadence_feature_signature' in spec:
                assert spec['billing_cadence_feature_signature']==read_json('outputs/v36_billing_cadence/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v41_lifecycle_' in c for m in models.values() for c in m['columns']):
        from lifecycle_features_v41 import additions
        features=additions()
        for spec in models.values():
            if 'lifecycle_feature_signature' in spec:
                assert spec['lifecycle_feature_signature']==read_json('outputs/v41_lifecycle_features/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v46_flat_reading_' in c for m in models.values() for c in m['columns']):
        from flat_reading_features_v46 import additions
        features=additions()
        for spec in models.values():
            if 'flat_reading_feature_signature' in spec:
                assert spec['flat_reading_feature_signature']==read_json('outputs/v46_flat_reading_features/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v50_meter_reconciliation_' in c for m in models.values() for c in m['columns']):
        from meter_reconciliation_features_v50 import additions
        features=additions()
        for spec in models.values():
            if 'meter_reconciliation_feature_signature' in spec:
                assert spec['meter_reconciliation_feature_signature']==read_json('outputs/v50_meter_reconciliation/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v88_persistent_usage_' in c for m in models.values() for c in m['columns']):
        from persistent_usage_features_v88 import additions
        features=additions()
        for spec in models.values():
            if 'persistent_usage_feature_signature' in spec:
                assert spec['persistent_usage_feature_signature']==read_json('outputs/v88_persistent_usage_features/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v102_window_' in c for m in models.values() for c in m['columns']):
        from window_client_features_v102 import additions
        features=additions()
        for spec in models.values():
            if 'window_client_feature_signature' in spec:
                assert spec['window_client_feature_signature']==read_json('outputs/v102_window_client_features/feature_manifest.json')
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    if any('_v10_time_' in c for m in models.values() for c in m['columns']):
        from energy_time_features_v10 import additions
        train=train.join(additions('train'),validate='one_to_one')
        test=test.join(additions('test'),validate='one_to_one')
    if any('_v11_composition_' in c for m in models.values() for c in m['columns']):
        from composition_features_v11 import additions
        train=train.join(additions('train'),validate='one_to_one')
        test=test.join(additions('test'),validate='one_to_one')
    if any(m.get('monthly_profile_feature_signature') for m in models.values()):
        from monthly_profile_features_v148 import additions
        features=additions()
        signature=read_json('outputs/v148_monthly_profiles/feature_manifest.json')
        for spec in models.values():
            if spec.get('monthly_profile_feature_signature'):assert spec['monthly_profile_feature_signature']==signature
        assert not set(features)&set(train)
        train=train.join(features,validate='one_to_one')
        test=test.join(features,validate='one_to_one')
    assert train.index.is_unique and test.index.is_unique and len(train)==135493 and len(test)==58069
    assert not set(train.index)&set(test.index) and 'target' not in train and 'target' not in test
    predictions=pd.DataFrame(index=test.index)
    metadata_models={}
    schemas={}
    for key,spec in models.items():
        from full_prediction_cache_v150 import reuse as reuse_predictions
        previous=reuse_predictions(spec,rounds[key],weights[key],out,manifest['inputs'],versions,test.index)
        if previous is not None:
            pred,entry,schema=previous
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]=schema
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key}: reused verified full model and forecasts',flush=True)
            continue
        if spec.get('seasonal_bag_signature'):
            from seasonal_bag_runtime_v152 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key}: seasonal invoice forecasts completed',flush=True)
            continue
        if spec.get('attention_bag_signature'):
            from attention_bag_runtime_v157 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key}: customer attention forecasts completed',flush=True)
            continue
        if spec.get('neural_embedding_feature_signature'):
            from embedding_tree_runtime_v159 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train,test)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key}: frozen neural representation tree completed',flush=True)
            continue
        if spec.get('attention_continuation_signature'):
            from attention_continuation_runtime_v162 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key}: lower-LR attention continuation completed',flush=True)
            continue
        if spec.get('warm_bag_signature'):
            from warm_bag_runtime_v144 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} completed: {len(pred):,} customers',flush=True)
            continue
        if spec.get('refined_bag_signature'):
            from refined_bag_runtime_v129 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} structural customer model completed: {len(pred):,} customers',flush=True)
            continue
        if spec.get('extension_bag_signature'):
            from extension_bag_runtime_v121 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} structural customer model completed: {len(pred):,} customers',flush=True)
            continue
        if spec.get('advanced_bag_signature'):
            from advanced_bag_runtime_v107 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} structural customer model completed: {len(pred):,} customers',flush=True)
            continue
        if spec.get('structural_bag_signature'):
            from structural_bag_runtime_v103 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} structural customer model completed: {len(pred):,} customers',flush=True)
            continue
        if spec.get('bag_future_signature'):
            from bag_future_runtime_v99 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,
                                 y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} 联合输入或温度分组模型完成：{len(pred):,} 位测试客户',flush=True)
            continue
        if spec.get('bag_neighbor_signature'):
            from bag_neighbor_runtime_v98 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,
                                 y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} 联合输入或温度分组模型完成：{len(pred):,} 位测试客户',flush=True)
            continue
        if spec.get('bag_tuning_signature'):
            from bag_tuning_runtime_v95 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,
                                 y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} 联合输入或温度分组模型完成：{len(pred):,} 位测试客户',flush=True)
            continue
        if spec.get('bag_variant_signature'):
            from bag_variant_runtime_v92 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,
                                 y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} 新账单输入汇总完成：{len(pred):,} 位测试客户',flush=True)
            continue
        if spec.get('bag_level_signature'):
            from bag_full_runtime_v90 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,
                                 y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} 客户分组汇总完成：{len(pred):,} 位测试客户',flush=True)
            continue
        if spec.get('bill_level_signature'):
            from bill_full_runtime_v89 import component
            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,
                                 y,train.index,test.index)
            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
            predictions[key]=pred
            metadata_models[key]=entry
            schemas[key]={}
            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
            print(f'{key} 账单汇总完成：{len(pred):,} 位测试客户',flush=True)
            continue
        kind=spec['kind']
        columns,cats=spec['columns'],spec['categorical']
        xf,xt=train[columns].copy(),test[columns].copy()
        schemas[key]={}
        for col in cats:
            if kind in ['catboost','xgboost']:
                xf[col]=xf[col].fillna(-999).astype('int64').astype(str)
                xt[col]=xt[col].fillna(-999).astype('int64').astype(str)
            if kind!='catboost':
                categories=sorted(xf[col].dropna().unique().tolist())
                schemas[key][col]=categories
                xf[col]=pd.Categorical(xf[col],categories=categories)
                xt[col]=pd.Categorical(xt[col],categories=categories)
        extension=dict(lightgbm='txt',catboost='cbm',xgboost='ubj')[kind]
        model_path=out/f'{key}.{extension}'
        reuse_path=out/f'{key}_reuse_source.json'
        cached=read_json(reuse_path) if reuse_path.exists() else None
        if not model_path.exists():
            cached=find_model(spec,rounds[key],manifest['inputs'],versions,exclude=out)
            if cached is not None:
                shutil.copyfile(cached['path'],model_path)
                reuse_path.write_text(json.dumps(cached,indent=2),encoding='utf-8')
                print(f'复用已确认的历史全量模型：{key}',flush=True)
        reusable=old_specs[kind]
        reuse=(can_reuse_inputs and columns==reusable['columns'] and cats==reusable['categorical']
               and parameters(spec,rounds[key])==parameters(reusable,old_meta['full_train_rounds'][kind]))
        if not model_path.exists() and reuse:
            assert digest(old_paths[kind])==old_meta['models'][kind]
            shutil.copyfile(old_paths[kind],model_path)
            print(f'复用第七版全量模型：{key}',flush=True)
        elif not model_path.exists():
            print(f'全量训练 {key}：{len(columns)} 个特征，{rounds[key]} 轮',flush=True)
        if kind=='lightgbm':
            from pairwise_model_runtime import training_parameters,validated_signature,predict_pairwise
            pairwise_signature=validated_signature(spec)
            if model_path.exists():
                model=data.v2.lgb.Booster(model_file=str(model_path))
            else:
                fitted=data.v2.lgb.LGBMClassifier(**training_parameters(spec,parameters(spec,rounds[key])))
                fitted.fit(xf,y)
                model=fitted.booster_
                model.save_model(str(model_path))
                del fitted
            assert model.current_iteration()==rounds[key] and model.num_feature()==len(columns)
            pred=predict_pairwise(model,xt,spec) if pairwise_signature is not None else model.predict(xt)
        elif kind=='catboost':
            if model_path.exists():
                model=data.catboost.CatBoostClassifier().load_model(str(model_path))
            else:
                model=data.catboost.CatBoostClassifier(**parameters(spec,rounds[key]))
                model.fit(data.catboost.Pool(xf,y,cat_features=cats),verbose=300)
                model.save_model(str(model_path))
            assert model.tree_count_==rounds[key] and model.feature_names_==columns
            pred=model.predict_proba(data.catboost.Pool(xt,cat_features=cats))[:,1]
        else:
            if model_path.exists():
                model=xgb.XGBClassifier(enable_categorical=True,n_jobs=8)
                model.load_model(str(model_path))
            else:
                model=xgb.XGBClassifier(**parameters(spec,rounds[key]))
                model.fit(xf,y,verbose=False)
                model.save_model(str(model_path))
            assert model.get_booster().num_boosted_rounds()==rounds[key]
            pred=model.predict_proba(xt)[:,1]
        assert np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()
        predictions[key]=pred.astype('float64')
        metadata_models[key]=dict(kind=kind,columns=len(columns),rounds=rounds[key],weight=weights[key],
                                  path=str(model_path),sha256=digest(model_path),
                                  reused_from_v7=bool(reuse and (cached is None or Path(cached['source_metadata']).parent.name=='submission_v7')),
                                  reuse_source=cached)
        if spec.get('pairwise_objective_signature'):
            metadata_models[key]['pairwise_objective_signature']=spec['pairwise_objective_signature']
            metadata_models[key]['prediction_transform']='sigmoid_of_raw_margin'
        predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)
        print(f'{key} 预测完成：{len(pred):,} 位测试客户',flush=True)
        del model,xf,xt
        gc.collect()
    keys=list(models)
    method=config.get('blend_method','probability')
    final=combine(predictions[keys].to_numpy(),[weights[k] for k in keys],method)
    sample=pd.read_csv(BASE/'SampleSubmission.csv')
    assert sample.columns.tolist()==['client_id','target'] and sample.client_id.is_unique
    assert set(sample.client_id)==set(test.index)
    sample['target']=sample.client_id.map(pd.Series(final,index=test.index))
    assert len(sample)==58069 and sample.target.notna().all() and np.isfinite(sample.target).all() and sample.target.between(0,1).all()
    output=out/f'submission_v{number}.csv'
    temporary=out/f'submission_v{number}.tmp.csv'
    sample.to_csv(temporary,index=False)
    back=pd.read_csv(temporary,float_precision='round_trip')
    assert back.client_id.equals(sample.client_id) and np.array_equal(back.target.to_numpy(),sample.target.to_numpy())
    temporary.replace(output)
    for old in read_json('online_results.json'):
        assert digest(BASE/old['file'])==old['sha256']
    metadata=dict(source_candidate=source,config=config,source_cv_mean_auc=config['cv']['mean_auc'],
                  source_alternative_split_auc=config['fresh_split']['selected_auc'],models=metadata_models,
                  weights=weights,blend_method=method,score_type='risk_rank_score' if method=='rank' else 'model_score',
                  train_clients=len(train),test_clients=len(test),output=str(output),sha256=digest(output),
                  versions=versions,elapsed_seconds=round(time.time()-started,1),uploaded=False,
                  note='独立新文件，历史提交文件保留。仅生成，未上传。源AUC是历史本地验证结果，不是本提交的线上得分。')
    (out/'submission_metadata.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    (out/'categorical_schema.json').write_text(json.dumps(schemas,indent=2),encoding='utf-8')
    online=read_json('online_results.json')
    best_online=max(online,key=lambda r:r['public_auc'])
    (BASE/'best_online_submission.json').write_text(json.dumps(best_online,ensure_ascii=False,indent=2),encoding='utf-8')
    (BASE/'latest_submission.json').write_text(json.dumps(dict(version=config['version'],file=output.relative_to(BASE).as_posix(),
         sha256=metadata['sha256'],source_cv_mean_auc=metadata['source_cv_mean_auc'],status='prepared_locally'),indent=2),encoding='utf-8')
    print(f'完成：{output}，{len(sample):,} 行，未上传',flush=True)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',help='Explicit validated candidate; global local-best pointer remains unchanged')
    args=parser.parse_args()
    main(args.source)
