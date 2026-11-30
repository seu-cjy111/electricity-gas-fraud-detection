# -*- coding: utf-8 -*-
"""Spyder F5：用第七版方案全量训练并导出提交文件，不自动上传。

使用已选择的参数、特征和融合比例。训练轮数取每个模型五折最佳轮数的中位数。
输出：outputs/submission_v7/submission_v7.csv；保留第四版文件。
"""
from pathlib import Path
import gc
import hashlib
import json
import time
import numpy as np
import pandas as pd
import make_submission_v4 as data
import test_v5_cv as v5
from test_xgboost_route import xgb
from submission_features_v7 import distribution_features

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs/submission_v7'


def read_json(path):
    return json.loads((BASE / path).read_text(encoding='utf-8'))


def full_features(split):
    frame, y, _ = data.features(split)
    frame = frame.join(v5.additions(split), validate='one_to_one')
    frame = frame.join(distribution_features(split), validate='one_to_one')
    assert frame.index.is_unique and 'target' not in frame
    return frame, y


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    config = read_json('v7_candidate_config.json')
    current = read_json('best_cv_config.json')
    assert current['source_candidate'] == 'v7_candidate_config.json', '最佳方案已更新，请另建对应提交脚本'
    assert config['version'] == 'v7_xgboost_ensemble_candidate'
    primary = config['previous_config']
    lgb_cols, cat_cols = primary['lightgbm_columns'], primary['catboost_columns']
    xgb_cols, cats = config['xgboost_columns'], config['categorical_columns']
    assert len(lgb_cols) == len(xgb_cols) == 513 and len(cat_cols) == 491 and len(cats) == 7
    rounds_by_fold = {name: [read_json(f'outputs/{folder}/fold_{i}_metrics.json')['best_iteration']
                             for i in range(1, 6)]
                      for name, folder in [('lightgbm', 'v6_iteration/add_distributions'),
                                           ('catboost', 'v6_iteration/catboost_v5'),
                                           ('xgboost', 'xgboost_route/depth6')]}
    rounds = {name: int(np.median(values)) for name, values in rounds_by_fold.items()}
    xweight = config['weights']['xgboost']
    weights = dict(lightgbm=config['weights']['v6'] * primary['weights']['lightgbm'],
                   catboost=config['weights']['v6'] * primary['weights']['catboost'], xgboost=xweight)
    assert abs(sum(weights.values()) - 1) < 1e-12
    source_files = ['make_submission_v7.py', 'submission_features_v7.py', 'make_submission_v4.py',
                    'baseline_v1.py', 'validate_v2.py', 'validate_v3.py', 'iterate_v4.py',
                    'test_v5_cv.py', 'test_xgboost_route.py']
    inputs = ['train/client_train.csv', 'train/invoice_train.csv', 'test/client_test.csv',
              'test/invoice_test.csv', 'SampleSubmission.csv']
    versions = dict(pandas=pd.__version__, numpy=np.__version__, lightgbm=data.v2.lgb.__version__,
                    catboost=data.catboost.__version__, xgboost=xgb.__version__)
    manifest = dict(config=config, rounds=rounds, rounds_by_fold=rounds_by_fold,
                    iteration_selection='median_of_five_cv_best_iterations', weights=weights,
                    code={p: hashlib.sha256((BASE / p).read_bytes()).hexdigest() for p in source_files},
                    inputs={p: dict(size=(BASE/p).stat().st_size, mtime_ns=(BASE/p).stat().st_mtime_ns) for p in inputs},
                    versions=versions)
    mp = OUT / 'training_manifest.json'
    if mp.exists():
        assert read_json('outputs/submission_v7/training_manifest.json') == manifest, '输入、代码或配置变更，请使用新的输出目录'
    else:
        mp.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'全量训练轮数：{rounds}；融合比例：{weights}', flush=True)
    train, y = full_features('train')
    test, _ = full_features('test')
    assert len(train) == 135493 and len(test) == 58069
    assert not set(train.index) & set(test.index)
    assert train.columns.tolist() == test.columns.tolist()
    components = pd.DataFrame(index=test.index)
    category_manifest = {}

    for kind, columns in [('lightgbm', lgb_cols), ('catboost', cat_cols), ('xgboost', xgb_cols)]:
        print(f'\n训练/读取 {kind}，{len(columns)} 个特征，{rounds[kind]} 轮', flush=True)
        xf, xt = train[columns].copy(), test[columns].copy()
        if kind == 'catboost':
            for col in cats:
                xf[col] = xf[col].fillna(-999).astype('int64').astype(str)
                xt[col] = xt[col].fillna(-999).astype('int64').astype(str)
        else:
            category_manifest[kind] = {}
            for col in cats:
                if kind == 'xgboost':
                    xf[col] = xf[col].fillna(-999).astype('int64').astype(str)
                    xt[col] = xt[col].fillna(-999).astype('int64').astype(str)
                categories = sorted(xf[col].dropna().unique().tolist())
                category_manifest[kind][col] = categories
                xf[col] = pd.Categorical(xf[col], categories=categories)
                xt[col] = pd.Categorical(xt[col], categories=categories)
        if kind == 'lightgbm':
            path = OUT / 'lightgbm_full_train.txt'
            if path.exists():
                model = data.v2.lgb.Booster(model_file=str(path))
            else:
                fitted = data.v2.lgb.LGBMClassifier(n_estimators=rounds[kind], **primary['lightgbm_parameters'])
                fitted.fit(xf, y, callbacks=[data.v2.lgb.log_evaluation(200)])
                model = fitted.booster_
                temporary = OUT / 'lightgbm_full_train.tmp.txt'
                model.save_model(str(temporary))
                temporary.replace(path)
                del fitted
            assert model.num_feature() == len(columns)
            pred = model.predict(xt)
        elif kind == 'catboost':
            path = OUT / 'catboost_full_train.cbm'
            if path.exists():
                model = data.catboost.CatBoostClassifier().load_model(str(path))
            else:
                params = primary['catboost_parameters'] | dict(iterations=rounds[kind])
                model = data.catboost.CatBoostClassifier(**params)
                model.fit(data.catboost.Pool(xf, y, cat_features=cats), verbose=300)
                temporary = OUT / 'catboost_full_train.tmp.cbm'
                model.save_model(str(temporary))
                temporary.replace(path)
            assert model.tree_count_ == rounds[kind]
            pred = model.predict_proba(data.catboost.Pool(xt, cat_features=cats))[:, 1]
        else:
            path = OUT / 'xgboost_full_train.ubj'
            if path.exists():
                model = xgb.XGBClassifier(enable_categorical=True, n_jobs=8)
                model.load_model(str(path))
            else:
                params = config['xgboost_parameters'].copy()
                params.pop('early_stopping_rounds')
                params['n_estimators'] = rounds[kind]
                model = xgb.XGBClassifier(**params)
                model.fit(xf, y, verbose=False)
                temporary = OUT / 'xgboost_full_train.tmp.ubj'
                model.save_model(str(temporary))
                temporary.replace(path)
            assert model.get_booster().num_boosted_rounds() == rounds[kind]
            pred = model.predict_proba(xt)[:, 1]
        assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
        components[f'{kind}_prediction'] = pred
        components.reset_index().to_csv(OUT / 'component_predictions.csv', index=False)
        print(f'{kind} 已完成，测试客户预测 {len(pred):,} 条', flush=True)
        del xf, xt, model
        gc.collect()

    final = sum(weights[name] * components[f'{name}_prediction'] for name in weights)
    template = pd.read_csv(BASE / 'SampleSubmission.csv')
    assert template.columns.tolist() == ['client_id', 'target']
    assert template.client_id.is_unique and set(template.client_id) == set(test.index)
    submission = template.copy()
    submission['target'] = submission.client_id.map(final)
    assert len(submission) == 58069 and submission.target.notna().all()
    assert np.isfinite(submission.target).all() and submission.target.between(0, 1).all()
    output = OUT / 'submission_v7.csv'
    temporary = OUT / 'submission_v7.tmp.csv'
    submission.to_csv(temporary, index=False)
    reread = pd.read_csv(temporary)
    assert reread.client_id.equals(template.client_id)
    assert reread.columns.tolist() == ['client_id', 'target'] and reread.target.between(0, 1).all()
    temporary.replace(output)
    for old in read_json('online_results.json'):
        assert hashlib.sha256((BASE / old['file']).read_bytes()).hexdigest() == old['sha256']
    (OUT / 'categorical_schema.json').write_text(json.dumps(category_manifest, indent=2), encoding='utf-8')
    metadata = dict(config=config, full_train_rounds=rounds, iteration_selection=manifest['iteration_selection'],
                    weights=weights, train_clients=len(train), test_clients=len(test),
                    feature_counts=dict(lightgbm=len(lgb_cols), catboost=len(cat_cols), xgboost=len(xgb_cols)),
                    source_cv_mean_auc=config['cv']['mean_auc'], source_alternative_split_auc=config['fresh_split']['selected_auc'],
                    output=str(output), sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                    models={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                            [('lightgbm', OUT/'lightgbm_full_train.txt'), ('catboost', OUT/'catboost_full_train.cbm'),
                             ('xgboost', OUT/'xgboost_full_train.ubj')]},
                    versions=versions, elapsed_seconds=round(time.time()-started, 1),
                    note='使用全部训练客户；轮数来自五折最佳轮数中位数。源验证分数不是本文件的线上得分。仅生成文件，未上传。')
    (OUT / 'submission_metadata.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\n完成：{output}\n{len(submission):,} 行，列名 {submission.columns.tolist()}', flush=True)


if __name__ == '__main__':
    main()
