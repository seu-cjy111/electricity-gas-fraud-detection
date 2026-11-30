# -*- coding: utf-8 -*-
"""在 Spyder 中打开本文件，按 F5 运行。输出位于 outputs/v1。

缺少依赖时，在对应 Anaconda 环境终端运行：
    python -m pip install pandas numpy scikit-learn lightgbm
"""
from pathlib import Path
import gc
import json
import os
import sys
import time

BASE = Path(__file__).resolve().parent
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
try:
    import lightgbm as lgb
except ImportError as exc:
    local_packages = str(BASE / '.packages')
    sys.path.insert(0, local_packages)
    try:
        import lightgbm as lgb
    except ImportError:
        raise ImportError('请在 Spyder 对应环境安装 lightgbm：python -m pip install lightgbm') from exc
    finally:
        sys.path.remove(local_packages)

SEED = 42
OUT = BASE / 'outputs' / 'v1'
# 每次修改特征逻辑后设置为 False，重新构建特征。
USE_CACHE = True
PARAMS = dict(objective='binary', learning_rate=0.04, num_leaves=31,
              min_child_samples=60, colsample_bytree=0.85,
              subsample=0.85, subsample_freq=1, reg_lambda=3.0,
              random_state=SEED, n_jobs=min(8, os.cpu_count() or 2),
              verbosity=-1, importance_type='gain', metric='auc')


def build_features(split):
    cache = OUT / f'features_{split}.pkl'
    if USE_CACHE and cache.exists():
        print(f'读取特征缓存：{cache.name}', flush=True)
        return pd.read_pickle(cache)
    print(f'读取并汇总 {split} 账单……', flush=True)
    clients = pd.read_csv(BASE / split / f'client_{split}.csv')
    if not clients.client_id.is_unique:
        raise ValueError('客户编号存在重复')
    clients = clients.set_index('client_id')
    created = pd.to_datetime(clients.pop('creation_date'), format='%d/%m/%Y', errors='coerce')
    clients['creation_year'] = created.dt.year
    clients['creation_month'] = created.dt.month
    # 固定参考日期，避免同一代码在不同运行日期产生不同特征。
    clients['account_age_days'] = (pd.Timestamp('2020-01-01') - created).dt.days
    for col in ['disrict', 'client_catg', 'region']:
        clients[col] = pd.to_numeric(clients[col], errors='coerce')

    numeric = ['consommation_level_1', 'consommation_level_2',
               'consommation_level_3', 'consommation_level_4',
               'old_index', 'new_index', 'months_number', 'counter_coefficient']
    categorical = ['tarif_type', 'counter_statue', 'counter_code', 'reading_remarque']
    usecols = ['client_id', 'invoice_date', 'counter_type'] + numeric + categorical
    inv = pd.read_csv(BASE / split / f'invoice_{split}.csv', usecols=usecols,
                      dtype={c: 'string' for c in categorical})
    for col in numeric:
        inv[col] = pd.to_numeric(inv[col], errors='coerce').astype('float32')
    inv['invoice_date'] = pd.to_datetime(inv.invoice_date, format='%Y-%m-%d', errors='coerce')
    print(f'账单 {len(inv):,} 条；无法解析的日期 {inv.invoice_date.isna().sum():,} 条', flush=True)
    inv['total_consumption'] = inv[numeric[:4]].sum(axis=1, min_count=1)
    inv['consumption_per_month'] = inv.total_consumption / inv.months_number.where(inv.months_number > 0)
    inv['index_delta'] = inv.new_index - inv.old_index
    inv['zero_consumption'] = (inv.total_consumption == 0).astype('float32')
    inv['negative_index_delta'] = (inv.index_delta < 0).astype('float32')
    inv['nonzero_status'] = (inv.counter_statue.notna() & ~inv.counter_statue.isin(['0', '0.0'])).astype('float32')
    values = numeric + ['total_consumption', 'consumption_per_month', 'index_delta']
    agg = {c: ['mean', 'std', 'min', 'max'] for c in values}
    agg.update({c: ['mean'] for c in ['zero_consumption', 'negative_index_delta', 'nonzero_status']})
    agg.update({c: ['nunique'] for c in categorical})
    for kind in ['ALL', 'ELEC', 'GAZ']:
        print(f'  汇总 {kind} 特征', flush=True)
        part = inv if kind == 'ALL' else inv.loc[inv.counter_type == kind]
        grouped = part.groupby('client_id', sort=False)
        stats = grouped.agg(agg)
        stats.columns = [f'{kind}_{a}_{b}' for a, b in stats.columns]
        stats[f'{kind}_invoice_count'] = grouped.size()
        dates = grouped.invoice_date.agg(['min', 'max'])
        stats[f'{kind}_history_days'] = (dates['max'] - dates['min']).dt.days
        stats[f'{kind}_last_invoice_days'] = (pd.Timestamp('2020-01-01') - dates['max']).dt.days
        clients = clients.join(stats, how='left', validate='one_to_one')
        del part, grouped, stats
    del inv
    gc.collect()
    clients = clients.replace([np.inf, -np.inf], np.nan)
    clients.to_pickle(cache)
    return clients


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    train = build_features('train')
    y = train.pop('target').astype('int8')
    test = build_features('test')
    if set(train.index) & set(test.index):
        raise ValueError('训练和测试客户重叠')
    test = test.reindex(columns=train.columns)
    # 特征为数值统计量；保留 NaN 由 LightGBM 处理。
    X = train.astype('float32')
    X_test = test.astype('float32')
    categorical = ['disrict', 'client_catg', 'region']
    for col in categorical:
        # 仅由训练数据定义类别；未见类别在测试中作为缺失处理。
        categories = sorted(X[col].dropna().unique())
        X[col] = pd.Categorical(X[col], categories=categories)
        X_test[col] = pd.Categorical(X_test[col], categories=categories)
    fit_ids, val_ids = train_test_split(np.arange(len(X)), test_size=0.2,
                                       stratify=y, random_state=SEED)
    print(f'特征数 {X.shape[1]}，训练客户 {len(fit_ids):,}，验证客户 {len(val_ids):,}', flush=True)
    model = lgb.LGBMClassifier(n_estimators=2500, **PARAMS)
    model.fit(X.iloc[fit_ids], y.iloc[fit_ids],
              eval_set=[(X.iloc[val_ids], y.iloc[val_ids])], eval_metric='auc',
              callbacks=[lgb.early_stopping(120, first_metric_only=True), lgb.log_evaluation(100)])
    pred = model.predict_proba(X.iloc[val_ids])[:, 1]
    auc = float(roc_auc_score(y.iloc[val_ids], pred))
    best_iteration = int(model.best_iteration_)
    print(f'\n本地验证 AUC = {auc:.6f}，最佳迭代轮数 = {best_iteration}', flush=True)
    pd.DataFrame({'client_id': X.index[val_ids], 'target': y.iloc[val_ids].to_numpy(),
                  'prediction': pred}).to_csv(OUT / 'validation_predictions.csv', index=False)
    pd.DataFrame({'feature': X.columns, 'importance': model.feature_importances_}).sort_values(
        'importance', ascending=False).to_csv(OUT / 'feature_importance.csv', index=False)
    # 验证完成后，使用选定轮数在全部训练客户上重新训练。
    print('使用全部训练客户重新训练……', flush=True)
    final_model = lgb.LGBMClassifier(n_estimators=best_iteration, **PARAMS)
    final_model.fit(X, y)
    probabilities = pd.Series(final_model.predict_proba(X_test)[:, 1], index=X_test.index)
    submission = pd.read_csv(BASE / 'SampleSubmission.csv')
    if (not submission.client_id.is_unique or
            set(submission.client_id) != set(test.index)):
        raise ValueError('提交模板客户名单与测试集不一致')
    submission['target'] = submission.client_id.map(probabilities)
    if not (np.isfinite(submission.target).all() and submission.target.between(0, 1).all()):
        raise ValueError('预测中存在缺失或无效概率')
    submission = submission[['client_id', 'target']]
    submission.to_csv(OUT / 'submission_v1.csv', index=False)
    final_model.booster_.save_model(str(OUT / 'model_v1.txt'))
    metrics = dict(validation_auc=auc, best_iteration=best_iteration, seed=SEED,
                   validation_fraction=0.2, feature_count=X.shape[1],
                   train_clients=len(X), test_clients=len(X_test), parameters=PARAMS,
                   versions={'pandas': pd.__version__, 'lightgbm': lgb.__version__},
                   elapsed_seconds=round(time.time() - started, 1))
    (OUT / 'metrics.json').write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'完成！提交文件：{OUT / "submission_v1.csv"}', flush=True)
    print(f'共 {len(submission):,} 位客户，用时 {metrics["elapsed_seconds"]} 秒', flush=True)


if __name__ == '__main__':
    main()
