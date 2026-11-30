# -*- coding: utf-8 -*-
"""Spyder F5 运行：仅验证第二版特征，不生成提交文件。

依赖与 baseline_v1.py 相同。结果保存在 outputs/v2_validation。
"""
from pathlib import Path
import sys
import json
import time
import gc

BASE = Path(__file__).resolve().parent
# 优先使用当前环境；未安装 LightGBM 时才使用项目本地依赖。
try:
    import lightgbm as lgb
except ImportError:
    local_packages = str(BASE / '.packages')
    sys.path.insert(0, local_packages)
    try:
        import lightgbm as lgb
    finally:
        sys.path.remove(local_packages)
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import baseline_v1 as v1

OUT = BASE / 'outputs' / 'v2_validation'


def extra_features(split='train'):
    print(f'读取 {split} 账单，构建第二版特征……', flush=True)
    cols = ['client_id', 'invoice_date', 'counter_type', 'counter_number',
            'counter_statue', 'reading_remarque', 'counter_code', 'months_number']
    consumption = [f'consommation_level_{i}' for i in range(1, 5)]
    d = pd.read_csv(BASE / split / f'invoice_{split}.csv', usecols=cols + consumption,
                    dtype={c: 'string' for c in ['counter_number', 'counter_statue',
                                                'reading_remarque', 'counter_code']})
    d['invoice_date'] = pd.to_datetime(d.invoice_date, format='%Y-%m-%d', errors='coerce')
    d['total'] = d[consumption].sum(axis=1, min_count=1).astype('float32')
    d['monthly'] = (d.total / d.months_number.where(d.months_number > 0)).astype('float32')
    d = d.drop(columns=consumption).sort_values(
        ['client_id', 'counter_type', 'invoice_date', 'counter_number'], kind='stable')
    features = []
    for kind in ['ELEC', 'GAZ']:
        print(f'构建 {kind} 时间、表计、状态特征', flush=True)
        p = d.loc[d.counter_type == kind].copy()
        g = p.groupby('client_id', sort=False)
        f = pd.DataFrame(index=g.size().index)
        f['meter_count'] = g.counter_number.nunique()
        prev_meter = g.counter_number.shift()
        p['meter_changed'] = (p.counter_number.ne(prev_meter) & prev_meter.notna()).fillna(False).astype('float32')
        p['gap_days'] = g.invoice_date.diff().dt.days.astype('float32')
        prev_monthly = g.monthly.shift()
        # 只比较同一表计相邻账单，避免把换表造成的差异当成消耗变化。
        same_meter = p.counter_number.eq(prev_meter).fillna(False)
        p['drop_half'] = ((p.monthly < prev_monthly * 0.5) &
                          (prev_monthly > 0) & same_meter).astype('float32')
        p['increase_double'] = ((p.monthly > prev_monthly * 2) &
                               (prev_monthly > 0) & same_meter).astype('float32')
        p['zero'] = (p.total == 0).astype('float32')
        prev_zero = g.total.shift()
        p['consecutive_zero'] = ((p.total == 0) & (prev_zero == 0) & same_meter).astype('float32')
        for c in ['meter_changed', 'drop_half', 'increase_double', 'consecutive_zero']:
            f[c + '_count'] = p.groupby('client_id', sort=False)[c].sum()
            f[c + '_ratio'] = p.groupby('client_id', sort=False)[c].mean()
        gaps = p.groupby('client_id', sort=False).gap_days.agg(['mean', 'std', 'max'])
        f = f.join(gaps.add_prefix('gap_'))
        historical = g.monthly.mean()
        # 窗口相对于每位客户最后一张账单，不依赖运行日期。
        last_date = g.invoice_date.transform('max')
        age = (last_date - p.invoice_date).dt.days
        for months in [3, 6, 12]:
            recent = p.loc[age <= months * 30.4375].groupby('client_id', sort=False)
            f[f'recent_{months}m_monthly_mean'] = recent.monthly.mean()
            f[f'recent_{months}m_count'] = recent.size()
            f[f'recent_{months}m_zero_ratio'] = recent.zero.mean()
            f[f'recent_{months}m_vs_history'] = f[f'recent_{months}m_monthly_mean'] / historical.where(historical > 0)
        last = p.groupby('client_id', sort=False).tail(3).groupby('client_id', sort=False)
        first = p.groupby('client_id', sort=False).head(3).groupby('client_id', sort=False)
        f['last3_monthly_mean'] = last.monthly.mean()
        f['first3_monthly_mean'] = first.monthly.mean()
        f['last3_vs_first3'] = f.last3_monthly_mean / f.first3_monthly_mean.where(f.first3_monthly_mean > 0)
        for col, values in [('counter_statue', ['0', '1', '2', '3', '4', '5']),
                            ('reading_remarque', ['6', '7', '8', '9'])]:
            # 固定编码比例，不使用目标标签来选择类别。
            for value in values:
                f[f'{col}_{value}_ratio'] = p[col].eq(value).astype('float32').groupby(p.client_id, sort=False).mean()
        f.columns = [kind + '_v2_' + c for c in f.columns]
        features.append(f)
        del p, g
        gc.collect()
    return pd.concat(features, axis=1).replace([np.inf, -np.inf], np.nan)


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    v1.OUT.mkdir(parents=True, exist_ok=True)
    train = v1.build_features('train')
    y = train.pop('target').astype('int8')
    original_columns = train.columns.tolist()
    train = train.join(extra_features(), validate='one_to_one').astype('float32')
    for col in ['disrict', 'client_catg', 'region']:
        train[col] = pd.Categorical(train[col], categories=sorted(train[col].dropna().unique()))
    fit, val = train_test_split(np.arange(len(train)), test_size=0.2,
                                stratify=y, random_state=v1.SEED)
    prior = BASE / 'outputs/v1/validation_predictions.csv'
    if prior.exists():
        old = pd.read_csv(prior).set_index('client_id')
        if set(old.index) != set(train.index[val]):
            raise ValueError('与第一版验证客户名单不同，请检查输入数据和随机种子')
        if not np.array_equal(old.loc[train.index[val], 'target'].to_numpy(), y.iloc[val].to_numpy()):
            raise ValueError('第一版验证标签不匹配')
    results = []
    # 在当前环境重新跑基线，避免依赖版本差异影响比较。
    for name, columns in [('v1_recheck', original_columns), ('v2_features', train.columns.tolist())]:
        print(f'\n{name}: {len(columns)} 个特征，参数与第一版保持一致', flush=True)
        X = train[columns]
        model = lgb.LGBMClassifier(n_estimators=2500, **v1.PARAMS)
        model.fit(X.iloc[fit], y.iloc[fit], eval_set=[(X.iloc[val], y.iloc[val])],
                  eval_metric='auc', callbacks=[lgb.early_stopping(120, first_metric_only=True),
                                               lgb.log_evaluation(100)])
        pred = model.predict_proba(X.iloc[val])[:, 1]
        auc = float(roc_auc_score(y.iloc[val], pred))
        results.append(dict(experiment=name, auc=auc, features=len(columns),
                            best_iteration=int(model.best_iteration_)))
        pd.DataFrame({'client_id': train.index[val], 'target': y.iloc[val].to_numpy(),
                      'prediction': pred}).to_csv(OUT / f'{name}_predictions.csv', index=False)
        pd.DataFrame({'feature': columns, 'importance': model.feature_importances_}).sort_values(
            'importance', ascending=False).to_csv(OUT / f'{name}_importance.csv', index=False)
        print(f'{name} AUC = {auc:.6f}', flush=True)
    report = dict(results=results, auc_improvement=results[1]['auc'] - results[0]['auc'],
                  seed=v1.SEED, validation_clients=len(val), parameters=v1.PARAMS,
                  versions={'pandas': pd.__version__, 'lightgbm': lgb.__version__},
                  elapsed_seconds=round(time.time() - started, 1))
    (OUT / 'comparison.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
