# -*- coding: utf-8 -*-
"""Spyder F5：按表计细化特征，固定参数对照；有提升时做五折复核。

不修改第二版配置，不生成测试集提交文件。
依赖 baseline_v1.py、validate_v2.py 和 v2_best_config.json。
"""
from pathlib import Path
import json
import time
import gc
import validate_v2 as v2
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs/v3_validation'
RUN_CV = True


def meter_features(split='train'):
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f'meter_features_{split}.pkl'
    if cache.exists():
        print('读取第三版表计特征缓存', flush=True)
        return pd.read_pickle(cache)
    print('读取账单，按客户、能源类型、表号排序……', flush=True)
    consumption = [f'consommation_level_{i}' for i in range(1, 5)]
    cols = ['client_id', 'counter_type', 'counter_number', 'invoice_date', 'months_number']
    d = pd.read_csv(BASE / split / f'invoice_{split}.csv', usecols=cols + consumption,
                    dtype={'counter_number': 'string'})
    d['date'] = pd.to_datetime(d.invoice_date, format='%Y-%m-%d', errors='coerce')
    d['total'] = d[consumption].sum(axis=1, min_count=1).astype('float32')
    d['monthly'] = (d.total / d.months_number.where(d.months_number > 0)).astype('float32')
    d = d.drop(columns=consumption + ['invoice_date'])
    outputs = []
    for kind in ['ELEC', 'GAZ']:
        print(f'构建 {kind} 单表计特征', flush=True)
        p = d.loc[d.counter_type.eq(kind)].copy()
        p = p.sort_values(['client_id', 'counter_number', 'date'], kind='stable')
        keys = ['client_id', 'counter_number']
        g = p.groupby(keys, sort=False)
        meters = g.agg(count=('total', 'size'), first_date=('date', 'min'),
                       last_date=('date', 'max'), monthly_mean=('monthly', 'mean'))
        meters['span_days'] = (meters.last_date - meters.first_date).dt.days
        # 使用可验证的“时间区间不重叠”描述，不能据此断言发生真实换表。
        m = meters.reset_index().sort_values(['client_id', 'first_date', 'last_date'], kind='stable')
        by_client = m.groupby('client_id', sort=False)
        prior_end = by_client.last_date.cummax().groupby(m.client_id, sort=False).shift()
        previous_mean = by_client.monthly_mean.shift()
        nonoverlap = m.first_date.gt(prior_end) & prior_end.notna()
        m['overlap'] = (m.first_date.le(prior_end) & prior_end.notna()).astype('float32')
        m['nonoverlap'] = nonoverlap.astype('float32')
        m['transition_gap_days'] = (m.first_date - prior_end).dt.days.where(nonoverlap)
        m['new_vs_previous_mean'] = (m.monthly_mean / previous_mean.where(previous_mean > 0)).where(nonoverlap)
        m['invoice_share'] = m['count'] / m.groupby('client_id')['count'].transform('sum')
        structure = m.groupby('client_id', sort=False).agg({
            'count': ['min', 'max', 'mean', 'std'], 'span_days': ['min', 'max', 'mean'],
            'monthly_mean': ['min', 'max', 'std'], 'invoice_share': ['max'],
            'overlap': ['sum'], 'nonoverlap': ['sum'],
            'transition_gap_days': ['mean', 'max'], 'new_vs_previous_mean': ['mean', 'min', 'max']})
        structure.columns = [f'{kind}_v3_structure_{a}_{b}' for a, b in structure.columns]
        # 同一表计内的相邻日期比较；同日多账单不作前后变化判断。
        gap = g.date.diff().dt.days
        prev = g.monthly.shift()
        valid = gap.gt(0) & prev.gt(0) & p.monthly.notna()
        p['drop_half'] = ((p.monthly < prev * 0.5) & valid).astype('float32')
        p['rise_double'] = ((p.monthly > prev * 2) & valid).astype('float32')
        p['relative_change'] = ((p.monthly - prev) / prev).where(valid).astype('float32')
        p['consecutive_zero'] = ((p.total == 0) & (g.total.shift() == 0) & gap.gt(0)).astype('float32')
        p['gap_days'] = gap.where(gap.gt(0)).astype('float32')
        trend = p.groupby('client_id', sort=False).agg({
            'drop_half': ['sum', 'mean'], 'rise_double': ['sum', 'mean'],
            'relative_change': ['min', 'max', 'mean', 'std'],
            'consecutive_zero': ['sum', 'mean'], 'gap_days': ['mean', 'std', 'max']})
        trend.columns = [f'{kind}_v3_trend_{a}_{b}' for a, b in trend.columns]
        # 每只表最近三张与最早三张账单的平均消耗比值。
        first = g.head(3).groupby(keys, sort=False).monthly.mean()
        last = g.tail(3).groupby(keys, sort=False).monthly.mean()
        meters['last3_vs_first3'] = last / first.where(first > 0)
        meters['last3_vs_history'] = last / meters.monthly_mean.where(meters.monthly_mean > 0)
        age = (g.date.transform('max') - p.date).dt.days
        for months in [3, 6, 12]:
            recent = p.loc[age <= months * 30.4375].groupby(keys, sort=False).monthly.mean()
            meters[f'recent{months}m_vs_history'] = recent / meters.monthly_mean.where(meters.monthly_mean > 0)
        ratio_cols = ['last3_vs_first3', 'last3_vs_history'] + [f'recent{n}m_vs_history' for n in [3, 6, 12]]
        ratios = meters[ratio_cols].groupby(level='client_id', sort=False).agg(['mean', 'min', 'max'])
        ratios.columns = [f'{kind}_v3_trend_{a}_{b}' for a, b in ratios.columns]
        outputs.append(structure.join(trend).join(ratios))
        del p, g, meters, m
        gc.collect()
    features = pd.concat(outputs, axis=1).replace([np.inf, -np.inf], np.nan).astype('float32')
    features.to_pickle(cache)
    return features


def main():
    started = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    config = json.loads((BASE / 'v2_best_config.json').read_text(encoding='utf-8'))
    params = config['parameters']
    base = v2.v1.build_features('train')
    y = base.pop('target').astype('int8')
    extra_path = BASE / 'outputs/v2_cv/extra_features.pkl'
    extra = pd.read_pickle(extra_path) if extra_path.exists() else v2.extra_features()
    X = base.join(extra, validate='one_to_one').astype('float32')
    v2_cols = X.columns.tolist()
    X = X.join(meter_features(), validate='one_to_one')
    structure_cols = v2_cols + [c for c in X if '_v3_structure_' in c]
    del base, extra
    gc.collect()
    fit, val = train_test_split(np.arange(len(X)), test_size=0.2, stratify=y, random_state=config['seed'])
    previous = pd.read_csv(BASE / 'outputs/v2_tuning/learning_rate_002_predictions.csv').set_index('client_id')
    assert set(previous.index) == set(X.index[val])
    assert np.array_equal(previous.loc[X.index[val], 'target'], y.iloc[val])

    def matrices(a, b, columns):
        xa, xb = X.iloc[a][columns].copy(), X.iloc[b][columns].copy()
        for col in ['disrict', 'client_catg', 'region']:
            cats = sorted(xa[col].dropna().unique())
            xa[col] = pd.Categorical(xa[col], categories=cats)
            xb[col] = pd.Categorical(xb[col], categories=cats)
        return xa, xb

    def fit_model(a, b, columns):
        xa, xb = matrices(a, b, columns)
        model = v2.lgb.LGBMClassifier(n_estimators=5000, **params)
        model.fit(xa, y.iloc[a], eval_set=[(xb, y.iloc[b])], eval_metric='auc',
                  callbacks=[v2.lgb.early_stopping(240, first_metric_only=True), v2.lgb.log_evaluation(400)])
        pred = model.predict_proba(xb)[:, 1]
        return model, pred

    trials = []
    groups = [('v2_best_recheck', v2_cols), ('v3_structure', structure_cols), ('v3_structure_and_trend', X.columns.tolist())]
    for name, columns in groups:
        print(f'\n{name}: {len(columns)} 个特征', flush=True)
        model, pred = fit_model(fit, val, columns)
        row = dict(experiment=name, feature_count=len(columns), auc=float(roc_auc_score(y.iloc[val], pred)),
                   best_iteration=int(model.best_iteration_))
        trials.append(row)
        pd.DataFrame({'client_id': X.index[val], 'target': y.iloc[val].to_numpy(), 'prediction': pred}).to_csv(
            OUT / f'{name}_predictions.csv', index=False)
        pd.DataFrame({'feature': columns, 'importance': model.feature_importances_}).sort_values(
            'importance', ascending=False).to_csv(OUT / f'{name}_importance.csv', index=False)
        pd.DataFrame(trials).to_csv(OUT / 'trials.csv', index=False)
        print(json.dumps(row), flush=True)
        del model
    best = max(trials, key=lambda t: t['auc'])
    report = dict(trials=trials, parameters=params, seed=config['seed'], best=best,
                  fixed_validation_improvement=best['auc'] - trials[0]['auc'])
    if RUN_CV and best['experiment'] != 'v2_best_recheck':
        columns = dict(groups)[best['experiment']]
        old = pd.read_csv(BASE / 'outputs/v2_tuning/best_cv_predictions.csv').set_index('client_id').loc[X.index]
        assert np.array_equal(old.target.to_numpy(), y.to_numpy())
        oof, fold_ids = np.full(len(X), np.nan), np.full(len(X), -1)
        rows = []
        for fold, (a, b) in enumerate(StratifiedKFold(n_splits=5, shuffle=True, random_state=config['seed']).split(X, y), 1):
            print(f'\n第三版最优特征五折验证 {fold}/5', flush=True)
            assert (old.iloc[b].fold == fold).all()
            model, pred = fit_model(a, b, columns)
            oof[b], fold_ids[b] = pred, fold
            score = float(roc_auc_score(y.iloc[b], pred))
            old_score = float(roc_auc_score(y.iloc[b], old.iloc[b].prediction))
            rows.append(dict(fold=fold, auc=score, v2_auc=old_score, improvement=score-old_score,
                             best_iteration=int(model.best_iteration_)))
            pd.DataFrame(rows).to_csv(OUT / 'cv_scores.csv', index=False)
            print(json.dumps(rows[-1]), flush=True)
            del model
            gc.collect()
        assert np.isfinite(oof).all()
        pd.DataFrame({'client_id': X.index, 'target': y.to_numpy(), 'fold': fold_ids,
                      'prediction': oof}).to_csv(OUT / 'cv_predictions.csv', index=False)
        report['cv'] = dict(folds=rows, mean_auc=float(np.mean([r['auc'] for r in rows])),
                            mean_improvement=float(np.mean([r['improvement'] for r in rows])),
                            oof_auc=float(roc_auc_score(y, oof)))
    report['elapsed_seconds'] = round(time.time()-started, 1)
    (OUT / 'summary.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
