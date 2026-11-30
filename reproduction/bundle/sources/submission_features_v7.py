# -*- coding: utf-8 -*-
"""为第七版全量训练/测试生成与第六版验证一致的22个消耗分布特征。"""
from pathlib import Path
import gc
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs/submission_v7'


def distribution_features(split):
    assert split in ('train', 'test')
    OUT.mkdir(parents=True, exist_ok=True)
    cache = OUT / f'distribution_features_{split}.pkl'
    if cache.exists():
        return pd.read_pickle(cache)
    consumption = [f'consommation_level_{i}' for i in range(1, 5)]
    columns = ['client_id', 'counter_type', 'counter_number', 'invoice_date', 'months_number']
    d = pd.read_csv(BASE / split / f'invoice_{split}.csv', usecols=columns + consumption,
                    dtype={'counter_number': 'string'})
    d['date'] = pd.to_datetime(d.invoice_date, format='%Y-%m-%d', errors='coerce')
    d['total'] = d[consumption].sum(axis=1, min_count=1).astype('float32')
    d['monthly'] = d.total / d.months_number.where(d.months_number.between(1, 24))
    d['zero'] = d.total.eq(0).astype('float32')
    frames = []
    for kind in ['ELEC', 'GAZ']:
        print(f'准备 {split} {kind} 消耗分布特征', flush=True)
        p = d.loc[d.counter_type.eq(kind)].copy()
        keys = ['client_id', 'counter_number']
        daily = p.groupby(keys + ['date']).agg(zero=('zero', 'min')).reset_index()
        daily = daily.sort_values(keys + ['date'], kind='stable')
        q = p.groupby('client_id').monthly.quantile([.1, .25, .5, .75, .9]).unstack()
        q.columns = ['p10', 'p25', 'p50', 'p75', 'p90']
        q['iqr_vs_median'] = (q.p75 - q.p25) / q.p50.where(q.p50 > 0)
        q['p90_vs_p10'] = q.p90 / q.p10.where(q.p10 > 0)
        median = p.groupby('client_id').monthly.transform('median')
        q['over_3x_median_ratio'] = (p.monthly.gt(median * 3) & median.gt(0)).astype('float32').groupby(p.client_id).mean()
        q['below_quarter_median_ratio'] = (p.monthly.lt(median * .25) & median.gt(0)).astype('float32').groupby(p.client_id).mean()
        boundary = (daily.client_id.ne(daily.client_id.shift())
                    | daily.counter_number.ne(daily.counter_number.shift()) | daily.zero.ne(daily.zero.shift()))
        daily['block'] = boundary.cumsum()
        runs = daily.loc[daily.zero.eq(1)].groupby('block').agg(
            client_id=('client_id', 'first'), length=('date', 'size'), first=('date', 'min'), last=('date', 'max'))
        runs['days'] = (runs['last'] - runs['first']).dt.days
        runs = runs.groupby('client_id').agg(zero_run_length_max=('length', 'max'), zero_run_days_max=('days', 'max'))
        q = q.join(runs).fillna({'zero_run_length_max': 0, 'zero_run_days_max': 0})
        # 与验证脚本相同：保留至少有一条可用于同表同日汇总的账单的客户。
        q = q.reindex(pd.Index(sorted(daily.client_id.unique()), name='client_id'))
        q.columns = [f'{kind}_v6_distribution_{c}' for c in q]
        frames.append(q)
        del p, daily, runs
        gc.collect()
    result = pd.concat(frames, axis=1).replace([np.inf, -np.inf], np.nan).astype('float32')
    if split == 'train':
        previous = pd.read_pickle(BASE / 'outputs/v6_iteration/transition_distribution.pkl')[result.columns]
        pd.testing.assert_frame_equal(result, previous, check_exact=True)
        print('训练集22个分布特征与验证缓存完全一致', flush=True)
    result.to_pickle(cache)
    return result
