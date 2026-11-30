# -*- coding: utf-8 -*-
"""电/气同季度走势与连续已观察低值季度特征；不读取标签。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE/'outputs/v10_search'


def from_quarters(q):
    frames, temporal = [], []
    for kind in ['ELEC', 'GAZ']:
        p = q.loc[q.counter_type.eq(kind)].sort_values(['client_id', 'quarter'], kind='stable').copy()
        g = p.groupby('client_id', sort=False)
        median = g.monthly.transform('median')
        p['normalized'] = p.monthly/median.where(median > 0)
        gap = g.quarter.diff()
        previous = g.monthly.shift()
        p['change'] = (p.monthly/previous.where(previous > 0)).where(gap.eq(1))
        p['low'] = p.normalized.lt(.5).astype('float32').where(p.normalized.notna())
        p['zero'] = p.monthly.eq(0).astype('float32').where(p.monthly.notna())
        p['drop'] = p.change.le(.5).astype('float32').where(p.change.notna())
        boundary = p.client_id.ne(p.client_id.shift()) | gap.ne(1) | p.low.ne(p.low.shift())
        p['block'] = boundary.cumsum()
        lengths = p.groupby('block').size()
        p['low_run'] = p.block.map(lengths).where(p.low.eq(1), 0).where(p.low.notna())
        g = p.groupby('client_id', sort=False)
        f = g.agg(observed_quarters=('quarter', 'size'), zero_ratio=('zero', 'mean'),
                  low_ratio=('low', 'mean'), low_run_max=('low_run', 'max'),
                  drop_ratio=('drop', 'mean'), change_min=('change', 'min'), change_std=('change', 'std'))
        # 缺少季度就断开连续低值区间；不把未观察的季度认作低消耗。
        latest = p.drop_duplicates('client_id', keep='last').set_index('client_id')
        f['latest_low_run'] = latest.low_run
        t = p.quarter-g.quarter.transform('mean')
        centered = p.normalized-g.normalized.transform('mean')
        numerator = (t*centered).groupby(p.client_id).sum(min_count=1)
        denominator = (t.pow(2).where(p.normalized.notna())).groupby(p.client_id).sum(min_count=1)
        f['normalized_slope_per_year'] = 4*numerator/denominator.where(denominator > 0)
        f.columns = [f'{kind}_v10_time_{c}' for c in f]
        frames.append(f)
        temporal.append(p[['client_id', 'quarter', 'counter_type', 'monthly', 'normalized', 'change']])
    paired = pd.concat(temporal, ignore_index=True).pivot(index=['client_id', 'quarter'], columns='counter_type',
                                                        values=['monthly', 'normalized', 'change'])
    paired = paired.reindex(columns=pd.MultiIndex.from_product([['monthly', 'normalized', 'change'], ['ELEC', 'GAZ']]))
    e, gas = paired['monthly']['ELEC'], paired['monthly']['GAZ']
    ce, cg = paired['change']['ELEC'], paired['change']['GAZ']
    both, changes = e.notna() & gas.notna(), ce.notna() & cg.notna()
    values = pd.DataFrame(index=paired.index)
    values['both'] = both.astype('float32')
    values['normalized_gap'] = paired['normalized']['ELEC']-paired['normalized']['GAZ']
    values['absolute_normalized_gap'] = values.normalized_gap.abs()
    conditions = dict(e_drop_g_stable=ce.le(.5) & cg.between(.8, 1.25),
                      g_drop_e_stable=cg.le(.5) & ce.between(.8, 1.25), both_drop=ce.le(.5) & cg.le(.5),
                      opposite_change=((ce < 1) & (cg > 1)) | ((ce > 1) & (cg < 1)))
    for name, condition in conditions.items():
        values[name] = condition.astype('float32').where(changes)
    for name, condition in dict(both_zero=e.eq(0) & gas.eq(0), e_zero_g_positive=e.eq(0) & gas.gt(0),
                                g_zero_e_positive=gas.eq(0) & e.gt(0)).items():
        values[name] = condition.astype('float32').where(both)
    agg = dict(both=['sum', 'mean'], normalized_gap=['mean', 'std', 'min', 'max', 'last'],
               absolute_normalized_gap=['mean', 'max'])
    agg.update({name: ['mean'] for name in list(conditions)+['both_zero', 'e_zero_g_positive', 'g_zero_e_positive']})
    f = values.groupby(level='client_id').agg(agg)
    f.columns = [f'JOINT_v10_time_{a}_{b}' for a, b in f.columns]
    x, z = e.where(both), gas.where(both)
    client_ids = paired.index.get_level_values('client_id')
    x = x-x.groupby(client_ids).transform('mean')
    z = z-z.groupby(client_ids).transform('mean')
    covariance = (x*z).groupby(client_ids).sum(min_count=1)
    scale = np.sqrt(x.pow(2).groupby(client_ids).sum(min_count=1)*z.pow(2).groupby(client_ids).sum(min_count=1))
    count = both.groupby(client_ids).sum()
    f['JOINT_v10_time_correlation'] = (covariance/scale.where(scale > 0)).where(count >= 3)
    frames.append(f)
    return pd.concat(frames, axis=1).replace([np.inf, -np.inf], np.nan).astype('float32')


def additions(split='train'):
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT/f'energy_time_features_{split}.pkl'
    source = BASE/split/f'invoice_{split}.csv'
    signature = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                     input_size=source.stat().st_size, input_mtime_ns=source.stat().st_mtime_ns)
    guard = OUT/f'energy_time_features_{split}_manifest.json'
    if path.exists():
        assert json.loads(guard.read_text(encoding='utf-8')) == signature, '特征变更，请重建缓存'
        return pd.read_pickle(path)
    cols = ['client_id', 'counter_type', 'invoice_date', 'months_number']
    cons = [f'consommation_level_{i}' for i in range(1, 5)]
    d = pd.read_csv(source, usecols=cols+cons)
    date = pd.to_datetime(d.invoice_date, format='%Y-%m-%d', errors='coerce')
    d['quarter'] = date.dt.year*4+date.dt.quarter-1
    d['monthly'] = d[cons].sum(axis=1, min_count=1)/d.months_number.where(d.months_number.between(1, 24))
    q = d.groupby(['client_id', 'counter_type', 'quarter'], as_index=False).monthly.mean()
    del d
    gc.collect()
    result = from_quarters(q)
    assert result.index.is_unique and not any('target' in c or c == 'client_id' for c in result)
    result.to_pickle(path)
    guard.write_text(json.dumps(signature, indent=2), encoding='utf-8')
    print(f'已生成同期变化特征：{result.shape}', flush=True)
    return result
