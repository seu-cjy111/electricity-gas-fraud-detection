# -*- coding: utf-8 -*-
"""同一能源内的消耗档位构成、同表构成变化；不读取标签。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE/'outputs/v11_search'


def from_invoices(d):
    cons = [f'consommation_level_{i}' for i in range(1, 5)]
    d = d.copy()
    total = d[cons].sum(axis=1, min_count=1)
    valid = total.gt(0) & d[cons].ge(0).all(axis=1)
    shares = d[cons].div(total.where(valid), axis=0)
    for i in range(4):
        d[f'share{i+1}'] = shares.iloc[:, i]
    d['high_share'] = shares.iloc[:, 1:].sum(axis=1, min_count=1)
    d['concentration'] = shares.pow(2).sum(axis=1, min_count=1)
    d['active_levels'] = d[cons].gt(0).sum(axis=1).astype('float32')
    d['undefined_share'] = (~valid).astype('float32')
    d['date'] = pd.to_datetime(d.invoice_date, format='%Y-%m-%d', errors='coerce')
    frames = []
    for kind in ['ELEC', 'GAZ']:
        p = d.loc[d.counter_type.eq(kind)].copy()
        agg = {name: ['mean', 'std', 'max'] for name in ['share1', 'share2', 'share3', 'share4',
                                                       'high_share', 'concentration', 'active_levels']}
        agg['undefined_share'] = ['mean']
        f = p.groupby('client_id').agg(agg)
        f.columns = [f'{a}_{b}' for a, b in f.columns]
        daily = p.groupby(['client_id', 'counter_number', 'date'], as_index=False).high_share.mean()
        daily = daily.sort_values(['client_id', 'counter_number', 'date'], kind='stable')
        change = daily.groupby(['client_id', 'counter_number']).high_share.diff()
        daily['absolute_change'] = change.abs()
        daily['rise'] = change.ge(.1).astype('float32').where(change.notna())
        daily['drop'] = change.le(-.1).astype('float32').where(change.notna())
        changes = daily.groupby('client_id').agg(share_change_mean=('absolute_change', 'mean'),
                                                share_change_max=('absolute_change', 'max'),
                                                share_rise_ratio=('rise', 'mean'), share_drop_ratio=('drop', 'mean'))
        latest_date = daily.groupby('client_id').date.transform('max')
        latest = daily.loc[daily.date.eq(latest_date)].groupby('client_id').high_share.mean()
        f = f.join(changes)
        f['latest_high_share'] = latest
        f['latest_high_share_minus_history'] = latest-f.high_share_mean
        f.columns = [f'{kind}_v11_composition_{c}' for c in f]
        frames.append(f)
    result = pd.concat(frames, axis=1).replace([np.inf, -np.inf], np.nan).astype('float32')
    assert result.index.is_unique
    return result


def additions(split='train'):
    OUT.mkdir(parents=True, exist_ok=True)
    source = BASE/split/f'invoice_{split}.csv'
    path = OUT/f'composition_features_{split}.pkl'
    guard = OUT/f'composition_features_{split}_manifest.json'
    spec = dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input_size=source.stat().st_size, input_mtime_ns=source.stat().st_mtime_ns)
    if path.exists():
        assert json.loads(guard.read_text(encoding='utf-8')) == spec, '特征逻辑变更，请更换缓存目录'
        return pd.read_pickle(path)
    cols = ['client_id', 'counter_type', 'counter_number', 'invoice_date']+[f'consommation_level_{i}' for i in range(1, 5)]
    d = pd.read_csv(source, usecols=cols, dtype={'counter_number': 'string'})
    result = from_invoices(d)
    del d
    gc.collect()
    result.to_pickle(path)
    guard.write_text(json.dumps(spec, indent=2), encoding='utf-8')
    print(f'消耗构成特征已生成：{result.shape}', flush=True)
    return result
