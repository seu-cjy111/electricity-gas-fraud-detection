"""Label-free, local six-bill consumption changes within stable meter settings."""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs/v88_persistent_usage_features'
FIELDS = ['observed_days', 'eligible_days', 'ambiguous_day_share', 'valid_windows',
          'windows_per_eligible_day', 'log_change_min', 'log_change_mean', 'log_change_std',
          'log_change_max', 'half_drop_share', 'quarter_drop_share', 'sustained_half_share',
          'all_zero_after_positive_share', 'latest_log_change_mean', 'latest_log_change_min',
          'latest_sustained_half_share', 'recent365_log_change_min', 'recent365_half_drop_share',
          'recent365_sustained_half_share', 'last_half_drop_age_days',
          'drop_baseline_log_mean', 'drop_post_log_mean', 'six_bill_span_days_mean']
COUNTS = ['observed_days', 'eligible_days', 'valid_windows']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def from_records(data, index):
    assert 'target' not in data, 'Labels must not enter feature construction'
    index = pd.Index(index, name='client_id')
    assert index.is_unique
    cid = data.client_id.map(pd.Series(np.arange(len(index), dtype='int32'), index=index))
    assert cid.notna().all()
    meter = data.counter_number.astype('string').str.strip().str.replace(r'\.0$', '', regex=True)
    date = pd.to_datetime(data.invoice_date, format='%Y-%m-%d', errors='coerce')
    kind = data.counter_type.map({'ELEC': 0, 'GAZ': 1})
    good = date.notna() & pd.to_numeric(meter, errors='coerce').gt(0) & kind.notna()
    p = pd.DataFrame(dict(cid=cid.loc[good].to_numpy(dtype='int32'),
        kind=kind.loc[good].to_numpy(dtype='int8'),
        meter=meter.loc[good].astype('category').cat.codes.to_numpy(dtype='int32'),
        date=date.loc[good].to_numpy()))
    for source, name in [('months_number', 'period'), ('counter_code', 'code'),
                         ('counter_coefficient', 'coef'), ('tarif_type', 'tariff')]:
        p[name] = pd.to_numeric(data.loc[good, source], errors='coerce').to_numpy(dtype='float64')
    levels = np.column_stack([pd.to_numeric(data.loc[good, f'consommation_level_{i}'],
        errors='coerce').to_numpy(dtype='float64') for i in range(1, 5)])
    total = levels.sum(axis=1)
    p['monthly'] = total / p.period.where(p.period.between(1, 24))
    p['valid'] = (np.isfinite(levels).all(axis=1) & (levels >= 0).all(axis=1)
                  & np.isfinite(total) & (total < 2**53)
                  & np.isfinite(p.monthly) & p.coef.gt(0))
    keys = ['cid', 'kind', 'meter']
    aggs = dict(rows=('valid', 'size'), valid_count=('valid', 'sum'))
    for c in ['monthly', 'period', 'code', 'coef', 'tariff']:
        for stat in ['min', 'max', 'count']:
            aggs[f'{c}_{stat}'] = (c, stat)
    p = p.groupby(keys + ['date'], sort=False, as_index=False).agg(**aggs)
    p = p.sort_values(keys + ['date'], kind='stable').reset_index(drop=True)
    eligible = p.valid_count.eq(p.rows)
    for c in ['monthly', 'period', 'code', 'coef', 'tariff']:
        eligible &= (p[f'{c}_min'].eq(p[f'{c}_max'])
                     & p[f'{c}_count'].eq(p.rows) & np.isfinite(p[f'{c}_min']))
    p['eligible'] = eligible
    p['ambiguous'] = (~eligible).astype('float64')
    prev = p.groupby(keys, sort=False)[['date', 'code_min', 'coef_min', 'tariff_min', 'eligible']].shift()
    gap = (p.date - prev.date).dt.total_seconds() / 86400
    continuous = eligible & prev.eligible.eq(True) & gap.between(15, 730)
    for c in ['code_min', 'coef_min', 'tariff_min']:
        continuous &= p[c].eq(prev[c])
    p['run'] = (~continuous).cumsum()
    p['level'] = np.log1p(p.monthly_min.where(eligible))
    g = p.groupby('run', sort=False)

    def rolling(field, stat):
        r = getattr(g[field].rolling(3, min_periods=3), stat)()
        return r.reset_index(level=0, drop=True).reindex(p.index)

    post = rolling('level', 'mean')
    prior = post.groupby(p.run, sort=False).shift(3)
    highest_post = rolling('level', 'max')
    delta = post - prior
    valid = delta.notna()
    supported = valid & prior.ge(np.log(11.))
    p['change'] = delta
    p['valid_window'] = valid.astype('int32')
    # The ratio is between geometric means of (1 + monthly usage), not an
    # unsmoothed percentage. Requiring baseline usage >=10 limits tiny baselines.
    p['half'] = delta.le(-np.log(2.)).astype('float64').where(supported)
    p['quarter'] = delta.le(-np.log(4.)).astype('float64').where(supported)
    p['sustained'] = highest_post.le(prior - np.log(2.)).astype('float64').where(supported)
    p['zero_after'] = highest_post.eq(0).astype('float64').where(supported)
    latest = p.date.eq(p.groupby(keys, sort=False).date.transform('max'))
    p['latest_change'] = delta.where(latest)
    p['latest_sustained'] = p.sustained.where(latest)
    last = p.groupby(['cid', 'kind'], sort=False).date.transform('max')
    recent = p.date.ge(last - pd.Timedelta(days=365))
    p['recent_change'] = delta.where(recent)
    p['recent_half'] = p.half.where(recent)
    p['recent_sustained'] = p.sustained.where(recent)
    p['drop_age'] = ((last - p.date).dt.total_seconds() / 86400).where(p.half.eq(1))
    p['drop_baseline'] = prior.where(p.half.eq(1))
    p['drop_post'] = post.where(p.half.eq(1))
    first_date = p.groupby('run', sort=False).date.shift(5)
    p['span'] = ((p.date - first_date).dt.total_seconds() / 86400).where(valid)
    agg = dict(observed_days=('date', 'size'), eligible_days=('eligible', 'sum'),
        ambiguous_day_share=('ambiguous', 'mean'), valid_windows=('valid_window', 'sum'),
        log_change_min=('change', 'min'), log_change_mean=('change', 'mean'),
        log_change_std=('change', 'std'), log_change_max=('change', 'max'),
        half_drop_share=('half', 'mean'), quarter_drop_share=('quarter', 'mean'),
        sustained_half_share=('sustained', 'mean'), all_zero_after_positive_share=('zero_after', 'mean'),
        latest_log_change_mean=('latest_change', 'mean'), latest_log_change_min=('latest_change', 'min'),
        latest_sustained_half_share=('latest_sustained', 'mean'),
        recent365_log_change_min=('recent_change', 'min'), recent365_half_drop_share=('recent_half', 'mean'),
        recent365_sustained_half_share=('recent_sustained', 'mean'),
        last_half_drop_age_days=('drop_age', 'min'), drop_baseline_log_mean=('drop_baseline', 'mean'),
        drop_post_log_mean=('drop_post', 'mean'), six_bill_span_days_mean=('span', 'mean'))
    frames = []
    for k, label in [(0, 'ELEC'), (1, 'GAZ')]:
        f = p.loc[p.kind.eq(k)].groupby('cid', sort=False).agg(**agg).reindex(np.arange(len(index)))
        f[COUNTS] = f[COUNTS].fillna(0)
        f['windows_per_eligible_day'] = f.valid_windows / f.eligible_days.where(f.eligible_days.gt(0))
        f = f[FIELDS]
        f.index = index
        f.columns = [f'{label}_v88_persistent_usage_{c}' for c in f]
        frames.append(f)
    result = pd.concat(frames, axis=1).replace([np.inf, -np.inf], np.nan).astype('float32')
    assert result.shape == (len(index), 2 * len(FIELDS)) and result.index.equals(index)
    return result


def additions():
    from corrected_date_features_v32 import additions as corrected
    del_source = corrected()  # Validate the immutable upstream inputs and recipe even on cache hits.
    del del_source
    upstream = BASE / 'outputs/v32_corrected_dates'
    metadata = upstream / 'derived_inputs.json'
    manifest = json.loads(metadata.read_text(encoding='utf-8'))
    files = {s: upstream / f'input_view/{s}/invoice_{s}.csv' for s in ['train', 'test']}
    for s, path in files.items():
        assert digest(path) == manifest['dataset'][s]['sha256']
    clients = {s: BASE / s / f'client_{s}.csv' for s in files}
    spec = dict(code_sha256=digest(__file__), corrected_input_manifest_sha256=digest(metadata),
        invoice_inputs={s: manifest['dataset'][s]['sha256'] for s in files},
        client_inputs={s: digest(path) for s, path in clients.items()},
        versions=dict(pandas=pd.__version__, numpy=np.__version__), labels_read=False,
        windows='Two disjoint, consecutive three-bill log1p(monthly usage) means in the same stable meter run',
        stable_run='Client + type + positive meter ID; same code/coefficient/tariff; gap 15..730 days; valid unambiguous bills',
        periods='Monthly usage uses a declared period of 1..24 months; same-day conflicting values break runs',
        drop_thresholds='Smoothed geometric ratios 1/2 and 1/4, baseline geometric monthly usage >=10',
        fields=FIELDS)
    OUT.mkdir(parents=True, exist_ok=True)
    cache, guard = OUT / 'features.pkl', OUT / 'feature_manifest.json'
    if cache.exists():
        saved = json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification'] == spec and saved['features_sha256'] == digest(cache)
        return pd.read_pickle(cache)
    ids = pd.concat([pd.read_csv(path, usecols=['client_id']) for path in clients.values()], ignore_index=True).client_id
    index = pd.Index(ids, name='client_id')
    assert len(index) == 193562 and index.is_unique
    cols = ['client_id', 'counter_type', 'counter_number', 'invoice_date', 'months_number',
            'counter_code', 'counter_coefficient', 'tarif_type'] + [f'consommation_level_{i}' for i in range(1, 5)]
    parts = []
    for split, path in files.items():
        carry, seen = None, set()
        for n, chunk in enumerate(pd.read_csv(path, usecols=cols, dtype={'counter_number': 'string'}, chunksize=200000), 1):
            d = pd.concat([carry, chunk], ignore_index=True) if carry is not None else chunk
            blocks = d.loc[d.client_id.ne(d.client_id.shift()), 'client_id'].tolist()
            assert len(blocks) == len(set(blocks)) and not seen.intersection(blocks)
            last = d.client_id.iloc[-1]
            done, carry = d.loc[d.client_id.ne(last)], d.loc[d.client_id.eq(last)].copy()
            if len(done):
                complete = pd.Index(done.client_id.drop_duplicates(), name='client_id')
                parts.append(from_records(done, complete))
                seen.update(complete)
            print(f'Persistent usage: {split} batch {n}, {len(seen)} customers', flush=True)
            del chunk, d, done
            gc.collect()
        if carry is not None and len(carry):
            complete = pd.Index(carry.client_id.drop_duplicates(), name='client_id')
            assert not seen.intersection(complete)
            parts.append(from_records(carry, complete))
            seen.update(complete)
        assert seen == set(pd.read_csv(clients[split], usecols=['client_id']).client_id)
    result = pd.concat(parts).reindex(index)
    assert result.shape == (193562, 2 * len(FIELDS)) and result.index.is_unique
    assert not np.isinf(result.to_numpy()).any()
    temporary = OUT / 'features.pkl.part'
    result.to_pickle(temporary)
    temporary.replace(cache)
    saved = dict(specification=spec, shape=list(result.shape), columns=list(result.columns),
                 features_sha256=digest(cache),
                 clients_with_valid_windows={kind: int(result[f'{kind}_v88_persistent_usage_valid_windows'].gt(0).sum()) for kind in ['ELEC', 'GAZ']})
    guard.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Persistent usage features saved: ' + str(result.shape), flush=True)
    return result


if __name__ == '__main__':
    additions()
