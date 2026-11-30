"""Bounded, label-free invoice inputs for a customer-disjoint modelling probe."""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
OUT = BASE/'outputs/v122_window_records'
CLIENT_COLS = ['client_id', 'region', 'disrict', 'client_catg', 'creation_date']
RAW = ['client_id', 'invoice_date', 'counter_type', 'counter_number', 'months_number',
       'tarif_type', 'counter_statue', 'counter_code', 'reading_remarque', 'counter_coefficient',
       'old_index', 'new_index'] + [f'consommation_level_{i}' for i in range(1, 5)]
CATEGORICAL = ['fuel', 'tarif_type', 'counter_statue', 'counter_code', 'reading_remarque',
               'client_region', 'client_category', 'client_district', 'invoice_month']


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(4*1024*1024), b''):
            h.update(b)
    return h.hexdigest()


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def from_records(data, clients):
    assert 'target' not in data and 'target' not in clients
    assert clients.index.is_unique and clients.index.name == 'client_id'
    lookup = pd.Series(np.arange(len(clients), dtype='int32'), index=clients.index)
    cid = data.client_id.map(lookup)
    assert cid.notna().all()
    fuel = data.counter_type.map({'ELEC': 0, 'GAZ': 1})
    assert fuel.notna().all(), 'A new fuel requires a separately versioned sampling recipe'
    p = pd.DataFrame(dict(cid=cid.to_numpy(dtype='int32'), fuel=fuel.to_numpy(dtype='int8'),
        date=pd.to_datetime(data.invoice_date, format='%Y-%m-%d', errors='coerce').to_numpy(),
        meter=data.counter_number.astype('string').str.strip().str.replace(r'\.0$', '', regex=True).to_numpy()))
    for c in [x for x in RAW if x not in ['client_id', 'invoice_date', 'counter_type', 'counter_number']]:
        p[c] = pd.to_numeric(data[c], errors='coerce').to_numpy(dtype='float64')
    p['tie'] = pd.util.hash_pandas_object(data[RAW].astype('string'), index=False).to_numpy(dtype='uint64')
    p = p.sort_values(['cid', 'fuel', 'date', 'tie'], kind='stable').reset_index(drop=True)
    keys = ['cid', 'fuel']
    g = p.groupby(keys, sort=False)
    count = g.cid.transform('size')
    position = g.cumcount()
    f = p[CATEGORICAL[:5]].copy()
    for source, name in [('region', 'client_region'), ('client_catg', 'client_category'), ('disrict', 'client_district')]:
        f[name] = pd.to_numeric(clients.iloc[p.cid.to_numpy()][source], errors='coerce').to_numpy()
    created = pd.to_datetime(clients.creation_date, format='%d/%m/%Y', errors='coerce')
    invoice_created = pd.Series(created.iloc[p.cid.to_numpy()].to_numpy(), index=p.index)
    f['creation_year'] = invoice_created.dt.year
    f['creation_month'] = invoice_created.dt.month
    f['invoice_year'] = p.date.dt.year
    f['invoice_month'] = p.date.dt.month
    f['invoice_dayofyear'] = p.date.dt.dayofyear
    f['account_age_days'] = (p.date-invoice_created).dt.total_seconds()/86400
    f['days_to_last'] = (g.date.transform('max')-p.date).dt.total_seconds()/86400
    f['days_since_first'] = (p.date-g.date.transform('min')).dt.total_seconds()/86400
    f['observation_fraction'] = position/(count-1).where(count.gt(1))
    f['log_bill_count'] = np.log1p(count)
    f['log_meter_bill_count'] = np.log1p(p.groupby(keys+['meter'], sort=False).cid.transform('size'))
    levels = p[[f'consommation_level_{i}' for i in range(1, 5)]]
    valid = levels.notna().all(axis=1) & levels.ge(0).all(axis=1)
    total = levels.sum(axis=1, min_count=4).where(valid)
    monthly = total/p.months_number.where(p.months_number.between(1, 24))
    f['months_number'] = p.months_number
    f['log_coefficient'] = signed_log(p.counter_coefficient)
    f['log_total'] = np.log1p(total)
    f['log_monthly'] = np.log1p(monthly)
    for i in range(1, 5):
        f[f'log_level_{i}'] = signed_log(p[f'consommation_level_{i}'])
    f['high_tier_share'] = levels.iloc[:, 1:].sum(axis=1, min_count=3)/total.where(total.gt(0))
    f['zero_usage'] = total.eq(0).astype('float32').where(total.notna())
    f['invalid_period'] = (~p.months_number.between(1, 24)).astype('float32')
    f['log_old_index'] = signed_log(p.old_index)
    f['log_new_index'] = signed_log(p.new_index)
    span = p.new_index-p.old_index
    f['log_reading_span'] = signed_log(span)
    f['bill_reading_relative_gap'] = (total-span)/(total.abs()+span.abs()+1)
    average = f.log_monthly.groupby([p.cid, p.fuel], sort=False).transform('mean')
    f['client_fuel_mean_log_monthly'] = average
    f['relative_log_monthly'] = f.log_monthly-average
    for c in CATEGORICAL:
        f[c] = f[c].where(f[c].ge(0) & f[c].mod(1).eq(0))
    # Keep eight chronological anchors, four large same-meter changes, then
    # four status-change / reading-gap records from the remaining bills.
    # All selection scores use only supplied feature values, never labels.
    extent = (count-1).clip(lower=1)
    nearest = np.rint(np.rint(position*7/extent)*extent/7)
    keep = count.le(16) | position.eq(nearest)
    key_columns = ['cid','fuel']
    meter_keys = [p.cid,p.fuel,p.meter]
    previous_level = f.log_monthly.groupby(meter_keys,sort=False).shift()
    change = (f.log_monthly-previous_level).abs().fillna(-np.inf)
    previous_status = p.counter_statue.groupby(meter_keys,sort=False).shift()
    status_change = p.counter_statue.notna() & previous_status.notna() & p.counter_statue.ne(previous_status)
    discrepancy = f.bill_reading_relative_gap.abs().fillna(-1.)
    scores = [change, 2.*status_change.astype('float64')+discrepancy]
    for score in scores:
        ranking = p.loc[~keep,key_columns].copy()
        ranking['score'] = score.loc[~keep]
        ranking['row'] = ranking.index
        ranking = ranking.sort_values(key_columns+['score','row'],ascending=[True,True,False,True],kind='stable')
        chosen = ranking.groupby(key_columns,sort=False).head(4).row
        keep.loc[chosen] = True
    assert p.loc[keep].groupby(key_columns,sort=False).size().equals(count.groupby([p.cid,p.fuel],sort=False).first().clip(upper=16))
    from bill_coverage_selection_v121 import extend
    keep = extend(p,keep,32)
    rows = p.loc[keep, ['cid']].copy()
    rows['slot'] = rows.groupby('cid', sort=False).cumcount().astype('int8')
    assert rows.slot.between(0, 63).all()
    from bill_window_features_v101 import additions as neighbors
    f = pd.concat([f,neighbors(p,f)],axis=1)
    features = f.loc[keep].replace([np.inf, -np.inf], np.nan).astype('float32').reset_index(drop=True)
    assert 'client_id' not in features and 'counter_number' not in features and 'target' not in features
    return dict(features=features, cid=rows.cid.to_numpy(dtype='int32'), slot=rows.slot.to_numpy(dtype='int8'))


def load(split='train'):
    assert split in ['train', 'test']
    from corrected_date_features_v32 import additions as corrected
    upstream_matrix = corrected()
    del upstream_matrix
    upstream = BASE/'outputs/v32_corrected_dates'
    source = upstream/f'input_view/{split}/invoice_{split}.csv'
    client_file = BASE/split/f'client_{split}.csv'
    metadata = upstream/'derived_inputs.json'
    old = json.loads(metadata.read_text(encoding='utf-8'))
    assert digest(source) == old['dataset'][split]['sha256']
    spec = dict(code_sha256=digest(__file__), invoice_sha256=digest(source), client_sha256=digest(client_file),
        upstream_manifest_sha256=digest(metadata), pandas=pd.__version__, numpy=np.__version__,
        labels_read=False, maximum_bills_per_fuel=32, maximum_bills_per_client=64, selection_code_sha256=digest(BASE/"bill_coverage_selection_v121.py"),
        neighbor_code_sha256=digest(BASE/'bill_neighbor_features_v98.py'),
        window_code_sha256=digest(BASE/'bill_window_features_v101.py'),window_lengths=[3,5],
        neighbors='Same meter, unchanged code/coefficient/tariff, 15..730-day gap, no conflicting same-day records; before and after are available historical invoices',
        sampling='All original sixteen selected rows retained, then chronology-spaced remaining rows up to 32 per fuel; label-free deterministic ties',
        categorical=CATEGORICAL)
    OUT.mkdir(parents=True, exist_ok=True)
    cache, guard = OUT/f'{split}.pkl', OUT/f'{split}_manifest.json'
    if cache.exists():
        saved = json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification'] == spec and saved['cache_sha256'] == digest(cache)
        return pd.read_pickle(cache)
    clients = pd.read_csv(client_file, usecols=CLIENT_COLS).set_index('client_id')
    assert clients.index.is_unique
    all_lookup = pd.Series(np.arange(len(clients), dtype='int32'), index=clients.index)
    parts, ids, slots = [], [], []
    carry, seen = None, set()
    for n, chunk in enumerate(pd.read_csv(source, usecols=RAW, dtype={'counter_number':'string'}, chunksize=200000), 1):
        d = pd.concat([carry, chunk], ignore_index=True) if carry is not None else chunk
        blocks = d.loc[d.client_id.ne(d.client_id.shift()), 'client_id'].tolist()
        assert len(blocks) == len(set(blocks)) and not seen.intersection(blocks)
        last = d.client_id.iloc[-1]
        done, carry = d.loc[d.client_id.ne(last)], d.loc[d.client_id.eq(last)].copy()
        if len(done):
            subset = clients.loc[done.client_id.drop_duplicates()]
            block = from_records(done, subset)
            parts.append(block['features'])
            ids.append(all_lookup.loc[subset.index].to_numpy()[block['cid']])
            slots.append(block['slot'])
            seen.update(subset.index)
        print(f'Bill inputs: {split} batch {n}, {len(seen)} clients', flush=True)
        del chunk, d, done
        gc.collect()
    if carry is not None and len(carry):
        subset = clients.loc[carry.client_id.drop_duplicates()]
        assert not seen.intersection(subset.index)
        block = from_records(carry, subset)
        parts.append(block['features'])
        ids.append(all_lookup.loc[subset.index].to_numpy()[block['cid']])
        slots.append(block['slot'])
        seen.update(subset.index)
    assert seen == set(clients.index)
    result = dict(features=pd.concat(parts, ignore_index=True), cid=np.concatenate(ids).astype('int32'),
                  slot=np.concatenate(slots), client_index=clients.index)
    counts = np.bincount(result['cid'], minlength=len(clients))
    assert counts.min() >= 1 and counts.max() <= 64
    assert len(result['features']) == len(result['cid']) == len(result['slot'])
    temporary = cache.with_suffix('.pkl.part')
    pd.to_pickle(result, temporary)
    temporary.replace(cache)
    saved = dict(specification=spec, shape=list(result['features'].shape), clients=len(clients),
                 columns=list(result['features'].columns), cache_sha256=digest(cache))
    guard.write_text(json.dumps(saved, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Bill input matrix saved: {saved["shape"]}', flush=True)
    return result


if __name__ == '__main__':
    load()
