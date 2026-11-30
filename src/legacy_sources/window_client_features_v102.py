"""Full-history, label-free aggregation of v101 transition windows to customers."""
from pathlib import Path
import gc,json,hashlib
import numpy as np
import pandas as pd
from bill_window_records_v101 import BASE,RAW,CLIENT_COLS,CATEGORICAL,digest,signed_log
OUT=BASE/'outputs/v102_window_client_features'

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
    from bill_window_features_v101 import additions as windows
    w=windows(p,f)
    output=[]
    recent_fields=['nbr98_log_local_deviation','nbr98_log_change_from_previous',
                   'win101_log_change_previous5_mean','win101_log_change_next5_mean']
    for fuel,name in [(0,'ELEC'),(1,'GAZ')]:
        mask=p.fuel.eq(fuel)
        ids=p.loc[mask,'cid']
        wf=w.loc[mask].copy()
        grouped=wf.groupby(ids,sort=False)
        stats=grouped.agg(['min','max','mean','std','last'])
        stats.columns=[c+'_'+s for c,s in stats.columns]
        dates=p.loc[mask,'date']
        last=dates.groupby(ids,sort=False).transform('max')
        age=(last-dates).dt.total_seconds()/86400
        recent=wf[recent_fields].where(age.le(365),np.nan,axis=0).groupby(ids,sort=False).agg(['min','mean'])
        recent.columns=[c+'_recent365_'+s for c,s in recent.columns]
        stats=stats.join(recent)
        drop=wf.win101_log_change_previous5_mean.le(-np.log(2))
        recovery=wf.win101_log_change_next5_mean.ge(np.log(2))
        eligible=wf.win101_log_change_previous5_mean.notna() & wf.win101_log_change_next5_mean.notna()
        event=pd.DataFrame({'drop_recovery_share':(drop & recovery).astype(float).where(eligible),
            'deep_dip_share':wf.nbr98_log_local_deviation.le(-np.log(2)).astype(float).where(wf.nbr98_log_local_deviation.notna()),
            'previous5_available_share':wf.win101_log_change_previous5_mean.notna().astype(float)},index=wf.index)
        stats=stats.join(event.groupby(ids,sort=False).mean())
        stats['last_drop_recovery_age_days']=age.where(drop & recovery & eligible).groupby(ids,sort=False).min()
        stats['window_count']=wf.win101_log_change_previous5_mean.notna().astype(int).groupby(ids,sort=False).sum()
        stats=stats.reindex(np.arange(len(clients)))
        stats.index=clients.index
        stats.columns=[name+'_v102_window_'+c for c in stats]
        output.append(stats)
    result=pd.concat(output,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.index.equals(clients.index) and result.columns.is_unique and 'target' not in result
    return result

def additions():
    from corrected_date_features_v32 import additions as corrected
    upstream_matrix=corrected()
    del upstream_matrix
    upstream=BASE/'outputs/v32_corrected_dates'
    metadata=upstream/'derived_inputs.json'
    manifest=json.loads(metadata.read_text(encoding='utf-8'))
    files={s:upstream/f'input_view/{s}/invoice_{s}.csv' for s in ['train','test']}
    clients={s:BASE/s/f'client_{s}.csv' for s in files}
    spec=dict(code_sha256=digest(__file__),upstream_manifest_sha256=digest(metadata),
        dependencies={p:digest(BASE/p) for p in ['bill_window_records_v101.py','bill_window_features_v101.py','bill_neighbor_features_v98.py']},
        invoice_inputs={s:digest(p) for s,p in files.items()},client_inputs={s:digest(p) for s,p in clients.items()},
        labels_read=False,scope='All available bills before any row sampling, separately by fuel; v101 stable-meter boundaries',
        versions=dict(pandas=pd.__version__,numpy=np.__version__))
    assert all(spec['invoice_inputs'][s]==manifest['dataset'][s]['sha256'] for s in files)
    OUT.mkdir(parents=True,exist_ok=True)
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==spec and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    parts=[]
    indices=[]
    for split,path in files.items():
        frame=pd.read_csv(clients[split],usecols=CLIENT_COLS).set_index('client_id')
        indices.extend(frame.index)
        carry,seen=None,set()
        for i,chunk in enumerate(pd.read_csv(path,usecols=RAW,dtype={'counter_number':'string'},chunksize=200000),1):
            d=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
            blocks=d.loc[d.client_id.ne(d.client_id.shift()),'client_id'].tolist()
            assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks)
            last=d.client_id.iloc[-1]
            done,carry=d.loc[d.client_id.ne(last)],d.loc[d.client_id.eq(last)].copy()
            if len(done):
                subset=frame.loc[done.client_id.drop_duplicates()]
                parts.append(from_records(done,subset))
                seen.update(subset.index)
            print(f'Window client features: {split} batch {i}, {len(seen)} customers',flush=True)
            del d,done,chunk
            gc.collect()
        if len(carry):
            subset=frame.loc[carry.client_id.drop_duplicates()]
            assert not seen.intersection(subset.index)
            parts.append(from_records(carry,subset));seen.update(subset.index)
        assert seen==set(frame.index)
    index=pd.Index(indices,name='client_id')
    result=pd.concat(parts).reindex(index)
    assert result.index.is_unique and len(result)==193562 and not np.isinf(result.to_numpy()).any()
    temporary=cache.with_suffix('.pkl.part');result.to_pickle(temporary);temporary.replace(cache)
    guard.write_text(json.dumps(dict(specification=spec,features_sha256=digest(cache),shape=list(result.shape),columns=list(result)),indent=2),encoding='utf-8')
    print(f'Client window features saved: {result.shape}',flush=True)
    return result

if __name__=='__main__':
    additions()


