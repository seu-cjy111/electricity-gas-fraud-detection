"""Positive, unambiguous meter-reading plateaus; labels are never read."""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v46_flat_reading_features'
FIELDS=['eligible_day_count','positive_flat_share','flat_threeplus_share',
        'max_run_count','max_run_days','latest_flat_meter_share',
        'latest_run_count_max','latest_run_days_max','recent365_flat_share',
        'recent365_long_share','latest_flat_age_days','preflat_positive_span_mean',
        'preflat_positive_span_max','flat_after_usage_share']
ZERO=['eligible_day_count','max_run_count','max_run_days','latest_run_count_max','latest_run_days_max']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def from_records(data,index):
    index=pd.Index(index,name='client_id')
    assert index.is_unique and 'target' not in data
    cid=data.client_id.map(pd.Series(np.arange(len(index),dtype='int32'),index=index))
    assert cid.notna().all()
    meter=data.counter_number.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    date=pd.to_datetime(data.invoice_date,format='%Y-%m-%d',errors='coerce')
    kind=data.counter_type.map({'ELEC':0,'GAZ':1})
    good=date.notna()&pd.to_numeric(meter,errors='coerce').gt(0)&kind.notna()
    p=pd.DataFrame(dict(cid=cid.loc[good].to_numpy(dtype='int32'),
        kind=kind.loc[good].to_numpy(dtype='int8'),
        meter=meter.loc[good].astype('category').cat.codes.to_numpy(dtype='int32'),
        date=date.loc[good].to_numpy()))
    for source,target in [('old_index','old'),('new_index','new'),('counter_code','code'),
                          ('counter_coefficient','coef'),('tarif_type','tariff')]:
        p[target]=pd.to_numeric(data.loc[good,source],errors='coerce').to_numpy(dtype='float64')
    keys=['cid','kind','meter']
    aggs={'rows':('old','size')}
    for col in ['old','new','code','coef','tariff']:
        for stat in ['min','max','count']:
            aggs[col+'_'+stat]=(col,stat)
    p=p.groupby(keys+['date'],sort=False,as_index=False).agg(**aggs)
    p=p.sort_values(keys+['date'],kind='stable')
    eligible=pd.Series(True,index=p.index)
    for col in ['old','new','code','coef','tariff']:
        eligible &= p[col+'_min'].eq(p[col+'_max'])&p[col+'_count'].eq(p.rows)&np.isfinite(p[col+'_min'])
    # Values above the exact float64 integer range must not become artificial ties.
    eligible &= p.old_min.gt(0)&p.new_min.ge(p.old_min)&p.new_min.lt(2**53)&p.coef_min.gt(0)
    p['eligible']=eligible
    p['span']=p.new_min-p.old_min
    p['flat']=eligible&p.span.eq(0)
    prev=p.groupby(keys,sort=False)[['date','new_min','span','code_min','coef_min','tariff_min','eligible','flat']].shift()
    days=(p.date-prev.date).dt.total_seconds()/86400
    pair=eligible&prev.eligible.eq(True)&days.between(1,730)&p.old_min.eq(prev.new_min)
    for col in ['code_min','coef_min','tariff_min']:
        pair &= p[col].eq(prev[col])
    continuation=p.flat&prev.flat.eq(True)&pair
    run=(~continuation).cumsum()
    p['run_count']=p.flat.astype('int32').groupby(run,sort=False).transform('sum')
    start=p.date.groupby(run,sort=False).transform('min')
    end=p.date.groupby(run,sort=False).transform('max')
    p['run_days']=((end-start).dt.total_seconds()/86400).where(p.flat,0.)
    p['long']=p.flat&p.run_count.ge(3)
    last=p.groupby(['cid','kind'],sort=False).date.transform('max')
    recent=p.date.ge(last-pd.Timedelta(days=365))
    meter_last=p.groupby(keys,sort=False).date.transform('max')
    latest=p.date.eq(meter_last)
    p['flat_ratio']=p.flat.astype('float64').where(eligible)
    p['long_ratio']=p.long.astype('float64').where(eligible)
    p['latest_flat']=p.flat_ratio.where(latest)
    p['latest_count']=p.run_count.where(latest,0)
    p['latest_days']=p.run_days.where(latest,0)
    p['recent_flat']=p.flat_ratio.where(recent)
    p['recent_long']=p.long_ratio.where(recent)
    p['flat_age']=((last-p.date).dt.total_seconds()/86400).where(p.flat)
    working=pair&prev.span.gt(0)
    p['preflat_span']=prev.span.where(p.flat&working)
    p['after_usage']=(p.flat&working).astype('float64').where(pair)
    agg=dict(eligible_day_count=('eligible','sum'),positive_flat_share=('flat_ratio','mean'),
        flat_threeplus_share=('long_ratio','mean'),max_run_count=('run_count','max'),
        max_run_days=('run_days','max'),latest_flat_meter_share=('latest_flat','mean'),
        latest_run_count_max=('latest_count','max'),latest_run_days_max=('latest_days','max'),
        recent365_flat_share=('recent_flat','mean'),recent365_long_share=('recent_long','mean'),
        latest_flat_age_days=('flat_age','min'),preflat_positive_span_mean=('preflat_span','mean'),
        preflat_positive_span_max=('preflat_span','max'),flat_after_usage_share=('after_usage','mean'))
    frames=[]
    for k,label in [(0,'ELEC'),(1,'GAZ')]:
        f=p.loc[p.kind.eq(k)].groupby('cid',sort=False).agg(**agg).reindex(np.arange(len(index)))
        f[ZERO]=f[ZERO].fillna(0)
        f=f[FIELDS]
        f.index=index
        f.columns=[f'{label}_v46_flat_reading_{c}' for c in f]
        frames.append(f)
    result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.shape==(len(index),28) and result.columns.is_unique
    return result


def additions():
    upstream=BASE/'outputs/v32_corrected_dates'
    metadata=upstream/'derived_inputs.json'
    manifest=json.loads(metadata.read_text(encoding='utf-8'))
    files={split:upstream/f'input_view/{split}/invoice_{split}.csv' for split in ['train','test']}
    for split,path in files.items():
        assert digest(path)==manifest['dataset'][split]['sha256'],'Corrected invoice content changed'
    spec=dict(code_sha256=digest(__file__),corrected_input_manifest_sha256=digest(metadata),
        inputs={split:dict(path=path.relative_to(BASE).as_posix(),sha256=manifest['dataset'][split]['sha256'])
                for split,path in files.items()},
        client_inputs={s:dict(size=(BASE/s/f'client_{s}.csv').stat().st_size,
            mtime_ns=(BASE/s/f'client_{s}.csv').stat().st_mtime_ns) for s in files},
        versions=dict(pandas=pd.__version__,numpy=np.__version__),max_gap_days=730,
        exclusions='Nonpositive indices, backwards readings, ambiguous same-day values, unsafe float integers, nonpositive coefficient',
        fields=FIELDS,labels_read=False)
    OUT.mkdir(parents=True,exist_ok=True)
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==spec and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    ids=pd.concat([pd.read_csv(BASE/s/f'client_{s}.csv',usecols=['client_id']) for s in files],ignore_index=True).client_id
    index=pd.Index(ids,name='client_id')
    assert len(index)==193562 and index.is_unique
    cols=['client_id','counter_type','counter_number','invoice_date','counter_code','tarif_type',
          'counter_coefficient','old_index','new_index']
    parts=[]
    for split,path in files.items():
        carry=None
        seen=set()
        for n,chunk in enumerate(pd.read_csv(path,usecols=cols,dtype={'counter_number':'string'},chunksize=200000),1):
            d=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
            blocks=d.loc[d.client_id.ne(d.client_id.shift()),'client_id'].tolist()
            assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks),'Noncontiguous customer records'
            last=d.client_id.iloc[-1]
            done=d.loc[d.client_id.ne(last)]
            carry=d.loc[d.client_id.eq(last)].copy()
            if len(done):
                complete=pd.Index(done.client_id.drop_duplicates(),name='client_id')
                parts.append(from_records(done,complete))
                seen.update(complete)
            print(f'Positive-index plateaus: {split} batch {n}, {len(seen)} customers',flush=True)
            del chunk,d,done
            gc.collect()
        if carry is not None and len(carry):
            complete=pd.Index(carry.client_id.drop_duplicates(),name='client_id')
            assert not seen.intersection(complete)
            parts.append(from_records(carry,complete))
            seen.update(complete)
        expected=pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id']).client_id
        assert seen==set(expected)
    result=pd.concat(parts).reindex(index)
    assert result.shape==(193562,28) and result.index.is_unique and not np.isinf(result.to_numpy()).any()
    result.to_pickle(cache)
    guard.write_text(json.dumps(dict(specification=spec,shape=list(result.shape),columns=list(result.columns),
        features_sha256=digest(cache),note='Unlabelled historical sequences only. A plateau is an observation, not a fraud label.'),indent=2),encoding='utf-8')
    print(f'Positive-index plateau matrix saved: {result.shape}',flush=True)
    return result


if __name__=='__main__':
    additions()
