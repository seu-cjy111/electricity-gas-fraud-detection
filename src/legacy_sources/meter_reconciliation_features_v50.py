"""Label-free billed-consumption versus meter-reading reconciliation summaries."""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v50_meter_reconciliation'
COUNTS=['valid_bill_count','mismatch_distinct_dates']
AGG=dict(valid_bill_count=('valid','sum'),valid_reading_share=('valid','mean'),
    mismatch_abs_relative_mean=('absolute','mean'),mismatch_signed_relative_mean=('signed','mean'),
    mismatch_abs_relative_max=('absolute','max'),mismatch_10pct_share=('over10','mean'),
    mismatch_50pct_share=('over50','mean'),billed_when_reading_flat_share=('billed_flat','mean'),
    reading_when_unbilled_share=('unbilled','mean'),adjusted_mismatch_10pct_share=('adjusted_over10','mean'),
    adjusted_abs_relative_mean=('adjusted_absolute','mean'),coefficient_adjustment_gain=('adjustment_gain','mean'),
    latest_abs_relative_mean=('latest_absolute','mean'),recent365_abs_relative_mean=('recent_absolute','mean'),
    recent365_mismatch_10pct_share=('recent_over10','mean'),mismatch_distinct_dates=('mismatch_date','nunique'))


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def from_records(data,index):
    index=pd.Index(index,name='client_id')
    assert index.is_unique and 'target' not in data
    cid=data.client_id.map(pd.Series(np.arange(len(index),dtype='int32'),index=index))
    assert cid.notna().all()
    kind=data.counter_type.map({'ELEC':0,'GAZ':1})
    selected=kind.notna()
    p=pd.DataFrame(dict(cid=cid[selected].to_numpy(dtype='int32'),kind=kind[selected].to_numpy(dtype='int8'),
        date=pd.to_datetime(data.loc[selected,'invoice_date'],format='%Y-%m-%d',errors='coerce').to_numpy()))
    numbers={c:pd.to_numeric(data.loc[selected,c],errors='coerce').to_numpy(dtype='float64')
        for c in ['old_index','new_index','counter_coefficient']+[f'consommation_level_{i}' for i in range(1,5)]}
    old,new=numbers['old_index'],numbers['new_index']
    levels=np.column_stack([numbers[f'consommation_level_{i}'] for i in range(1,5)])
    total=levels.sum(axis=1)
    span=new-old
    valid=np.isfinite(old)&np.isfinite(new)&np.isfinite(levels).all(axis=1)&(levels>=0).all(axis=1)
    valid &= (old>=0)&(new>=old)&(new<2**53)&(total<2**53)
    p['valid']=valid
    p['signed']=pd.Series((total-span)/(total+span+1),index=p.index).where(valid)
    p['absolute']=p.signed.abs()
    p['over10']=p.absolute.gt(.1).astype('float64').where(valid)
    p['over50']=p.absolute.gt(.5).astype('float64').where(valid)
    p['billed_flat']=pd.Series((span==0)&(total>0),index=p.index).astype('float64').where(valid)
    p['unbilled']=pd.Series((span>0)&(total==0),index=p.index).astype('float64').where(valid)
    coef=numbers['counter_coefficient']
    with np.errstate(over='ignore',invalid='ignore',divide='ignore'):
        scaled=span*coef
        adjusted=(total-scaled)/(total+scaled+1)
    adjusted_valid=valid&np.isfinite(coef)&(coef>0)&np.isfinite(scaled)&np.isfinite(adjusted)
    p['adjusted_absolute']=pd.Series(np.abs(adjusted),index=p.index).where(adjusted_valid)
    p['adjusted_over10']=p.adjusted_absolute.gt(.1).astype('float64').where(adjusted_valid)
    p['adjustment_gain']=p.absolute-p.adjusted_absolute
    last=p.groupby(['cid','kind'],sort=False).date.transform('max')
    recent=p.date.ge(last-pd.Timedelta(days=365))
    p['latest_absolute']=p.absolute.where(p.date.eq(last))
    p['recent_absolute']=p.absolute.where(recent)
    p['recent_over10']=p.over10.where(recent)
    p['mismatch_date']=p.date.where(p.over10.eq(1))
    frames=[]
    for k,label in [(0,'ELEC'),(1,'GAZ')]:
        f=p.loc[p.kind.eq(k)].groupby('cid',sort=False).agg(**AGG).reindex(np.arange(len(index)))
        f[COUNTS]=f[COUNTS].fillna(0)
        f.index=index
        f.columns=[f'{label}_v50_meter_reconciliation_{c}' for c in f]
        frames.append(f)
    result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.shape==(len(index),32)
    return result


def additions():
    root=BASE/'outputs/v32_corrected_dates'
    metadata=root/'derived_inputs.json'
    upstream=json.loads(metadata.read_text(encoding='utf-8'))
    files={s:root/f'input_view/{s}/invoice_{s}.csv' for s in ['train','test']}
    for s,path in files.items():
        assert digest(path)==upstream['dataset'][s]['sha256']
    spec=dict(code_sha256=digest(__file__),corrected_input_manifest_sha256=digest(metadata),
        invoice_inputs={s:upstream['dataset'][s]['sha256'] for s in files},
        client_inputs={s:dict(size=(BASE/s/f'client_{s}.csv').stat().st_size,
            mtime_ns=(BASE/s/f'client_{s}.csv').stat().st_mtime_ns) for s in files},
        versions=dict(pandas=pd.__version__,numpy=np.__version__),labels_read=False,
        formulas=dict(relative='(billed - (new-old))/(billed + (new-old) + 1)',
            adjusted='Use (new-old)*coefficient as comparison, only with a finite positive coefficient'),
        interpretation='Record-level reconciliation patterns, not assertions about fraud. No inference about the physical units of a coefficient is required.')
    OUT.mkdir(parents=True,exist_ok=True)
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==spec and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    ids=pd.concat([pd.read_csv(BASE/s/f'client_{s}.csv',usecols=['client_id']) for s in files],ignore_index=True).client_id
    index=pd.Index(ids,name='client_id')
    assert len(index)==193562 and index.is_unique
    cols=['client_id','counter_type','invoice_date','old_index','new_index','counter_coefficient']+[f'consommation_level_{i}' for i in range(1,5)]
    parts=[]
    for s,path in files.items():
        carry=None
        seen=set()
        for n,chunk in enumerate(pd.read_csv(path,usecols=cols,chunksize=200000),1):
            d=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
            blocks=d.loc[d.client_id.ne(d.client_id.shift()),'client_id'].tolist()
            assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks)
            last=d.client_id.iloc[-1]
            done=d.loc[d.client_id.ne(last)]
            carry=d.loc[d.client_id.eq(last)].copy()
            if len(done):
                complete=pd.Index(done.client_id.drop_duplicates(),name='client_id')
                parts.append(from_records(done,complete))
                seen.update(complete)
            print(f'Reconciliation: {s} batch {n}, {len(seen)} customers',flush=True)
            del chunk,d,done
            gc.collect()
        if carry is not None and len(carry):
            complete=pd.Index(carry.client_id.drop_duplicates(),name='client_id')
            assert not seen.intersection(complete)
            parts.append(from_records(carry,complete))
            seen.update(complete)
        assert seen==set(pd.read_csv(BASE/s/f'client_{s}.csv',usecols=['client_id']).client_id)
    result=pd.concat(parts).reindex(index)
    assert result.shape==(193562,32) and result.index.is_unique and not np.isinf(result.to_numpy()).any()
    result.to_pickle(cache)
    guard.write_text(json.dumps(dict(specification=spec,shape=list(result.shape),columns=list(result.columns),
        features_sha256=digest(cache)),indent=2),encoding='utf-8')
    print('Reconciliation features saved: '+str(result.shape),flush=True)
    return result


if __name__=='__main__':
    additions()
