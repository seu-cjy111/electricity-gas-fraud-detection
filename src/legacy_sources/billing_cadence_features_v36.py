"""在已核验的日期副本上描述标注账期与实际账单间隔；不读取目标。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v36_billing_cadence'
VIEW=BASE/'outputs/v32_corrected_dates/input_view'
AGG=dict(observed_days=('valid','size'),valid_pairs=('valid','sum'),
         valid_pair_share=('valid_share','mean'),ambiguous_day_share=('ambiguous','mean'),
         error_abs_days_mean=('absolute','mean'),error_abs_days_median=('absolute','median'),
         error_abs_days_max=('absolute','max'),error_signed_days_mean=('signed','mean'),
         elapsed_vs_declared_median=('ratio','median'),elapsed_vs_declared_min=('ratio','min'),
         elapsed_vs_declared_max=('ratio','max'),error_over31_share=('over31','mean'),
         error_over61_share=('over61','mean'),recent_error_abs_days_mean=('recent','mean'),
         latest_error_abs_days_mean=('latest','mean'),error_over31_streak_max=('streak','max'))
COUNTS=['observed_days','valid_pairs','error_over31_streak_max']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        for b in iter(lambda:file.read(4*1024*1024),b''):
            h.update(b)
    return h.hexdigest()


def from_records(data,index):
    mapping=pd.Series(np.arange(len(index),dtype='int32'),index=index)
    cid=data.client_id.map(mapping)
    assert cid.notna().all()
    meter=data.counter_number.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    date=pd.to_datetime(data.invoice_date,format='%Y-%m-%d',errors='coerce')
    kind=data.counter_type.map({'ELEC':0,'GAZ':1})
    good=date.notna()&pd.to_numeric(meter,errors='coerce').gt(0)&kind.notna()
    p=pd.DataFrame(dict(cid=cid.loc[good].to_numpy(dtype='int32'),kind=kind.loc[good].to_numpy(dtype='int8'),
                       meter=meter.loc[good].astype('category').cat.codes.to_numpy(dtype='int32'),
                       date=date.loc[good].to_numpy()))
    for source,target in [('months_number','period'),('counter_code','code'),
                          ('counter_coefficient','coef'),('tarif_type','tariff')]:
        p[target]=pd.to_numeric(data.loc[good,source],errors='coerce').to_numpy(dtype='float64')
    keys=['cid','kind','meter']
    aggs={'rows':('period','size')}
    for c in ['period','code','coef','tariff']:
        for stat in ['min','max','count']:
            aggs[c+'_'+stat]=(c,stat)
    p=p.groupby(keys+['date'],sort=False,as_index=False).agg(**aggs).sort_values(keys+['date'],kind='stable')
    unambiguous=np.ones(len(p),dtype=bool)
    for c in ['period','code','coef','tariff']:
        unambiguous &= p[c+'_min'].eq(p[c+'_max'])&p[c+'_count'].eq(p.rows)&np.isfinite(p[c+'_min'])
    p['unambiguous']=unambiguous
    p['ambiguous']=(~unambiguous).astype('float64')
    previous=p.groupby(keys,sort=False)[['date','code_min','coef_min','tariff_min','unambiguous']].shift()
    days=(p.date-previous.date).dt.total_seconds()/86400
    valid=p.unambiguous&previous.unambiguous.eq(True)&days.between(15,730)&p.period_min.between(1,24)
    for c in ['code_min','coef_min','tariff_min']:
        valid &= p[c].eq(previous[c])
    expected=p.period_min*(365.25/12)
    p['valid']=valid.astype('float64')
    p['valid_share']=p.valid.where(previous.date.notna())
    p['signed']=(days-expected).where(valid)
    p['absolute']=p.signed.abs()
    p['ratio']=(days/expected).where(valid)
    p['over31']=p.absolute.gt(31).astype('float64').where(valid)
    p['over61']=p.absolute.gt(61).astype('float64').where(valid)
    latest_observed=p.groupby(['cid','kind'],sort=False).date.transform('max')
    p['recent']=p.absolute.where(p.date.ge(latest_observed-pd.Timedelta(days=365)))
    latest_valid=p.date.where(valid).groupby([p.cid,p.kind],sort=False).transform('max')
    p['latest']=p.absolute.where(p.date.eq(latest_valid))
    abnormal=(valid&p.absolute.gt(31)).fillna(False)
    boundary=p.cid.ne(p.cid.shift())|p.kind.ne(p.kind.shift())|p.meter.ne(p.meter.shift())|abnormal.ne(abnormal.shift())
    p['streak']=abnormal.astype('int32').groupby(boundary.cumsum(),sort=False).transform('sum')
    frames=[]
    for k,label in [(0,'ELEC'),(1,'GAZ')]:
        f=p.loc[p.kind.eq(k)].groupby('cid',sort=False).agg(**AGG).reindex(np.arange(len(index)))
        f[COUNTS]=f[COUNTS].fillna(0)
        f.index=index
        f.columns=[f'{label}_v36_billing_cadence_{c}' for c in f]
        frames.append(f)
    result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.shape==(len(index),32) and result.index.is_unique
    return result


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    manifest=BASE/'outputs/v32_corrected_dates/feature_manifest.json'
    date_spec=json.loads(manifest.read_text(encoding='utf-8'))
    specification=dict(code_sha256=digest(__file__),corrected_date_manifest_sha256=digest(manifest),
        corrected_date_features_sha256=date_spec['features_sha256'],
        versions=dict(pandas=pd.__version__,numpy=np.__version__),pair_days=[15,730],period_months=[1,24],
        days_per_month=365.25/12,requires_stable_code_coefficient_tariff=True,
        inputs={f'{s}/invoice_{s}.csv':dict(size=(VIEW/s/f'invoice_{s}.csv').stat().st_size,
             mtime_ns=(VIEW/s/f'invoice_{s}.csv').stat().st_mtime_ns) for s in ['train','test']})
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    ids=pd.concat([pd.read_csv(BASE/s/f'client_{s}.csv',usecols=['client_id']) for s in ['train','test']],ignore_index=True).client_id
    index=pd.Index(ids,name='client_id')
    assert index.is_unique and len(index)==193562
    cols=['client_id','counter_type','counter_number','invoice_date','months_number','counter_code','counter_coefficient','tarif_type']
    parts=[]
    for split in ['train','test']:
        invoice=VIEW/split/f'invoice_{split}.csv'
        derived=json.loads((BASE/'outputs/v32_corrected_dates/derived_inputs.json').read_text(encoding='utf-8'))
        assert digest(invoice)==derived['dataset'][split]['sha256']
        seen=set()
        carry=None
        for n,chunk in enumerate(pd.read_csv(invoice,usecols=cols,dtype={'counter_number':'string'},chunksize=400000),1):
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
            print(f'标注账期与实际间隔 {split} 第{n}批',flush=True)
            del chunk,d,done
            gc.collect()
        if carry is not None and len(carry):
            complete=pd.Index(carry.client_id.drop_duplicates(),name='client_id')
            assert not seen.intersection(complete)
            parts.append(from_records(carry,complete))
            seen.update(complete)
        assert seen==set(pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id']).client_id)
    result=pd.concat(parts).reindex(index)
    assert result.shape==(193562,32) and result.index.is_unique and not np.isinf(result.to_numpy()).any()
    result.to_pickle(cache)
    guard.write_text(json.dumps(dict(specification=specification,features_sha256=digest(cache),shape=list(result.shape),
        note='账期只是近似比较，不把残差直接解释为欺诈。不读取目标；没有有效配对时统计量保留缺失，计数为0。'),ensure_ascii=False,indent=2),encoding='utf-8')
    return result


if __name__=='__main__':
    additions()
