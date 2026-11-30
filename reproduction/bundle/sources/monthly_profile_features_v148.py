"""Calendar-shape features from explicit, approximate billing-period allocation."""
from pathlib import Path
import json,hashlib,gc
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parent;OUT=BASE/'outputs/v148_monthly_profiles'
VIEW=BASE/'outputs/v32_corrected_dates/input_view'
FIELDS=['observed_months','calendar_span_months','coverage_fraction','valid_invoice_fraction','mean_period_months','long_period_share',
    'overlap_fraction','active_meters_mean','log_monthly_mean','log_monthly_std','zero_month_share','calendar_seasons',
    'annual_amplitude','semiannual_amplitude','annual_cos','annual_sin','semiannual_cos','semiannual_sin','seasonal_entropy',
    'yoy_pair_count','yoy_mean','yoy_std','yoy_min','yoy_last_available','yoy_drop_share','autocorr1','autocorr6','autocorr12',
    'residual_support_share','residual_std','residual_low_share','residual_slope_per_year','recent12_residual_mean','prior12_residual_mean',
    'recent_vs_prior12_residual','recent6_residual_mean','prior6_residual_mean','recent_vs_prior6_residual','residual_low_run_max','latest_residual_low_run']+[f'season_offset_{m+1:02d}' for m in range(12)]
RAW=['client_id','counter_type','counter_number','invoice_date','months_number']+[f'consommation_level_{i}' for i in range(1,5)]
def sha(p):
    h=hashlib.sha256()
    with (BASE/p).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''):h.update(block)
    return h.hexdigest()


def monthly_records(data,index):
    """Uniform allocation over covered months; never zero-fill unobserved months."""
    assert 'target' not in data
    mapping=pd.Series(np.arange(len(index),dtype='int32'),index=index)
    cid=data.client_id.map(mapping);assert cid.notna().all()
    fuel=data.counter_type.map({'ELEC':0,'GAZ':1});date=pd.to_datetime(data.invoice_date,format='%Y-%m-%d',errors='coerce')
    period=pd.to_numeric(data.months_number,errors='coerce')
    levels=data[[f'consommation_level_{i}' for i in range(1,5)]].apply(pd.to_numeric,errors='coerce')
    energy=levels.sum(axis=1,min_count=4)
    meter=data.counter_number.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    good=fuel.notna()&date.notna()&period.between(1,24)&period.mod(1).eq(0)&levels.ge(0).all(axis=1)&np.isfinite(energy)&pd.to_numeric(meter,errors='coerce').gt(0)
    quality=pd.DataFrame(dict(cid=cid.to_numpy(dtype='int32'),fuel=fuel.to_numpy(),valid=good.astype('float32'),period=period.where(good),long=period.ge(6).astype('float32').where(good)))
    quality=quality.loc[quality.fuel.notna()].groupby(['cid','fuel'],sort=False).agg(valid_invoice_fraction=('valid','mean'),mean_period_months=('period','mean'),long_period_share=('long','mean'))
    if not good.any():return pd.DataFrame(columns=['cid','fuel','month','usage','meters','overlap']),quality
    ids=cid.loc[good].to_numpy(dtype='int32');fuels=fuel.loc[good].to_numpy(dtype='int8')
    periods=period.loc[good].to_numpy(dtype='int16');end=(date.loc[good].dt.year*12+date.loc[good].dt.month-1).to_numpy(dtype='int32')
    meters=pd.factorize(meter.loc[good],sort=False)[0].astype('int32');rate=(energy.loc[good].to_numpy(dtype='float64')/periods)
    pieces=[]
    for offset in range(int(periods.max())):
        take=np.flatnonzero(periods>offset)
        pieces.append(pd.DataFrame(dict(cid=ids[take],fuel=fuels[take],meter=meters[take],month=end[take]-offset,rate=rate[take])))
    cells=pd.concat(pieces,ignore_index=True).groupby(['cid','fuel','meter','month'],sort=False).rate.agg(['mean','size']).reset_index()
    cells['overlap']=(cells['size']>1).astype('float32')
    monthly=cells.groupby(['cid','fuel','month'],sort=False).agg(usage=('mean','sum'),meters=('meter','size'),overlap=('overlap','mean')).reset_index()
    assert not monthly.duplicated(['cid','fuel','month']).any() and monthly.usage.ge(0).all()
    return monthly,quality


def describe_months(monthly,quality,index):
    result=[]
    for fuel,name in [(0,'ELEC'),(1,'GAZ')]:
        q=quality.loc[quality.index.get_level_values('fuel')==fuel].droplevel('fuel')
        p=monthly.loc[monthly.fuel.eq(fuel)].sort_values(['cid','month'],kind='stable').copy()
        f=q.copy()
        if len(p):
            p['log']=np.log1p(p.usage);p['season']=p.month.mod(12).astype('int8');g=p.groupby('cid',sort=False)
            aggregate=g.agg(observed_months=('month','size'),first=('month','min'),last=('month','max'),
                log_monthly_mean=('log','mean'),log_monthly_std=('log','std'),overlap_fraction=('overlap','mean'),active_meters_mean=('meters','mean'))
            f=f.join(aggregate);f['calendar_span_months']=f['last']-f['first']+1;f['coverage_fraction']=f.observed_months/f.calendar_span_months
            f['zero_month_share']=p.usage.eq(0).groupby(p.cid).mean()
            seasons=p.groupby(['cid','season'],sort=False).agg(mean=('log','mean'),count=('log','size'),energy=('usage','mean'))
            profile=seasons['mean'].unstack('season').reindex(columns=range(12))
            centered=profile.sub(f.log_monthly_mean,axis=0)
            for month in range(12):f[f'season_offset_{month+1:02d}']=centered[month]
            f['calendar_seasons']=profile.notna().sum(axis=1)
            full=f.calendar_seasons.eq(12)
            for harmonic,label in [(1,'annual'),(2,'semiannual')]:
                theta=2*np.pi*np.arange(12)*harmonic/12
                c=(centered*np.cos(theta)).sum(axis=1,min_count=12)/6;s=(centered*np.sin(theta)).sum(axis=1,min_count=12)/6
                f[label+'_cos']=c.where(full);f[label+'_sin']=s.where(full);f[label+'_amplitude']=np.sqrt(c*c+s*s).where(full)
            energy=seasons.energy.unstack('season').reindex(columns=range(12));prob=energy.div(energy.sum(axis=1).where(lambda x:x>0),axis=0)
            entropy=-(prob*np.log(prob.where(prob>0))).sum(axis=1,min_count=1)/np.log(energy.notna().sum(axis=1).where(lambda x:x>1))
            f['seasonal_entropy']=entropy.where(f.calendar_seasons>=8)
            pair_index=pd.MultiIndex.from_arrays([p.cid,p.season],names=['cid','season']);baseline=seasons['mean'].reindex(pair_index).to_numpy();support=seasons['count'].reindex(pair_index).to_numpy()
            p['residual']=(p['log'].to_numpy()-baseline);p.loc[support<3,'residual']=np.nan
            g=p.groupby('cid',sort=False);f['residual_support_share']=p.residual.notna().groupby(p.cid).mean();f['residual_std']=g.residual.std()
            low=p.residual.le(-np.log(2)).astype('float64').where(p.residual.notna());f['residual_low_share']=low.groupby(p.cid).mean()
            valid_t=p.month.where(p.residual.notna())
            centered_t=valid_t-valid_t.groupby(p.cid).transform('mean');centered_r=p.residual-g.residual.transform('mean')
            num=(centered_t*centered_r).groupby(p.cid).sum(min_count=1);den=centered_t.pow(2).where(p.residual.notna()).groupby(p.cid).sum(min_count=1)
            f['residual_slope_per_year']=12*num/den.where(den>0)
            age=g.month.transform('max')-p.month
            for n in [6,12]:
                f[f'recent{n}_residual_mean']=p.residual.where(age<n).groupby(p.cid).mean()
                f[f'prior{n}_residual_mean']=p.residual.where(age.between(n,2*n-1)).groupby(p.cid).mean()
                f[f'recent_vs_prior{n}_residual']=f[f'recent{n}_residual_mean']-f[f'prior{n}_residual_mean']
            boundary=p.cid.ne(p.cid.shift())|p.month.sub(p.month.shift()).ne(1)|low.ne(low.shift())|low.isna()
            run=boundary.cumsum();length=run.map(run.groupby(run).size());run_length=length.where(low.eq(1),0).where(low.notna())
            f['residual_low_run_max']=run_length.groupby(p.cid).max()
            latest=p.cid.ne(p.cid.shift(-1));f['latest_residual_low_run']=pd.Series(run_length.loc[latest].to_numpy(),index=p.loc[latest,'cid'])
            series=pd.Series(p['log'].to_numpy(),index=pd.MultiIndex.from_arrays([p.cid,p.month],names=['cid','month']))
            for lag in [1,6,12]:
                previous=series.reindex(pd.MultiIndex.from_arrays([p.cid,p.month-lag],names=['cid','month'])).to_numpy()
                before=pd.Series(previous,index=p.index);usable=before.notna();x=p['log'].where(usable);z=before.where(usable)
                x=x-x.groupby(p.cid).transform('mean');z=z-z.groupby(p.cid).transform('mean')
                numerator=(x*z).groupby(p.cid).sum(min_count=1);scale=np.sqrt(x.pow(2).groupby(p.cid).sum(min_count=1)*z.pow(2).groupby(p.cid).sum(min_count=1))
                count=usable.groupby(p.cid).sum();f[f'autocorr{lag}']=(numerator/scale.where(scale>0)).where(count>=6)
                if lag==12:
                    change=p['log']-before;f['yoy_pair_count']=count;f['yoy_mean']=change.groupby(p.cid).mean();f['yoy_std']=change.groupby(p.cid).std();f['yoy_min']=change.groupby(p.cid).min();f['yoy_last_available']=change.groupby(p.cid).last()
                    f['yoy_drop_share']=change.le(-np.log(2)).astype('float64').where(change.notna()).groupby(p.cid).mean()
        else:f['observed_months']=0.
        f=f.reindex(columns=FIELDS)
        for count_field in ['observed_months','calendar_seasons','yoy_pair_count']:f[count_field]=f[count_field].fillna(0)
        f.index=pd.Index(index[f.index.to_numpy(dtype='int32')],name='client_id')
        f=f.reindex(index).rename(columns=lambda x:f'MON_v148_monthly_{name}_{x}');result.append(f)
    out=pd.concat(result,axis=1).astype('float32');assert out.columns.is_unique and out.index.equals(index) and not np.isinf(out.to_numpy()).any()
    return out


def from_records(data,index):
    monthly,quality=monthly_records(data,index)
    return describe_months(monthly,quality,index)


def additions():
    OUT.mkdir(parents=True,exist_ok=True);cache=OUT/'features.pkl';guard=OUT/'feature_manifest.json'
    files=[f'train/client_train.csv',f'test/client_test.csv']+[str((VIEW/s/f'invoice_{s}.csv').relative_to(BASE)) for s in ['train','test']]
    spec=dict(version='monthly_profile_v148',implementation_sha256=sha(__file__),inputs={p:dict(size=(BASE/p).stat().st_size,mtime_ns=(BASE/p).stat().st_mtime_ns) for p in files},
        allocation='Spread a valid bill uniformly over its integer 1..24 months ending in invoice month; average overlaps within a meter, sum parallel meters.',
        missing_month_rule='Uncovered months stay unobserved, never zero-filled.',seasonal_baseline='Own month-of-year log means; residuals require at least three observed years for that calendar month.',
        approximate_monthly_shape_not_observed_monthly_readings=True,labels_used=False)
    if cache.exists():
        old=json.loads(guard.read_text(encoding='utf-8'));assert old['specification']==spec and old['features_sha256']==sha(cache);return pd.read_pickle(cache)
    outputs=[];indices=[]
    for split in ['train','test']:
        clients=pd.Index(pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id']).client_id,name='client_id');indices.extend(clients)
        carry=None;seen=set();parts=[]
        for n,chunk in enumerate(pd.read_csv(VIEW/split/f'invoice_{split}.csv',usecols=RAW,dtype={'counter_number':'string'},chunksize=250000),1):
            data=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
            blocks=data.loc[data.client_id.ne(data.client_id.shift()),'client_id'].tolist();assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks)
            last=data.client_id.iloc[-1];done=data.loc[data.client_id.ne(last)];carry=data.loc[data.client_id.eq(last)].copy()
            if len(done):
                ids=pd.Index(done.client_id.drop_duplicates(),name='client_id');parts.append(from_records(done,ids));seen.update(ids)
            print(f'Monthly allocation {split} batch{n}: {len(seen)} clients',flush=True);del data,done,chunk;gc.collect()
        if carry is not None and len(carry):
            ids=pd.Index(carry.client_id.drop_duplicates(),name='client_id');assert not seen.intersection(ids);parts.append(from_records(carry,ids));seen.update(ids)
        assert seen.issubset(set(clients));outputs.append(pd.concat(parts).reindex(clients))
    index=pd.Index(indices,name='client_id');out=pd.concat(outputs).reindex(index)
    assert len(out)==193562 and out.index.is_unique and not np.isinf(out.to_numpy()).any() and 'target' not in out
    tmp=cache.with_suffix('.pkl.tmp');out.to_pickle(tmp);tmp.replace(cache)
    manifest=dict(specification=spec,features_sha256=sha(cache),shape=list(out.shape),columns=list(out),categorical=[],label_free=True,source_file_sha256={p:sha(p) for p in files})
    guard.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8');print(f'Monthly profiles saved: {out.shape}',flush=True);return out


if __name__=='__main__':additions()
