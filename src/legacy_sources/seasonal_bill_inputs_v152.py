"""Add label-free, invoice-specific own-season comparisons to unchanged122 rows."""
from pathlib import Path
import json,gc
import numpy as np
import pandas as pd
from bill_window_inputs_v122 import load as base_load,CATEGORICAL,BASE
from bill_level_features_v89 import digest
from monthly_profile_features_v148 import additions as profiles
OUT=BASE/'outputs/v152_seasonal_bill_inputs'
FIELDS=['covered_season_offset','expected_log_rate','season_adjusted_log_rate','covered_season_support',
    'residual_std','residual_low_share','annual_amplitude','yoy_mean','recent_vs_prior12_residual',
    'autocorr12','coverage_fraction','observed_months']
CONTEXT=FIELDS[4:]

def augment(base,monthly):
    assert base['client_index'].equals(monthly.index) and 'target' not in monthly and 'target' not in base['features']
    rows=base['features'];cid=base['cid'];fuel=rows.fuel.to_numpy();month=rows.invoice_month.to_numpy(dtype='float64');period=rows.months_number.to_numpy(dtype='float64')
    values=np.full((len(rows),len(FIELDS)),np.nan,dtype='float32')
    for code,name in [(0,'ELEC'),(1,'GAZ')]:
        take=np.flatnonzero(fuel==code);ids=cid[take];prefix=f'MON_v148_monthly_{name}_'
        profile=monthly[[prefix+f'season_offset_{n:02d}' for n in range(1,13)]].to_numpy(dtype='float64')
        level=monthly[prefix+'log_monthly_mean'].to_numpy(dtype='float64')
        sufficient=(monthly[prefix+'observed_months'].ge(36)&monthly[prefix+'calendar_seasons'].eq(12)&monthly[prefix+'residual_support_share'].ge(.75)).to_numpy()
        count=np.zeros(len(take));total=np.zeros(len(take));m=month[take];d=period[take]
        valid=np.isfinite(m)&(m>=1)&(m<=12)&(m%1==0)&np.isfinite(d)&(d>=1)&(d<=24)&(d%1==0)
        last=np.where(valid,m-1,0).astype('int16')
        for offset in range(24):
            use=valid&(d>offset);p=profile[ids,(last-offset)%12];observed=use&np.isfinite(p)
            total+=np.where(observed,p,0);count+=observed
        offset=np.divide(total,count,out=np.full(len(take),np.nan),where=count>0)
        complete=valid&(count==d)&sufficient[ids];expected=level[ids]+offset
        values[take,0]=np.where(complete,offset,np.nan);values[take,1]=np.where(complete,expected,np.nan)
        values[take,2]=np.where(complete,rows.log_monthly.to_numpy()[take]-expected,np.nan)
        values[take,3]=np.divide(count,d,out=np.full(len(take),np.nan),where=valid)
        for j,field in enumerate(CONTEXT,4):values[take,j]=monthly[prefix+field].to_numpy()[ids]
    extras=pd.DataFrame(values,columns=['sea152_'+c for c in FIELDS])
    assert not set(extras)&set(rows) and not np.isinf(values).any()
    result=dict(base);result['features']=pd.concat([rows.reset_index(drop=True),extras],axis=1)
    assert len(result['features'])==len(rows) and np.array_equal(result['cid'],base['cid']) and np.array_equal(result['slot'],base['slot'])
    return result

def load(split='train'):
    assert split in ['train','test'];OUT.mkdir(exist_ok=True)
    monthly=profiles();base_manifest=BASE/f'outputs/v122_bill_inputs/{split}_manifest.json'
    assert base_manifest.exists(),'Use existing122 input cache; do not rebuild historical inputs.'
    monthly_manifest=json.loads((BASE/'outputs/v148_monthly_profiles/feature_manifest.json').read_text(encoding='utf-8'))
    specification=dict(version='seasonal_bill_v152',implementation_sha256=digest(__file__),base_manifest_sha256=digest(base_manifest),
        monthly_manifest_sha256=digest(BASE/'outputs/v148_monthly_profiles/feature_manifest.json'),monthly_features_sha256=monthly_manifest['features_sha256'],
        dependencies={p:digest(BASE/p) for p in ['bill_window_inputs_v122.py','monthly_profile_features_v148.py']},
        labels_read=False,selection='Exact unchanged122 bill rows, client indices and slots; no extra invoice selection.',
        interpretation='Own approximate monthly seasonal log baseline averaged over bill covered months; descriptive comparison, includes full unlabeled customer history.',
        support='Seasonal residual requires36 observed months, all12 seasons, residual support share>=0.75; missing staysNaN.',fields=FIELDS)
    cache=OUT/f'{split}.pkl';guard=OUT/f'{split}_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'));assert saved['specification']==specification and saved['cache_sha256']==digest(cache)
        return pd.read_pickle(cache)
    base=base_load(split);result=augment(base,monthly.reindex(base['client_index']))
    assert result['features'].shape[1]==88 and not np.isinf(result['features'].to_numpy()).any()
    tmp=cache.with_suffix('.pkl.tmp');pd.to_pickle(result,tmp);tmp.replace(cache)
    manifest=dict(specification=specification,columns=list(result['features']),cache_sha256=digest(cache),shape=list(result['features'].shape),clients=len(result['client_index']))
    guard.write_text(json.dumps(manifest,indent=2),encoding='utf-8');print(f'Seasonal bill inputs saved: {split} {manifest["shape"]}',flush=True)
    return result

if __name__=='__main__':
    import sys
    load(sys.argv[1] if len(sys.argv)>1 else 'train')
