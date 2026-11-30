"""Calendar windows within unchanged, unambiguous meter segments; no labels."""
import numpy as np
import pandas as pd

FIELDS = [f'cal123_previous{m}_{name}' for m in [6, 12]
          for name in ['log_change', 'log_std', 'zero_fraction', 'log_count', 'span_days']]
FIELDS += ['cal123_year_log_change', 'cal123_year_distance_days', 'cal123_recent6_older6_log_change']


def additions(p, f):
    assert 'target' not in p and 'target' not in f
    out = pd.DataFrame(np.nan, index=p.index, columns=FIELDS, dtype='float64')
    # The validated previous edge already checks meter, configuration, date gaps,
    # ambiguous dates, positive coefficients and valid usage periods.
    connected = f.nbr98_log_previous_gap_days.notna().to_numpy()
    original_index=p.index.copy()
    keys=[p.cid,p.fuel,p.meter]
    segment=pd.Series(~connected,index=p.index).groupby(keys,sort=False,dropna=False).cumsum()
    identity=pd.MultiIndex.from_arrays([p.cid,p.fuel,p.meter,segment])
    codes=pd.factorize(identity,sort=False)[0]
    order=np.argsort(codes,kind='stable')
    inverse=np.argsort(order)
    run=codes[order]
    p=p.iloc[order].reset_index(drop=True)
    f=f.iloc[order].reset_index(drop=True)
    n=len(p)
    if not n:return out.astype('float32')
    dates=p.date.to_numpy(dtype='datetime64[ns]')
    level=f.log_monthly.to_numpy(dtype='float64')
    usable_level=np.isfinite(level)&~pd.isna(dates)
    level=np.where(usable_level,level,0.)
    def key(values):
        return np.rec.fromarrays([run,values.astype('datetime64[ns]').astype('int64')],names='run,date')
    ordered=key(dates)
    end=np.searchsorted(ordered,key(dates),side='left')
    prefix=np.r_[0.,np.cumsum(level)]
    squares=np.r_[0.,np.cumsum(level*level)]
    zeros=np.r_[0.,np.cumsum(level==0)]
    windows={}
    for months in [6,12]:
        cutoff=(pd.DatetimeIndex(dates)-pd.DateOffset(months=months)).to_numpy()
        start=np.searchsorted(ordered,key(cutoff),side='left')
        count=end-start
        total=prefix[end]-prefix[start]
        mean=np.divide(total,count,out=np.full(n,np.nan),where=count>=2)
        var=np.divide(squares[end]-squares[start],count,out=np.full(n,np.nan),where=count>=2)-mean*mean
        var=np.where(np.abs(var)<1e-9,0.,var)
        share=np.divide(zeros[end]-zeros[start],count,out=np.full(n,np.nan),where=count>=2)
        span=(dates-dates[np.minimum(start,n-1)])/np.timedelta64(1,'D')
        span=np.where(count>=2,span,np.nan)
        out.loc[:,[f'cal123_previous{months}_{k}' for k in ['log_change','log_std','zero_fraction','log_count','span_days']]]=np.column_stack([np.where(usable_level,level-mean,np.nan),np.sqrt(np.maximum(var,0)),share,np.log1p(count),span])
        windows[months]=(count,total,mean)
    target=(pd.DatetimeIndex(dates)-pd.DateOffset(years=1)).to_numpy()
    pos=np.searchsorted(ordered,key(target))
    candidates=np.column_stack([np.clip(pos-1,0,n-1),np.clip(pos,0,n-1)])
    distance=np.abs((dates[candidates]-target[:,None])/np.timedelta64(1,'D'))
    allowed=(run[candidates]==run[:,None])&(candidates<end[:,None])&usable_level[candidates]&usable_level[:,None]
    distance=np.where(allowed,distance,np.inf)
    chosen=candidates[np.arange(n),distance.argmin(axis=1)]
    error=distance.min(axis=1)
    usable=error<=45
    out.loc[:,'cal123_year_log_change']=np.where(usable,level-level[chosen],np.nan)
    out.loc[:,'cal123_year_distance_days']=np.where(usable,error,np.nan)
    c6,s6,mean6=windows[6];c12,s12,_=windows[12]
    older=np.divide(s12-s6,c12-c6,out=np.full(n,np.nan),where=(c12-c6)>=2)
    out.loc[:,'cal123_recent6_older6_log_change']=mean6-older
    assert out.shape == (len(p), 13) and not np.isinf(out.to_numpy()).any()
    result=out.iloc[inverse].copy()
    result.index=original_index
    return result.astype('float32')
