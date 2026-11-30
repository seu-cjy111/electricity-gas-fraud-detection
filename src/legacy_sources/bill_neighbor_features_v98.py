"""Label-free adjacent invoice comparisons within the same meter and configuration."""
import numpy as np
import pandas as pd


def additions(p,f):
    assert 'target' not in p and 'target' not in f and p.index.equals(f.index)
    keys=[p.cid,p.fuel,p.meter]
    columns=['date','counter_code','counter_coefficient','tarif_type','old_index','new_index','counter_statue']
    group=p[columns].groupby(keys,sort=False)
    previous,following=group.shift(),group.shift(-1)
    duplicated=p.duplicated(['cid','fuel','meter','date'],keep=False)
    usable=p.date.notna() & p.meter.notna() & p.meter.ne('') & ~duplicated & np.isfinite(f.log_monthly)
    usable &= np.isfinite(p.counter_coefficient) & p.counter_coefficient.gt(0)
    usable &= f.counter_code.notna() & f.tarif_type.notna()
    prior_days=(p.date-previous.date).dt.total_seconds()/86400
    next_days=(following.date-p.date).dt.total_seconds()/86400
    def shifted_flag(values,periods=1):
        return values.astype('boolean').groupby(keys,sort=False).shift(periods).fillna(False).astype(bool)
    before=usable & shifted_flag(usable) & prior_days.between(15,730)
    after=usable & shifted_flag(usable,-1) & next_days.between(15,730)
    for c in ['counter_code','counter_coefficient','tarif_type']:
        before &= p[c].eq(previous[c]) & p[c].notna() & previous[c].notna()
        after &= p[c].eq(following[c]) & p[c].notna() & following[c].notna()
    logs=f.log_monthly.groupby(keys,sort=False)
    prev_log,next_log=logs.shift(),logs.shift(-1)
    before2=before & shifted_flag(before)
    after2=after & shifted_flag(after,-1)
    out=pd.DataFrame(index=p.index)
    out['nbr98_log_change_from_previous']=(f.log_monthly-prev_log).where(before)
    out['nbr98_log_change_to_next']=(next_log-f.log_monthly).where(after)
    out['nbr98_log_change_from_previous2_mean']=(f.log_monthly-(prev_log+logs.shift(2))/2).where(before2)
    out['nbr98_log_change_to_next2_mean']=((next_log+logs.shift(-2))/2-f.log_monthly).where(after2)
    out['nbr98_log_local_deviation']=(f.log_monthly-(prev_log+next_log)/2).where(before & after)
    out['nbr98_log_across_neighbors']=(next_log-prev_log).where(before & after)
    out['nbr98_log_previous_gap_days']=np.log1p(prior_days.where(before))
    out['nbr98_log_next_gap_days']=np.log1p(next_days.where(after))
    def signed_log(x):
        return np.sign(x)*np.log1p(np.abs(x))
    prev_read=before & p.old_index.ge(0) & previous.new_index.ge(0) & np.isfinite(p.old_index) & np.isfinite(previous.new_index)
    next_read=after & p.new_index.ge(0) & following.old_index.ge(0) & np.isfinite(p.new_index) & np.isfinite(following.old_index)
    out['nbr98_previous_reading_continuity']=signed_log((p.old_index-previous.new_index).where(prev_read))
    out['nbr98_next_reading_continuity']=signed_log((following.old_index-p.new_index).where(next_read))
    def valid_status(s):
        return np.isfinite(s) & s.ge(0) & s.mod(1).eq(0)
    out['nbr98_previous_status_change']=p.counter_statue.ne(previous.counter_statue).astype(float).where(
        before & valid_status(p.counter_statue) & valid_status(previous.counter_statue))
    out['nbr98_next_status_change']=p.counter_statue.ne(following.counter_statue).astype(float).where(
        after & valid_status(p.counter_statue) & valid_status(following.counter_statue))
    assert out.shape==(len(p),12) and not np.isinf(out.to_numpy()).any()
    return out
