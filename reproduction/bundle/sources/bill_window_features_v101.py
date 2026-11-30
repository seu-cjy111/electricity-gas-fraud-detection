"""Extend stable-meter neighbor comparisons to three and five historical bills."""
import numpy as np
import pandas as pd
from bill_neighbor_features_v98 import additions as original


def additions(p,f):
    out=original(p,f)
    keys=[p.cid,p.fuel,p.meter]
    logs=f.log_monthly.groupby(keys,sort=False)
    before=out.nbr98_log_previous_gap_days.notna()
    after=out.nbr98_log_next_gap_days.notna()
    for direction,edge,sign in [('previous',before,1),('next',after,-1)]:
        valid=pd.Series(True,index=p.index)
        values=[]
        for k in range(1,6):
            flag=edge.astype('boolean').groupby(keys,sort=False).shift(sign*(k-1)).fillna(False).astype(bool)
            valid &= flag
            values.append(logs.shift(sign*k))
            if k in [3,5]:
                matrix=pd.concat(values,axis=1)
                average=matrix.mean(axis=1,skipna=False)
                difference=f.log_monthly-average if direction=='previous' else average-f.log_monthly
                out[f'win101_log_change_{direction}{k}_mean']=difference.where(valid)
                if k==3:
                    out[f'win101_{direction}3_above_current_fraction']=matrix.gt(f.log_monthly,axis=0).mean(axis=1).where(valid)
                    out[f'win101_{direction}3_log_std']=matrix.std(axis=1,ddof=0,skipna=False).where(valid)
    assert out.shape==(len(p),20) and not np.isinf(out.to_numpy()).any()
    return out
