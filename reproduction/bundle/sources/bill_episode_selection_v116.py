"""Fixed-budget, label-free episodes within stable meter history."""
import numpy as np
import pandas as pd


def select(p,f,w):
    assert 'target' not in p and 'target' not in f and p.index.equals(w.index)
    assert p.index.equals(pd.RangeIndex(len(p)))
    keys=[p.cid,p.fuel];meter=[p.cid,p.fuel,p.meter]
    count=p.groupby(['cid','fuel'],sort=False).cid.transform('size')
    position=p.groupby(['cid','fuel'],sort=False).cumcount();extent=(count-1).clip(lower=1)
    anchor4=position.eq(np.rint(np.rint(position*3/extent)*extent/3))
    keep=count.le(16)|anchor4
    score=pd.concat([w.nbr98_log_change_from_previous.abs(),w.nbr98_log_change_to_next.abs()],axis=1).max(axis=1).fillna(-np.inf)
    row=pd.Series(np.arange(len(p)),index=p.index,dtype='float64')
    shifted={};edges={}
    for direction,sign,column in [('previous',1,'nbr98_log_previous_gap_days'),('next',-1,'nbr98_log_next_gap_days')]:
        edge=w[column].notna();valid=pd.Series(True,index=p.index)
        for distance in [1,2]:
            flag=edge.astype('boolean').groupby(meter,sort=False).shift(sign*(distance-1)).fillna(False).astype(bool)
            valid &= flag
            shifted[(direction,distance)]=row.groupby(meter,sort=False).shift(sign*distance)
            edges[(direction,distance)]=valid.copy()
    for _ in range(2):
        candidate=(~keep)&np.isfinite(score)&score.ge(np.log(1.5))
        ranked=p.loc[candidate,['cid','fuel']].copy();ranked['score']=score.loc[candidate];ranked['row']=ranked.index
        ranked=ranked.sort_values(['cid','fuel','score','row'],ascending=[True,True,False,True],kind='stable')
        centers=ranked.groupby(['cid','fuel'],sort=False).head(1).row.to_numpy(dtype='int64')
        keep.loc[centers]=True
        for key,neighbor in shifted.items():
            selected=neighbor.loc[centers].where(edges[key].loc[centers]).dropna().astype('int64')
            keep.loc[selected]=True
    assert keep.groupby(keys,sort=False).sum().le(16).all()
    remaining=16-keep.astype('int32').groupby(keys,sort=False).transform('sum')
    anchor16=position.eq(np.rint(np.rint(position*15/extent)*extent/15))
    fillscore=2*w.nbr98_previous_status_change.fillna(0)+f.bill_reading_relative_gap.abs().fillna(-1.)
    ranked=p.loc[~keep,['cid','fuel']].copy();ranked['anchor']=anchor16.loc[~keep].astype('int8')
    ranked['score']=fillscore.loc[~keep];ranked['row']=ranked.index
    ranked=ranked.sort_values(['cid','fuel','anchor','score','row'],ascending=[True,True,False,False,True],kind='stable')
    number=ranked.groupby(['cid','fuel'],sort=False).cumcount()
    chosen=ranked.loc[number.lt(remaining.loc[ranked.index].to_numpy()),'row']
    keep.loc[chosen]=True
    actual=p.loc[keep].groupby(['cid','fuel'],sort=False).size()
    expected=count.groupby(keys,sort=False).first().clip(upper=16)
    assert actual.equals(expected)
    return keep

