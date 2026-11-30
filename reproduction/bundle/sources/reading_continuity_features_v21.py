# -*- coding: utf-8 -*-
"""同客户同表计相邻账单读数衔接，不使用标签；流式读取连续客户记录。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v21_reading_continuity'
AGG=dict(observed_day_count=('valid','size'),ambiguous_day_share=('ambiguous','mean'),
         candidate_pair_count=('candidate','sum'),valid_pair_count=('valid','sum'),valid_pair_share=('valid_share','mean'),
         continuous_share=('continuous','mean'),backward_gap_share=('backward','mean'),forward_gap_share=('forward','mean'),
         gap_abs_mean=('gap_abs','mean'),gap_abs_max=('gap_abs','max'),
         gap_relative_mean=('relative','mean'),gap_relative_median=('relative','median'),gap_relative_max=('relative','max'),
         new_reading_fall_share=('new_fall','mean'),unchanged_new_share=('same_new','mean'),
         span_ratio_median=('span_ratio','median'),span_ratio_min=('span_ratio','min'),
         span_drop_quarter_share=('span_drop','mean'),zero_span_after_positive_share=('zero_after_positive','mean'),
         gap_per_day_abs_mean=('gap_per_day','mean'),recent_discontinuous_share=('recent_discontinuous','mean'),
         recent_backward_share=('recent_backward','mean'),backward_streak_max=('backward_streak','max'),
         latest_relative_gap_mean=('latest_relative','mean'))
COUNTS=['observed_day_count','candidate_pair_count','valid_pair_count','backward_streak_max']


def from_records(data,index):
    mapping=pd.Series(np.arange(len(index),dtype='int32'),index=index)
    cid=data.client_id.map(mapping)
    assert cid.notna().all()
    meter=data.counter_number.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    date=pd.to_datetime(data.invoice_date,format='%Y-%m-%d',errors='coerce')
    kind=data.counter_type.map({'ELEC':0,'GAZ':1})
    good=date.notna()&pd.to_numeric(meter,errors='coerce').gt(0)&kind.notna()
    p=pd.DataFrame(dict(cid=cid.loc[good].to_numpy(dtype='int32'),kind=kind.loc[good].to_numpy(dtype='int8'),
                        meter=meter.loc[good].astype('category').cat.codes.to_numpy(dtype='int32'),date=date.loc[good].to_numpy()))
    for source,target in [('old_index','old'),('new_index','new'),('counter_code','code'),
                          ('counter_coefficient','coef'),('tarif_type','tariff')]:
        p[target]=pd.to_numeric(data.loc[good,source],errors='coerce').to_numpy(dtype='float64')
    keys=['cid','kind','meter']
    aggs={'rows':('old','size')}
    for col in ['old','new','code','coef','tariff']:
        for stat in ['min','max','count']:
            aggs[col+'_'+stat]=(col,stat)
    p=p.groupby(keys+['date'],sort=False,as_index=False).agg(**aggs).sort_values(keys+['date'],kind='stable')
    unique=np.ones(len(p),dtype=bool)
    for col in ['old','new','code','coef','tariff']:
        unique &= p[col+'_min'].eq(p[col+'_max'])&p[col+'_count'].eq(p.rows)&np.isfinite(p[col+'_min'])
    p['unambiguous']=unique
    p['ambiguous']=(~unique).astype('float64')
    p['span']=p.new_min-p.old_min
    previous=p.groupby(keys,sort=False)[['date','new_min','span','code_min','coef_min','tariff_min','unambiguous']].shift()
    days=(p.date-previous.date).dt.total_seconds()/86400
    p['candidate']=previous.date.notna().astype('float64')
    valid=p.unambiguous&previous.unambiguous.eq(True)&days.between(1,730)
    for col in ['code_min','coef_min','tariff_min']:
        valid &= p[col].eq(previous[col])
    gap=p.old_min-previous.new_min
    valid &= np.isfinite(gap)
    p['valid']=valid.astype('float64')
    p['valid_share']=p.valid.where(p.candidate.gt(0))
    absolute=gap.abs()
    scale=pd.concat([p.span.abs(),previous.span.abs()],axis=1).max(axis=1).clip(lower=1)
    p['gap_abs']=absolute.where(valid)
    p['relative']=(absolute/scale).where(valid)
    p['gap_per_day']=(absolute/days).where(valid)
    for name,condition in [('continuous',absolute.le(1)),('backward',gap.lt(-1)),('forward',gap.gt(1)),
                           ('new_fall',p.new_min.lt(previous.new_min-1)),('same_new',(p.new_min-previous.new_min).abs().le(1)),
                           ('zero_after_positive',p.span.eq(0)&previous.span.gt(0))]:
        p[name]=condition.astype('float64').where(valid)
    p['span_ratio']=(p.span/previous.span.where(previous.span>0)).where(valid)
    p['span_drop']=p.span_ratio.lt(.25).astype('float64').where(p.span_ratio.notna())
    last=p.groupby(['cid','kind'],sort=False).date.transform('max')
    recent=p.date.ge(last-pd.Timedelta(days=365))
    p['recent_discontinuous']=p.continuous.rsub(1).where(recent)
    p['recent_backward']=p.backward.where(recent)
    last_valid=p.date.where(valid).groupby([p.cid,p.kind],sort=False).transform('max')
    p['latest_relative']=p.relative.where(p.date.eq(last_valid))
    backward=(gap.lt(-1)&valid).fillna(False)
    boundary=p.cid.ne(p.cid.shift())|p.kind.ne(p.kind.shift())|p.meter.ne(p.meter.shift())|backward.ne(backward.shift())
    block=boundary.cumsum()
    p['backward_streak']=backward.astype('int32').groupby(block,sort=False).transform('sum')
    frames=[]
    for k,label in [(0,'ELEC'),(1,'GAZ')]:
        raw=p.loc[p.kind.eq(k)]
        f=raw.groupby('cid',sort=False).agg(**AGG).reindex(np.arange(len(index)))
        f[COUNTS]=f[COUNTS].fillna(0)
        f.index=index
        f.columns=[f'{label}_v21_reading_continuity_{c}' for c in f]
        frames.append(f)
    result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.shape==(len(index),48) and result.index.is_unique
    return result


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[f'{split}/{name}_{split}.csv' for split in ['train','test'] for name in ['client','invoice']]
    spec=dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),maximum_pair_gap_days=730,
              require_same_code_coefficient_tariff=True,requires_contiguous_client_records=True,
              inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files})
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        assert json.loads(guard.read_text(encoding='utf-8'))==spec,'输入或特征改变，请使用新缓存目录'
        return pd.read_pickle(cache)
    ids=pd.concat([pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id']) for split in ['train','test']],ignore_index=True).client_id
    index=pd.Index(ids,name='client_id')
    assert index.is_unique and len(index)==193562
    cols=['client_id','counter_type','counter_number','invoice_date','counter_code','tarif_type',
          'counter_coefficient','old_index','new_index']
    parts=[]
    for split in ['train','test']:
        carry=None
        seen=set()
        for n,chunk in enumerate(pd.read_csv(BASE/split/f'invoice_{split}.csv',usecols=cols,
                                           dtype={'counter_number':'string'},chunksize=400000),1):
            d=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
            blocks=d.loc[d.client_id.ne(d.client_id.shift()),'client_id'].tolist()
            assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks),'客户记录不连续，不能使用本流式路径'
            last=d.client_id.iloc[-1]
            done=d.loc[d.client_id.ne(last)]
            carry=d.loc[d.client_id.eq(last)].copy()
            if len(done):
                complete=pd.Index(done.client_id.drop_duplicates(),name='client_id')
                parts.append(from_records(done,complete))
                seen.update(complete)
            print(f'账单读数衔接：{split} 第{n}批，已处理{len(seen)}位客户',flush=True)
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
    assert result.index.is_unique and result.shape==(193562,48) and not np.isinf(result.to_numpy()).any()
    result.to_pickle(cache)
    guard.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    print(f'账单读数衔接特征完成：{result.shape}',flush=True)
    return result
