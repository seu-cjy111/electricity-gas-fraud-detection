# -*- coding: utf-8 -*-
"""同地区同编号账单的观察时间范围；不读取标签，不假定编号对应同一实体。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v17_search'
AGG=dict(pair_count=('overlap','size'),overlap_share=('overlap','mean'),before_share=('before','mean'),
         after_share=('after','mean'),overlap_ratio_mean=('ratio','mean'),overlap_ratio_max=('ratio','max'),
         own_overlap_mean=('own_ratio','mean'),own_overlap_max=('own_ratio','max'),
         date_gap_min=('gap','min'),date_gap_mean=('gap','mean'),
         first_date_gap_mean=('first_gap','mean'),last_date_gap_mean=('last_gap','mean'),
         last_date_gap_min=('last_gap','min'))


def from_ranges(ranges,index):
    frames=[]
    schemes=[('regional',['region','counter_type','counter_number']),
             ('code_regional',['region','counter_type','counter_number','counter_code'])]
    for kind in ['ELEC','GAZ']:
        raw=ranges.loc[ranges.counter_type.eq(kind)]
        for name,keys in schemes:
            p=raw.groupby(['client_id']+keys,as_index=False).agg(first=('first','min'),last=('last','max'))
            p=p.loc[p['first'].notna()&p['last'].notna()].copy()
            degree=p.groupby(keys).client_id.transform('size')
            p=p.loc[degree.between(2,20)]
            if p.empty:
                f=pd.DataFrame(index=index,columns=list(AGG),dtype='float64')
            else:
                pairs=p.merge(p,on=keys,suffixes=('_self','_other'),how='inner')
                pairs=pairs.loc[pairs.client_id_self.ne(pairs.client_id_other)].copy()
                a,b=pairs.first_self.to_numpy(),pairs.last_self.to_numpy()
                c,d=pairs.first_other.to_numpy(),pairs.last_other.to_numpy()
                day=np.timedelta64(1,'D')
                first=np.maximum(a,c)
                last=np.minimum(b,d)
                intersection=np.maximum((last-first)/day+1,0)
                union=(np.maximum(b,d)-np.minimum(a,c))/day+1
                own=(b-a)/day+1
                pairs['overlap']=(last>=first).astype('float32')
                pairs['before']=(d<a).astype('float32')
                pairs['after']=(c>b).astype('float32')
                pairs['ratio']=intersection/union
                pairs['own_ratio']=intersection/own
                pairs['gap']=np.maximum((first-last)/day,0)
                pairs['first_gap']=np.abs((a-c)/day)
                pairs['last_gap']=np.abs((b-d)/day)
                f=pairs.groupby('client_id_self').agg(**AGG).reindex(index)
                del pairs
            f['pair_count']=f.pair_count.fillna(0)
            f.columns=[f'{kind}_v17_peer_time_{name}_{col}' for col in f]
            frames.append(f)
    result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.index.is_unique and len(result.columns)==52
    return result


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[f'{split}/{name}_{split}.csv' for split in ['train','test'] for name in ['client','invoice']]
    spec=dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files})
    path,guard=OUT/'peer_time_features.pkl',OUT/'time_feature_manifest.json'
    if path.exists():
        assert json.loads(guard.read_text(encoding='utf-8'))==spec,'时间特征或输入改变，请重建缓存'
        return pd.read_pickle(path)
    clients,parts=[],[]
    for split in ['train','test']:
        c=pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id','region']).set_index('client_id')
        clients.append(c)
        d=pd.read_csv(BASE/split/f'invoice_{split}.csv',
                      usecols=['client_id','counter_type','counter_number','counter_code','invoice_date'],
                      dtype={'counter_number':'string','counter_code':'string'})
        d['counter_number']=d.counter_number.str.strip().str.replace(r'\.0$','',regex=True)
        d=d.loc[pd.to_numeric(d.counter_number,errors='coerce').gt(0)].copy()
        d['date']=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce')
        r=d.groupby(['client_id','counter_type','counter_number','counter_code'],as_index=False).agg(first=('date','min'),last=('date','max'))
        parts.append(r.join(c,on='client_id',validate='many_to_one'))
        del d,r
        gc.collect()
    index=pd.concat(clients).index
    assert index.is_unique and len(index)==193562
    result=from_ranges(pd.concat(parts,ignore_index=True),index)
    result.to_pickle(path)
    guard.write_text(json.dumps(spec,indent=2),encoding='utf-8')
    print(f'关联时间范围特征已生成：{result.shape}',flush=True)
    return result
