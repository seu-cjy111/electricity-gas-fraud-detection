# -*- coding: utf-8 -*-
"""无标签同类用量基准：同季度、同地区、分能源，精确排除客户自身。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v20_peer_consumption'
KEYS=['cid','kind','region','quarter','code','tariff']
SUMS=['usage_sum','log_sum','bill_count']
AGG=dict(peer_valid_share=('valid','mean'),peer_valid_points=('valid','sum'),peer_count_mean=('peer_count','mean'),
         ratio_mean=('ratio','mean'),ratio_median=('ratio','median'),ratio_min=('ratio','min'),
         below_half_share=('below_half','mean'),below_quarter_share=('below_quarter','mean'),above_double_share=('above_double','mean'),
         log_delta_mean=('log_delta','mean'),log_delta_min=('log_delta','min'),log_delta_std=('log_delta','std'),
         log_z_mean=('log_z','mean'),log_z_min=('log_z','min'),
         recent_ratio_mean=('recent_ratio','mean'),recent_log_delta_mean=('recent_log_delta','mean'))


def collapse(parts):
    return pd.concat(parts,ignore_index=True).groupby(KEYS,sort=False,as_index=False)[SUMS].sum()


def from_points(points,index,min_peers=20):
    frames=[]
    for kind,label in [(0,'ELEC'),(1,'GAZ')]:
        raw=points.loc[points.kind.eq(kind)]
        for scheme,keys in [('region',['kind','region','quarter']),
                            ('code_tariff',['kind','region','quarter','code','tariff'])]:
            q=raw.groupby(['cid']+keys,sort=False,as_index=False)[SUMS].sum()
            if q.empty:
                f=pd.DataFrame(index=np.arange(len(index)),columns=list(AGG),dtype='float64')
                f['peer_valid_points']=0
            else:
                q['usage']=q.usage_sum/q.bill_count
                q['log_usage']=q.log_sum/q.bill_count
                q['log_sq']=q.log_usage*q.log_usage
                g=q.groupby(keys,sort=False)
                count=g.cid.transform('size')-1
                # 同一客户在一个对照组内仅占一个点；从组和中减掉自己。
                peer=(g.usage.transform('sum')-q.usage)/count.where(count>0)
                log_peer=(g.log_usage.transform('sum')-q.log_usage)/count.where(count>0)
                variance=((g.log_sq.transform('sum')-q.log_sq)/count.where(count>0)-log_peer*log_peer).clip(lower=0)
                valid=count.ge(min_peers)&peer.gt(0)&np.isfinite(peer)
                q['valid']=valid.astype('float64')
                q['peer_count']=count.where(valid)
                q['ratio']=(q.usage/peer).where(valid)
                q['log_delta']=(q.log_usage-log_peer).where(valid)
                q['log_z']=(q.log_delta/np.sqrt(variance.where(variance>1e-6))).clip(-20,20)
                for name,values in [('below_half',q.ratio.lt(.5)),('below_quarter',q.ratio.lt(.25)),('above_double',q.ratio.gt(2))]:
                    q[name]=values.astype('float64').where(valid)
                last=q.groupby('cid',sort=False).quarter.transform('max')
                recent=q.quarter.ge(last-3)
                q['recent_ratio']=q.ratio.where(recent)
                q['recent_log_delta']=q.log_delta.where(recent)
                f=q.groupby('cid',sort=False).agg(**AGG).reindex(np.arange(len(index)))
                f['peer_valid_points']=f.peer_valid_points.fillna(0)
            f.index=index
            f.columns=[f'{label}_v20_peer_consumption_{scheme}_{c}' for c in f]
            frames.append(f)
    result=pd.concat(frames,axis=1).replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.index.is_unique and result.shape==(len(index),64)
    return result


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[f'{split}/{name}_{split}.csv' for split in ['train','test'] for name in ['client','invoice']]
    signature=dict(code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),min_other_clients=20,
                   normalization='mean_bill_monthly_usage_and_mean_log1p_monthly_usage_per_client_quarter',
                   inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files})
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        assert json.loads(guard.read_text(encoding='utf-8'))==signature,'输入或特征改变，请重建新目录的缓存'
        return pd.read_pickle(cache)
    clients=pd.concat([pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id','region']) for split in ['train','test']],ignore_index=True).set_index('client_id')
    assert clients.index.is_unique and len(clients)==193562
    mapping=pd.Series(np.arange(len(clients),dtype='int32'),index=clients.index)
    region=clients.region.fillna(-999).to_numpy(dtype='int32')
    cons=[f'consommation_level_{i}' for i in range(1,5)]
    cols=['client_id','counter_type','counter_code','tarif_type','invoice_date','months_number']+cons
    parts=[]
    for split in ['train','test']:
        for n,d in enumerate(pd.read_csv(BASE/split/f'invoice_{split}.csv',usecols=cols,chunksize=400000),1):
            cid=d.client_id.map(mapping)
            assert cid.notna().all()
            date=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce')
            months=pd.to_numeric(d.months_number,errors='coerce')
            total=d[cons].sum(axis=1,min_count=1)
            kind=d.counter_type.map({'ELEC':0,'GAZ':1})
            valid=date.notna()&months.between(1,24)&total.ge(0)&np.isfinite(total)&kind.notna()
            ids=cid.loc[valid].to_numpy(dtype='int32')
            usage=(total.loc[valid]/months.loc[valid]).to_numpy(dtype='float64')
            p=pd.DataFrame(dict(cid=ids,kind=kind.loc[valid].to_numpy(dtype='int8'),region=region[ids],
                                quarter=(date.loc[valid].dt.year*4+(date.loc[valid].dt.month-1)//3).to_numpy(dtype='int32'),
                                code=pd.to_numeric(d.loc[valid,'counter_code'],errors='coerce').fillna(-999).to_numpy(dtype='int32'),
                                tariff=pd.to_numeric(d.loc[valid,'tarif_type'],errors='coerce').fillna(-999).to_numpy(dtype='int32'),
                                usage_sum=usage,log_sum=np.log1p(usage),bill_count=np.ones(len(ids),dtype='int32')))
            parts.append(p.groupby(KEYS,sort=False,as_index=False)[SUMS].sum())
            print(f'无标签用量基准：{split} 第{n}批',flush=True)
            del d,p
            gc.collect()
    points=collapse(parts)
    del parts
    gc.collect()
    result=from_points(points,clients.index,min_peers=20)
    assert not np.isinf(result.to_numpy()).any()
    result.to_pickle(cache)
    guard.write_text(json.dumps(signature,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'无标签用量基准已生成：{result.shape}',flush=True)
    return result
