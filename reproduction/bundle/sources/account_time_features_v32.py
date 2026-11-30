# -*- coding: utf-8 -*-
"""开户与账单日期的关系，仅使用提供的日期，不读取目标标签。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v32_account_time'
SUMS=['n','before','before365','before730','delta_sum','within365','same_day']
REDUCE={**{c:'sum' for c in SUMS},'first':'min','last':'max','first_after':'min','last_before':'max'}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def summarize_invoices(d,clients):
    mapping=pd.Series(np.arange(len(clients),dtype='int32'),index=clients.index)
    cid=d.client_id.map(mapping)
    assert cid.notna().all()
    created=pd.to_datetime(clients.creation_date,format='%d/%m/%Y',errors='coerce')
    dates=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce')
    positions=cid.to_numpy(dtype='int32')
    good=dates.notna().to_numpy()&created.notna().to_numpy()[positions]
    # 按日计算，避免长历史跨度的纳秒Timedelta溢出。
    creation_days=created.to_numpy(dtype='datetime64[D]').astype('int64')
    invoice_days=dates.to_numpy(dtype='datetime64[D]').astype('int64')
    delta=invoice_days[good]-creation_days[positions[good]]
    p=pd.DataFrame(dict(cid=positions[good],kind=d.counter_type.to_numpy()[good],delta=delta))
    p['before']=(p.delta<0).astype('int32')
    p['before365']=(p.delta < -365).astype('int32')
    p['before730']=(p.delta < -730).astype('int32')
    p['within365']=p.delta.between(0,365).astype('int32')
    p['same_day']=p.delta.eq(0).astype('int32')
    p['after']=p.delta.where(p.delta>=0)
    p['earlier']=p.delta.where(p.delta<0)
    parts=[]
    for scope in ['ALL','ELEC','GAZ']:
        q=p if scope=='ALL' else p.loc[p.kind.eq(scope)]
        f=q.groupby('cid',sort=False).agg(n=('delta','size'),before=('before','sum'),
            before365=('before365','sum'),before730=('before730','sum'),delta_sum=('delta','sum'),
            within365=('within365','sum'),same_day=('same_day','sum'),first=('delta','min'),last=('delta','max'),
            first_after=('after','min'),last_before=('earlier','max')).reset_index()
        f['scope']=scope
        parts.append(f)
    return pd.concat(parts,ignore_index=True)


def collapse(parts):
    p=pd.concat(parts,ignore_index=True)
    return p.groupby(['cid','scope'],sort=False,as_index=False).agg(REDUCE)


def from_summary(summary,clients):
    frames=[]
    positions=np.arange(len(clients))
    for scope in ['ALL','ELEC','GAZ']:
        s=summary.loc[summary.scope.eq(scope)].set_index('cid').reindex(positions)
        n=s.n.where(s.n>0)
        f=pd.DataFrame(index=clients.index)
        f['valid_date_bills']=s.n.fillna(0).to_numpy()
        f['before_creation_count']=s.before.fillna(0).to_numpy()
        for field,label in [('before','before_creation_share'),('before365','before_more365_share'),
                            ('before730','before_more730_share'),('within365','within_first365_share'),
                            ('same_day','on_creation_date_share')]:
            f[label]=(s[field]/n).to_numpy()
        f['first_invoice_minus_creation_days']=s['first'].to_numpy()
        f['last_invoice_minus_creation_days']=s['last'].to_numpy()
        f['mean_invoice_minus_creation_days']=(s.delta_sum/n).to_numpy()
        f['first_nonnegative_invoice_days']=s.first_after.to_numpy()
        f['closest_pre_creation_gap_days']=(-s.last_before).to_numpy()
        f.columns=[f'{scope}_v32_account_time_{c}' for c in f]
        frames.append(f)
    created=pd.to_datetime(clients.creation_date,format='%d/%m/%Y',errors='coerce')
    calendar=pd.DataFrame(index=clients.index)
    calendar['creation_day']=created.dt.day
    calendar['creation_weekday']=created.dt.dayofweek
    calendar['creation_dayofyear']=created.dt.dayofyear
    calendar['creation_weekofyear']=created.dt.isocalendar().week.astype('float64')
    calendar['creation_is_month_start']=created.dt.is_month_start.astype('float64').where(created.notna())
    calendar['creation_is_month_end']=created.dt.is_month_end.astype('float64').where(created.notna())
    calendar['creation_is_year_start']=created.dt.is_year_start.astype('float64').where(created.notna())
    calendar['creation_date_missing']=created.isna().astype('float64')
    calendar.columns=[f'ALL_v32_account_time_{c}' for c in calendar]
    result=pd.concat(frames+[calendar],axis=1)
    for name in ['first_invoice_minus_creation_days','last_invoice_minus_creation_days','before_creation_share']:
        result[f'ALL_v32_account_time_elec_minus_gaz_{name}']=result[f'ELEC_v32_account_time_{name}']-result[f'GAZ_v32_account_time_{name}']
    result=result.replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.shape==(len(clients),47) and result.index.is_unique
    return result


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    files=[f'{s}/{kind}_{s}.csv' for s in ['train','test'] for kind in ['client','invoice']]
    specification=dict(code_sha256=digest(__file__),pandas=pd.__version__,numpy=np.__version__,
                       creation_format='%d/%m/%Y',invoice_format='%Y-%m-%d',
                       inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files})
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    clients=pd.concat([pd.read_csv(BASE/s/f'client_{s}.csv',usecols=['client_id','creation_date']) for s in ['train','test']],ignore_index=True).set_index('client_id')
    assert clients.index.is_unique and len(clients)==193562
    parts=[]
    for split in ['train','test']:
        for n,d in enumerate(pd.read_csv(BASE/split/f'invoice_{split}.csv',usecols=['client_id','counter_type','invoice_date'],chunksize=400000),1):
            parts.append(summarize_invoices(d,clients))
            print(f'开户—账单日期 {split} 第{n}批',flush=True)
    summary=collapse(parts)
    result=from_summary(summary,clients)
    result.to_pickle(cache)
    manifest=dict(specification=specification,features_sha256=digest(cache),shape=list(result.shape),
                  note='仅用提供的开户和账单日期。早于开户是日期关系，不被断言为欺诈。无有效日期对照时份额和间隔保留缺失；计数为0。')
    guard.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('开户—账单日期特征已保存：'+str(result.shape),flush=True)
    return result


if __name__=='__main__':
    additions()
