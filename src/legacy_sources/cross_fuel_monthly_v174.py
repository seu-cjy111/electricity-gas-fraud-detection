"""Label-free, jointly observed monthly fuel deviations using frozen v148 allocation."""
from pathlib import Path
import sys,json,gc,time
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
import pandas as pd
from monthly_profile_features_v148 import monthly_records,RAW,VIEW,sha
OUT=BASE/'outputs/v174_cross_fuel'
FIELDS=['shared_months','shared_union_share','shared_span_coverage','end_lag_e','end_lag_g',
 'level_correlation','log_ratio_mean','log_ratio_std','change_correlation',
 'e_drop_g_stable','g_drop_e_stable','both_drop','e_zero_g_positive','g_zero_e_positive',
 'both_zero','residual_pair_share','residual_correlation','residual_gap_std',
 'e_only_low','g_only_low','both_low','e_only_low_max_run','g_only_low_max_run']+[
 f'{kind}_recent{n}_delta' for kind in ['log_ratio','residual_gap'] for n in [6,12]]

def describe(monthly,index):
    result=pd.DataFrame(index=pd.RangeIndex(len(index)),columns=FIELDS,dtype='float64')
    result['shared_months']=0.
    if len(monthly):
        p=monthly.copy();p['log']=np.log1p(p.usage);p['season']=p.month.mod(12)
        g=p.groupby(['cid','fuel','season'],sort=False).log
        p['residual']=(p.log-g.transform('mean')).where(g.transform('size')>=3)
        e=p.loc[p.fuel.eq(0),['cid','month','usage','log','residual']]
        z=p.loc[p.fuel.eq(1),['cid','month','usage','log','residual']]
        pair=e.merge(z,on=['cid','month'],how='inner',suffixes=('_e','_g'),validate='one_to_one').sort_values(['cid','month']).reset_index(drop=True)
        if len(pair):
            cid=pair.cid;groups=pair.groupby('cid',sort=False);counts=groups.size()
            def put(name,values):result.loc[values.index,name]=values
            def avg(name,values):put(name,values.groupby(cid).mean())
            def corr(name,a,b):
                ok=a.notna()&b.notna();a=a.where(ok);b=b.where(ok)
                ga=a.groupby(cid);gb=b.groupby(cid)
                cov=(a*b).groupby(cid).mean()-ga.mean()*gb.mean()
                den=ga.std(ddof=0)*gb.std(ddof=0)
                put(name,(cov/den.where(den>1e-12)).clip(-1,1).where(ga.count()>=12))
            put('shared_months',counts)
            total=p.groupby('cid').size();put('shared_union_share',counts/(total-counts))
            put('shared_span_coverage',counts/(groups.month.max()-groups.month.min()+1))
            put('end_lag_e',e.groupby('cid').month.max()-groups.month.max())
            put('end_lag_g',z.groupby('cid').month.max()-groups.month.max())
            corr('level_correlation',pair.log_e,pair.log_g)
            pair['log_ratio']=pair.log_e-pair.log_g
            avg('log_ratio_mean',pair.log_ratio);put('log_ratio_std',groups.log_ratio.std())
            contiguous=groups.month.diff().eq(1)
            de=groups.log_e.diff().where(contiguous);dg=groups.log_g.diff().where(contiguous)
            corr('change_correlation',de,dg)
            avg('e_drop_g_stable',((de<-np.log(2))&(dg>=-.1)).astype(float).where(contiguous))
            avg('g_drop_e_stable',((dg<-np.log(2))&(de>=-.1)).astype(float).where(contiguous))
            avg('both_drop',((de<-np.log(2))&(dg<-np.log(2))).astype(float).where(contiguous))
            for name,flag in [('e_zero_g_positive',pair.usage_e.eq(0)&pair.usage_g.gt(0)),('g_zero_e_positive',pair.usage_g.eq(0)&pair.usage_e.gt(0)),('both_zero',pair.usage_e.eq(0)&pair.usage_g.eq(0))]:avg(name,flag.astype(float))
            valid=pair.residual_e.notna()&pair.residual_g.notna();avg('residual_pair_share',valid.astype(float))
            corr('residual_correlation',pair.residual_e,pair.residual_g)
            pair['residual_gap']=(pair.residual_e-pair.residual_g).where(valid)
            put('residual_gap_std',groups.residual_gap.std())
            for name,flag in [('e_only_low',(pair.residual_e<-np.log(2))&(pair.residual_g>=-.1)),('g_only_low',(pair.residual_g<-np.log(2))&(pair.residual_e>=-.1)),('both_low',(pair.residual_e<-np.log(2))&(pair.residual_g<-np.log(2)))]:
                avg(name,flag.astype(float).where(valid))
                if name!='both_low':
                    boundary=cid.ne(cid.shift())|~contiguous|flag.ne(flag.shift())|~valid
                    run=boundary.cumsum();length=run.map(run.groupby(run).size())
                    put(name+'_max_run',length.where(flag,0).where(valid).groupby(cid).max())
            age=groups.month.transform('max')-pair.month
            for kind in ['log_ratio','residual_gap']:
                for n in [6,12]:
                    recent=pair[kind].where(age<n).groupby(cid).mean()
                    prior=pair[kind].where(age.between(n,2*n-1)).groupby(cid).mean()
                    put(f'{kind}_recent{n}_delta',recent-prior)
    result.index=index
    result=result.rename(columns=lambda x:'JOINT174_'+x).astype('float32')
    assert not np.isinf(result.to_numpy()).any()
    return result

def additions():
    OUT.mkdir(exist_ok=True);cache=OUT/'features.pkl';guard=OUT/'manifest.json'
    files=[BASE/s/f'client_{s}.csv' for s in ['train','test']]+[VIEW/s/f'invoice_{s}.csv' for s in ['train','test']]
    spec=dict(code_sha256=sha(__file__),allocator_sha256=sha('monthly_profile_features_v148.py'),
        inputs={str(p.relative_to(BASE)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in files},
        label_free=True,observed_shared_months_only=True,own_season_support_minimum=3,fields=FIELDS)
    if cache.exists():
        old=json.loads(guard.read_text(encoding='utf-8'));assert old['specification']==spec and old['features_sha256']==sha(cache)
        return pd.read_pickle(cache)
    outputs=[]
    for split in ['train','test']:
        clients=pd.Index(pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id']).client_id,name='client_id')
        carry=None;seen=set();parts=[]
        def process(data):
            ids=pd.Index(data.client_id.drop_duplicates(),name='client_id')
            months,_=monthly_records(data,ids)
            return describe(months,ids)
        for n,chunk in enumerate(pd.read_csv(VIEW/split/f'invoice_{split}.csv',usecols=RAW,dtype={'counter_number':'string'},chunksize=150000),1):
            data=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
            blocks=data.loc[data.client_id.ne(data.client_id.shift()),'client_id'].tolist()
            assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks)
            last=data.client_id.iloc[-1];done=data.loc[data.client_id.ne(last)];carry=data.loc[data.client_id.eq(last)].copy()
            if len(done):
                piece=process(done);parts.append(piece);seen.update(piece.index)
            state=dict(phase='building_monthly_cross_features',split=split,batch=n,processed_clients=len(seen),total_clients=len(clients),updated_at=time.strftime('%Y-%m-%d %H:%M:%S'))
            (OUT/'progress.json').write_text(json.dumps(state),encoding='utf-8')
            print(json.dumps(state),flush=True);del data,done,chunk;gc.collect()
        if carry is not None and len(carry):
            piece=process(carry);assert not seen.intersection(piece.index);parts.append(piece)
        outputs.append(pd.concat(parts).reindex(clients))
    result=pd.concat(outputs);assert len(result)==193562 and result.index.is_unique and result.shape[1]==len(FIELDS)
    tmp=cache.with_suffix('.tmp');result.to_pickle(tmp);tmp.replace(cache)
    guard.write_text(json.dumps(dict(specification=spec,features_sha256=sha(cache),shape=list(result.shape)),indent=2),encoding='utf-8')
    print('Joint174 features complete '+str(result.shape),flush=True)
    return result

def preflight():
    m=np.arange(24000,24048);idx=pd.Index(['a','b','c'],name='client_id')
    rows=[]
    for cid in [0,1]:
        for fuel in [0,1]:
            for i,month in enumerate(m):
                value=10 if i>=36 and fuel==cid else 100
                rows.append(dict(cid=cid,fuel=fuel,month=month,usage=value))
    rows.extend(dict(cid=2,fuel=0,month=month,usage=100) for month in m)
    p=pd.DataFrame(rows);a=describe(p,idx);b=describe(p.sample(frac=1,random_state=174),idx)
    pd.testing.assert_frame_equal(a,b)
    assert a.loc['a','JOINT174_e_only_low']>0 and a.loc['a','JOINT174_g_only_low']==0
    assert a.loc['a','JOINT174_e_only_low']==a.loc['b','JOINT174_g_only_low']
    assert a.loc['c','JOINT174_shared_months']==0 and pd.isna(a.loc['c','JOINT174_level_correlation'])
    missing=describe(p.loc[~((p.cid==0)&(p.fuel==1)&(p.month==m[-1]))],idx)
    assert missing.loc['a','JOINT174_shared_months']==47 and missing.loc['a','JOINT174_both_zero']==0
    print('Joint174 preflight passed: missing fuel/month, swap symmetry, row order, seasonal drop.',flush=True)

if __name__=='__main__':
    preflight()
    if '--preflight-only' not in sys.argv:additions()
