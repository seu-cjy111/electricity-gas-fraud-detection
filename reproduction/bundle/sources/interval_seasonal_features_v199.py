"""Per-meter seasonal harmonic regression on invoice coverage; no fraud labels."""
from pathlib import Path
import sys,time,gc
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from monthly_profile_features_v148 import RAW,VIEW,sha
from v18_support import read_json,save_json
from fast_goss_search_v139 import guard
from audit_interval_seasonality_v199 import design
OUT=BASE/'outputs/v199_interval_features'
MEASURES=['valid_bills','nonoverlap_bills','overlap_share','meter_count','usable_meter_share',
    'season_rank','annual_amplitude','semiannual_amplitude','annual_cos','annual_sin','annual_phase_cos','annual_phase_sin',
    'curve_negative_share','fit_rmse_log','fit_low_share','residual_slope_year',
    'history_bills','forecast_bills','forecast_mean','forecast_min','forecast_std','forecast_low_share','forecast_last','meanrate_log']
FIELDS=[f'INTERVAL199_{fuel}_{m}' for fuel in ['ELEC','GAZ'] for m in MEASURES]
PENALTY=np.diag([.1,2.,2.,2.,2.]);PRIOR=np.array([.1,0,0,0,0])
TABLE=design(np.repeat(np.arange(12),24),np.tile(np.arange(1,25),12)).reshape(12,24,5)

def fit(x,rate):
    scale=float(np.mean(rate));y=rate/scale if scale>1e-12 else np.ones(len(rate));rank=int(np.linalg.matrix_rank(x,tol=1e-8))
    if len(rate)<8 or rank<3:return None,scale,rank
    beta=np.linalg.solve(x.T@x+PENALTY,x.T@y+PRIOR);return beta,scale,rank

def clean(data,index):
    assert 'target' not in data
    cid=data.client_id.map(pd.Series(np.arange(len(index)),index=index));assert cid.notna().all()
    fuel=data.counter_type.map({'ELEC':0,'GAZ':1});d=pd.to_datetime(data.invoice_date,format='%Y-%m-%d',errors='coerce');period=pd.to_numeric(data.months_number,errors='coerce')
    levels=data[[f'consommation_level_{j}' for j in range(1,5)]].apply(pd.to_numeric,errors='coerce');energy=levels.sum(axis=1,min_count=4)
    meter=data.counter_number.astype('string').str.strip().str.replace(r'\.0$','',regex=True)
    good=fuel.notna()&d.notna()&period.between(1,24)&period.mod(1).eq(0)&levels.ge(0).all(axis=1)&np.isfinite(energy)&pd.to_numeric(meter,errors='coerce').gt(0)
    q=pd.DataFrame(dict(cid=cid[good].to_numpy(dtype='int32'),fuel=fuel[good].to_numpy(dtype='int8'),meter=meter[good].to_numpy(),end=(d[good].dt.year*12+d[good].dt.month-1).to_numpy(dtype='int32'),period=period[good].to_numpy(dtype='int16'),rate=(energy[good]/period[good]).to_numpy(dtype='float64')))
    # Identical intervals contribute one averaged observation; contradictory overlaps are excluded from fitting.
    q=q.groupby(['cid','fuel','meter','end','period'],sort=True,as_index=False).rate.mean();q['start']=q.end-q.period+1
    return q.sort_values(['cid','fuel','meter','start','end'],kind='stable').reset_index(drop=True)

def meter_stats(q):
    end=q.end.to_numpy();start=q.start.to_numpy();rate=q.rate.to_numpy();period=q.period.to_numpy();n=len(q)
    previous=np.r_[-np.inf,np.maximum.accumulate(end)[:-1]];following=np.r_[start[1:],np.inf]
    overlap=(previous>=start)|(following<=end);keep=~overlap;e=end[keep];st=start[keep];v=rate[keep];p=period[keep]
    r={m:np.nan for m in MEASURES};r.update(valid_bills=n,nonoverlap_bills=int(keep.sum()),overlap_share=float(overlap.mean()),meter_count=1.,usable_meter_share=0.,history_bills=0.,forecast_bills=0.)
    if not len(v):return r
    r['meanrate_log']=float(np.log1p(v.mean()));x=TABLE[e%12,p-1];beta,scale,rank=fit(x,v);r['season_rank']=rank
    if beta is not None:
        r['usable_meter_share']=1.;a=float(np.hypot(*beta[1:3]));grid=TABLE[np.arange(12),np.zeros(12,dtype=int)]@beta
        pred=np.maximum(x@beta,.05)*scale;err=np.log1p(v)-np.log1p(pred);tc=e-e.mean();slope=float(12*np.dot(tc,err-err.mean())/np.dot(tc,tc)) if np.dot(tc,tc)>0 else np.nan
        r.update(annual_amplitude=a,semiannual_amplitude=float(np.hypot(*beta[3:5])),annual_cos=float(beta[1]),annual_sin=float(beta[2]),
            annual_phase_cos=float(beta[1]/a) if a>1e-6 else np.nan,annual_phase_sin=float(beta[2]/a) if a>1e-6 else np.nan,
            curve_negative_share=float((grid<0).mean()),fit_rmse_log=float(np.sqrt(np.mean(err**2))),fit_low_share=float((err<-np.log(2)).mean()),residual_slope_year=slope)
    cut=int(e.max())-12;history=e<=cut;query=st>cut;r['history_bills']=int(history.sum())
    old,oldscale,_=fit(x[history],v[history]) if history.any() else (None,0,0)
    if old is not None and query.any():
        z=np.log1p(v[query])-np.log1p(np.maximum(x[query]@old,.05)*oldscale);recent_end=e[query];r.update(forecast_bills=len(z),forecast_mean=float(z.mean()),forecast_min=float(z.min()),forecast_std=float(z.std()),forecast_low_share=float((z<-np.log(2)).mean()),forecast_last=float(z[np.argmax(recent_end)]))
    return r

def describe(data,index):
    q=clean(data,index);rows=[]
    for (cid,fuel,meter),ix in q.groupby(['cid','fuel','meter'],sort=False).indices.items():
        r=meter_stats(q.iloc[ix]);r.update(cid=cid,fuel=fuel);rows.append(r)
    result=pd.DataFrame(index=pd.RangeIndex(len(index)),columns=FIELDS,dtype='float64')
    for fuel,label in [(0,'ELEC'),(1,'GAZ')]:
        prefix=f'INTERVAL199_{label}_'
        for key in ['valid_bills','nonoverlap_bills','meter_count','history_bills','forecast_bills']:result[prefix+key]=0.
        if not rows:continue
        a=pd.DataFrame(rows);a=a.loc[a.fuel.eq(fuel)]
        if not len(a):continue
        for key in MEASURES:
            if key in ['valid_bills','nonoverlap_bills','meter_count','history_bills','forecast_bills']:v=a.groupby('cid')[key].sum()
            elif key=='forecast_min':v=a.groupby('cid')[key].min()
            else:
                weights=(a.forecast_bills if key.startswith('forecast_') else a.valid_bills if key=='overlap_share' else a.nonoverlap_bills).where(a[key].notna(),0)
                v=(a[key].fillna(0)*weights).groupby(a.cid).sum()/weights.groupby(a.cid).sum().replace(0,np.nan)
            result.loc[v.index,prefix+key]=v
    result.index=index;result=result.astype('float32');assert not np.isinf(result.to_numpy()).any();return result

def preflight():
    rows=[]
    for cid in ['stable','drop','zero']:
        for t in range(72):
            rate=100. if cid!='zero' else 0.
            if cid=='drop' and t>=60:rate=20.
            rows.append(dict(client_id=cid,counter_type='ELEC',counter_number='1',invoice_date=f'{2000+t//12:04d}-{t%12+1:02d}-01',months_number=1,consommation_level_1=rate,consommation_level_2=0,consommation_level_3=0,consommation_level_4=0))
    p=pd.DataFrame(rows);index=pd.Index(['stable','drop','zero','missing'],name='client_id');r=describe(p,index);prefix='INTERVAL199_ELEC_'
    assert abs(r.loc['stable',prefix+'forecast_mean'])<1e-6 and r.loc['drop',prefix+'forecast_mean']<-1
    assert r.loc['zero',prefix+'annual_amplitude']<1e-6 and r.loc['zero',prefix+'fit_rmse_log']<1e-6 and r.loc['missing',prefix+'valid_bills']==0
    pd.testing.assert_frame_equal(r,describe(p.sample(frac=1,random_state=199),index));pd.testing.assert_frame_equal(r,describe(pd.concat([p,p],ignore_index=True),index))
    overlap=p.loc[p.client_id.eq('stable')].iloc[:2].copy();overlap['months_number']=2;overlap['consommation_level_1']=200;z=describe(overlap,index);assert z.loc['stable',prefix+'nonoverlap_bills']==0 and z.loc['stable',prefix+'overlap_share']==1
    annual=p.loc[p.client_id.eq('stable')].iloc[::12].copy();annual['months_number']=12;annual['consommation_level_1']=1200;z=describe(annual,index);assert pd.isna(z.loc['stable',prefix+'annual_amplitude'])
    # A replacement meter with a lower constant rate must not create a within-meter drop.
    switched=p.loc[p.client_id.eq('stable')].copy();late=switched.index[36:];switched.loc[late,'counter_number']='2';switched.loc[late,'consommation_level_1']=10;z=describe(switched,index);assert abs(z.loc['stable',prefix+'forecast_mean'])<1e-6
    periods=np.tile(np.array([1,2,4,3]),18);end=24000+np.cumsum(periods);x=TABLE[end%12,periods-1];v=x@np.array([100,50,20,10,0]);q=pd.DataFrame(dict(end=end,start=end-periods+1,period=periods,rate=v));s=meter_stats(q);assert s['annual_amplitude']>.3 and s['fit_rmse_log']<.15
    print('199 preflight passed: stable/zero/drop, duplicate/permutation invariance, overlapping intervals, unsupported annual bills, changed meter and known seasonal exposure.',flush=True)

def additions():
    OUT.mkdir(exist_ok=True);cache=OUT/'features.pkl';inputs=[BASE/s/f'client_{s}.csv' for s in ['train','test']]+[VIEW/s/f'invoice_{s}.csv' for s in ['train','test']]
    spec=dict(builder_sha256=sha(__file__),design_sha256=sha('audit_interval_seasonality_v199.py'),inputs={str(p.relative_to(BASE)):dict(size=p.stat().st_size,mtime_ns=p.stat().st_mtime_ns) for p in inputs},labels_used=False,fields=FIELDS,
        unit='Individual client/fuel/meter; duplicated identical coverage averaged; all conflicting overlaps excluded from regression.',
        regression='Mean-normalized monthly rate vs averaged covered-month annual/semiannual harmonics; ridge diag(.1,2,2,2,2), prior(1,0,0,0,0); at least8 bills and rank3.',
        forecast='Training intervals end no later than last_end-12; query intervals start strictly after cut. Normalize with historical rates only.',
        aggregation='Counts summed; forecast minimum is minimum across meters; other metrics weighted by supporting bill counts. No real monthly recovery claim.')
    guard(OUT/'plan.json',spec)
    if cache.exists():
        meta=read_json(OUT/'manifest.json');assert meta['specification']==spec and sha(cache)==meta['features_sha256'];return pd.read_pickle(cache)
    outputs=[];start=time.monotonic()
    for split in ['train','test']:
        index=pd.Index(pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id']).client_id,name='client_id');carry=None;seen=set();parts=[]
        def process(data):
            ids=pd.Index(data.client_id.drop_duplicates(),name='client_id');return describe(data,ids)
        for batch,chunk in enumerate(pd.read_csv(VIEW/split/f'invoice_{split}.csv',usecols=RAW,dtype={'counter_number':'string'},chunksize=100000),1):
            data=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk;blocks=data.loc[data.client_id.ne(data.client_id.shift()),'client_id'].tolist();assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks)
            last=data.client_id.iloc[-1];done=data.loc[data.client_id.ne(last)];carry=data.loc[data.client_id.eq(last)].copy()
            if len(done):piece=process(done);parts.append(piece);seen.update(piece.index)
            state=dict(phase='building_interval_features',split=split,batch=batch,processed_clients=len(seen),total_clients=len(index),elapsed_seconds=round(time.monotonic()-start,1),updated_at=time.strftime('%Y-%m-%d %H:%M:%S'));save_json(OUT/'progress.json',state);print(state,flush=True);del data,done,chunk;gc.collect()
        if carry is not None and len(carry):piece=process(carry);assert not seen.intersection(piece.index);parts.append(piece)
        outputs.append(pd.concat(parts).reindex(index))
    result=pd.concat(outputs);assert result.shape==(193562,48) and result.index.is_unique and not np.isinf(result.to_numpy()).any();result.to_pickle(cache);save_json(OUT/'manifest.json',dict(specification=spec,features_sha256=sha(cache),shape=list(result.shape)));return result

if __name__=='__main__':
    preflight()
    if '--preflight-only' not in sys.argv:additions()
