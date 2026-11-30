"""Frozen online222 baseline, tracking its new tree and remaining174 coefficients."""
from pathlib import Path
import numpy as np,pandas as pd
from v18_support import read_json,digest
from exact_auc_comparison import auc_fraction
from conditional_baseline_v215 import Baseline215
BASE=Path(__file__).resolve().parent
class Baseline222:
    def __init__(self,ctx):
        self.ctx=ctx;self.old=Baseline215(ctx);self.report=read_json('outputs/v222_tabm_readout/report.json');self.recipe=self.report['selected'];assert self.recipe['mode']=='add' and self.recipe['weight']==.05;assert digest(BASE/'outputs/submission_v222/submission_v222.csv')=='5bdd07456318998c6b05884b356ea3c3fae92ae19aea5dbfb847120fe06f8b57';self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            d=self.old.data(tag);root=BASE/'outputs/v222_tabm_readout/student';m=read_json(root/f'{tag}_metrics.json');p=root/f'{tag}.csv';assert digest(p)==m['prediction_sha256'] and digest(root/f'{tag}.txt')==m['model_sha256'];f=pd.read_csv(p,float_precision='round_trip').set_index('client_id');assert f.index.is_unique and len(f)==len(d['query']);f=f.loc[self.ctx.index[d['query']]];assert np.array_equal(f.target,self.ctx.y.iloc[d['query']]);rank=f.prediction.rank(pct=True).to_numpy();score=d['score']+.05*(rank-d['score']);value=float(auc_fraction(self.ctx.y.iloc[d['query']].to_numpy(),score));known=next(v for v in self.report['confirmation'] if v['tag']==tag);assert abs(value-known['auc'])<1e-12;self.cache[tag]=dict(query=d['query'],score=score,auc=value,new_rank=rank,new_weight=.05,monthly_rank=d['monthly_rank'],monthly_effective_weight=.95*d['monthly_effective_weight'])
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        if mode=='replace_222':return d['score']+weight*.05*(rank-d['new_rank'])
        assert mode=='replace_monthly';return d['score']+weight*d['monthly_effective_weight']*(rank-d['monthly_rank'])
