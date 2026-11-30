"""Exact online225 baseline; original174 is fully replaced by weighted225."""
from pathlib import Path
import numpy as np,pandas as pd
from conditional_baseline_v222 import Baseline222
from exact_auc_comparison import auc_fraction
from v18_support import read_json,digest
BASE=Path(__file__).resolve().parent
class Baseline225:
    def __init__(self,ctx):
        self.ctx=ctx;self.old=Baseline222(ctx);self.report=read_json('outputs/v225_frozen_readout/report.json');assert self.report['selected']['mode']=='replace_monthly' and self.report['selected']['weight']==1.;assert digest(BASE/'outputs/submission_v225/submission_v225.csv')=='fdeddccdc6a88ff790add12b302d5f6a407ee4e3cbde7c01cbd079a55141f3af';self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            d=self.old.data(tag);root=BASE/'outputs/v225_frozen_readout/student';p=root/f'{tag}.csv';m=read_json(root/f'{tag}_metrics.json');assert digest(p)==m['prediction_sha256'] and digest(root/f'{tag}.txt')==m['model_sha256'];f=pd.read_csv(p,float_precision='round_trip').set_index('client_id');assert f.index.is_unique and len(f)==len(d['query']);f=f.loc[self.ctx.index[d['query']]];assert np.array_equal(f.target,self.ctx.y.iloc[d['query']]);rank=f.prediction.rank(pct=True).to_numpy();score=d['score']+d['monthly_effective_weight']*(rank-d['monthly_rank']);value=float(auc_fraction(self.ctx.y.iloc[d['query']].to_numpy(),score));known=next(x for x in self.report['confirmation'] if x['tag']==tag);assert abs(value-known['auc'])<1e-12;self.cache[tag]=dict(query=d['query'],score=score,auc=value,new_rank=d['new_rank'],weighted_rank=rank,weighted_effective_weight=d['monthly_effective_weight'],retired_monthly_rank=d['monthly_rank'])
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        if mode=='replace_222':return d['score']+weight*.05*(rank-d['new_rank'])
        assert mode=='replace_225';return d['score']+weight*d['weighted_effective_weight']*(rank-d['weighted_rank'])
