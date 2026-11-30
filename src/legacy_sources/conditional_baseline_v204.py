"""Exact204 baseline, with original monthly174 residual coefficient tracked."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import read_json,digest
from conditional_baseline_v200 import Baseline200
BASE=Path(__file__).resolve().parent
class Baseline204:
    def __init__(self,ctx):
        self.ctx=ctx;self.old=Baseline200(ctx);self.cfg=read_json('outputs/submission_v204/candidate_configuration.json');self.r=self.cfg['selected'];assert self.r['mode']=='replace_monthly';self.report=read_json('outputs/v204_hard_search/report.json');self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            d=self.old.data(tag);root=BASE/self.cfg['model']['folder'];m=read_json(root/f'{tag}_metrics.json');assert digest(root/f'{tag}.txt')==m['model_sha256'] and digest(root/f'{tag}.csv')==m['prediction_sha256'];frame=pd.read_csv(root/f'{tag}.csv',float_precision='round_trip').set_index('client_id');ix=self.ctx.index[d['query']];assert frame.index.is_unique and len(frame)==len(ix) and np.array_equal(frame.loc[ix,'target'],self.ctx.y.loc[ix]);rank=frame.loc[ix,'prediction'].rank(pct=True).to_numpy();score=d['score']+self.r['weight']*d['monthly_effective_weight']*(rank-d['monthly_rank']);auc=float(roc_auc_score(self.ctx.y.iloc[d['query']],score));known=next(r for r in self.report['confirmation'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12;self.cache[tag]=dict(query=d['query'],score=score,auc=auc,monthly_rank=d['monthly_rank'],monthly_effective_weight=d['monthly_effective_weight']*(1-self.r['weight']))
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        assert mode=='replace_monthly';return d['score']+weight*d['monthly_effective_weight']*(rank-d['monthly_rank'])
