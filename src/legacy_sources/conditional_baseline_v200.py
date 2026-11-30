"""Exact frozen200 baseline over196, using frozen199 expert and quality mask."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import read_json,digest
from conditional_baseline_v196 import Baseline196
from cached_interval_support_v200 import quality
BASE=Path(__file__).resolve().parent
class Baseline200:
    def __init__(self,ctx):
        self.ctx=ctx;self.old=Baseline196(ctx);self.cfg=read_json('outputs/submission_v200/candidate_configuration.json');self.report=read_json('outputs/v200_interval_support/report.json');self.r=self.cfg['selected'];f=pd.read_pickle(BASE/'outputs/v199_interval_features/features.pkl').loc[ctx.index];self.q=quality(f,self.r['rule']);self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            d=self.old.data(tag);root=BASE/self.cfg['model']['folder'];m=read_json(root/f'{tag}_metrics.json');assert digest(root/f'{tag}.csv')==m['prediction_sha256'] and digest(root/f'{tag}.txt')==m['model_sha256'];frame=pd.read_csv(root/f'{tag}.csv').set_index('client_id');ix=self.ctx.index[d['query']];assert frame.index.is_unique and len(frame)==len(ix) and np.array_equal(frame.loc[ix,'target'],self.ctx.y.loc[ix]);p=frame.loc[ix,'prediction'].rank(pct=True).to_numpy();a=self.r['weight']*self.q[d['query']];score=d['score']+a*(p-d['score']);auc=float(roc_auc_score(self.ctx.y.iloc[d['query']],score));known=next(r for r in self.report['confirmation'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12
            self.cache[tag]=dict(query=d['query'],score=score,auc=auc,monthly_rank=d['monthly_rank'],monthly_effective_weight=d['monthly_effective_weight']*(1-a))
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        assert mode=='replace_monthly';return d['score']+weight*d['monthly_effective_weight']*(rank-d['monthly_rank'])
