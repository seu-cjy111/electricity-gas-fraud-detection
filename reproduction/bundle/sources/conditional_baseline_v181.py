"""Exact fold predictions and component influence for verified conditional180."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import read_json
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
BASE=Path(__file__).resolve().parent
class Baseline180:
    def __init__(self,ctx):
        self.ctx=ctx;self.base=read_json('v166_candidate_config.json');self.monthly=read_json('outputs/v178_reliability/selection.json')['selected'];self.dart=read_json('outputs/v180_dart_reliability/selection.json')['selected']
        self.p178=read_json('outputs/v178_reliability/plan.json');self.p180=read_json('outputs/v180_dart_reliability/plan.json');self.frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index]
        self.a=self.monthly['weight']*support(self.frame,self.monthly['recipe']);self.d=self.dart['weight']*gate(self.frame,self.dart['recipe']);self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            ctx=self.ctx;_,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
            original=ctx.blend(self.base,tag);monthly=pd.Series(ctx.prediction(self.p178['model'],tag)).rank(pct=True).to_numpy();dart=pd.Series(ctx.prediction(self.p180['dart_model'],tag)).rank(pct=True).to_numpy()
            first=original+self.a[b]*(monthly-original);score=first+self.d[b]*(dart-first)
            auc=float(roc_auc_score(ctx.y.iloc[b],score));known=next(r for r in self.dart['results'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12
            self.cache[tag]=dict(score=score,monthly_rank=monthly,monthly_effective_weight=self.a[b]*(1-self.d[b]),auc=auc,query=b)
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        assert mode=='replace_monthly';return d['score']+weight*d['monthly_effective_weight']*(rank-d['monthly_rank'])
