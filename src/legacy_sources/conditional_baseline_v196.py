"""Exact frozen196 reconstruction, plus replacement of its conditional monthly expert."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import read_json,digest
from cached_dynamic_pruning_v194 import row_weights,score_standard,forward
from cached_robust_fusion_v195 import robust
from cached_reliability_v177 import support
from cached_dart_reliability_v180 import gate
BASE=Path(__file__).resolve().parent
class Baseline196:
    def __init__(self,ctx):
        self.ctx=ctx;self.base=read_json('v166_candidate_config.json');self.parent=read_json('outputs/submission_v196/candidate_configuration.json');self.cfg=self.parent['base193_configuration']
        self.keys=[k for k,w in self.cfg['updated_base_weights'].items() if w>0];self.w=np.array([self.cfg['updated_base_weights'][k] for k in self.keys]);self.previous=read_json('outputs/v196_robust_fusion/report.json')
        frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index];assert digest(BASE/'outputs/v174_cross_fuel/features.pkl')==self.cfg['feature_sha256']
        self.u=support(frame,self.cfg['monthly_shape']);self.g=gate(frame,self.cfg['dart_shape']);self.p178=read_json('outputs/v178_reliability/plan.json');self.p180=read_json('outputs/v180_dart_reliability/plan.json');self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            ctx=self.ctx;_,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
            r=pd.DataFrame({k:ctx.prediction(self.base['models'][k],tag) for k in self.keys}).rank(pct=True).to_numpy();w=row_weights(self.w,self.keys,self.cfg['conditional_reduction'],self.u[b],self.g[b]);s=score_standard(r,w);br=self.parent['robust_recipe'];c=robust(r,w,'trimmed',br['rule']['trim']);s+=br['blend']*(c-s)
            m=pd.Series(ctx.prediction(self.p178['model'],tag)).rank(pct=True).to_numpy();d=pd.Series(ctx.prediction(self.p180['dart_model'],tag)).rank(pct=True).to_numpy();score=forward(s,m,d,self.u[b],self.g[b]);auc=float(roc_auc_score(ctx.y.iloc[b],score));known=next(x for x in self.previous['confirmation'] if x['tag']==tag);assert abs(auc-known['auc'])<1e-12
            self.cache[tag]=dict(query=b,score=score,auc=auc,monthly_rank=m,monthly_effective_weight=.3*self.u[b]*(1-.05*self.g[b]))
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        assert mode=='replace_monthly';return d['score']+weight*d['monthly_effective_weight']*(rank-d['monthly_rank'])
