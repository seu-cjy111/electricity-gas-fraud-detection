"""Exact215 historical scores and remaining original174 coefficient."""
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from v18_support import read_json,digest
from conditional_baseline_v204 import Baseline204
BASE=Path(__file__).resolve().parent
SOURCES={206:'outputs/v206_reconstruction_search/v206_reconstruction_tree',207:'outputs/v207_attention_raw_search/v207_attention_raw_tree',210:'outputs/v210_attention_category_search/v210_attention_category_tree'}

class Baseline215:
    def __init__(self,ctx):
        self.ctx=ctx;self.old=Baseline204(ctx);self.report=read_json('outputs/v215_consensus_confidence/report.json');self.cache={};assert digest(BASE/'outputs/submission_v215/submission_v215.csv')=='61cf4c5d6df32995f5025679c9962be71ef182552f741f55b0f70a8c71179eea'
    def data(self,tag):
        if tag not in self.cache:
            d=self.old.data(tag);ranks=[]
            for version in [206,207,210]:
                root=BASE/SOURCES[version];m=read_json(root/f'{tag}_metrics.json');p=root/f'{tag}.csv';assert digest(p)==m['prediction_sha256'];f=pd.read_csv(p,float_precision='round_trip').set_index('client_id');assert f.index.is_unique and len(f)==len(d['query']);f=f.loc[self.ctx.index[d['query']]];assert np.array_equal(f.target,self.ctx.y.iloc[d['query']]);ranks.append(f.prediction.rank(pct=True).to_numpy())
            certainty=1/(1+(np.ptp(np.stack(ranks),axis=0)/.1)**2);s214=d['score']+.25*d['monthly_effective_weight']*(np.sum(ranks,axis=0)-3*d['monthly_rank']);score=d['score']+certainty*(s214-d['score']);auc=float(roc_auc_score(self.ctx.y.iloc[d['query']],score));known=next(r for r in self.report['confirmation'] if r['tag']==tag);assert abs(auc-known['auc'])<1e-12;self.cache[tag]=dict(query=d['query'],score=score,auc=auc,monthly_rank=d['monthly_rank'],monthly_effective_weight=d['monthly_effective_weight']*(1-.75*certainty),consensus_confidence=certainty)
        return self.cache[tag]
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        assert mode=='replace_monthly';return d['score']+weight*d['monthly_effective_weight']*(rank-d['monthly_rank'])
