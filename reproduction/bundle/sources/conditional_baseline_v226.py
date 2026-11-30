"""Frozen226 baseline and its global5% weighted full-head branch."""
from pathlib import Path
import numpy as np,pandas as pd
from conditional_baseline_v225 import Baseline225
from exact_auc_comparison import auc_fraction
from v18_support import read_json,digest
BASE=Path(__file__).resolve().parent
class Baseline226:
    def __init__(self,ctx):
        self.ctx=ctx;self.old=Baseline225(ctx);self.report=read_json('outputs/v226_frozen_readout/report.json');assert self.report['selected']['mode']=='replace_222' and self.report['selected']['weight']==1.;assert digest(BASE/'outputs/submission_v226/submission_v226.csv')=='3cbddc86ecdb4825472ea014e40f81031d872a6c056c14040e263e0c7a67d647';self.cache={}
    def data(self,tag):
        if tag not in self.cache:
            d=self.old.data(tag);ranks={225:d['weighted_rank']}
            for number in [226,227]:
                root=BASE/f'outputs/v{number}_frozen_readout/student';m=read_json(root/f'{tag}_metrics.json');p=root/f'{tag}.csv';assert digest(p)==m['prediction_sha256'] and digest(root/f'{tag}.txt')==m['model_sha256'];f=pd.read_csv(p,float_precision='round_trip').set_index('client_id');assert f.index.is_unique and len(f)==len(d['query']);f=f.loc[self.ctx.index[d['query']]];assert np.array_equal(f.target,self.ctx.y.iloc[d['query']]);ranks[number]=f.prediction.rank(pct=True).to_numpy()
            score=d['score']+.05*(ranks[226]-d['new_rank']);value=float(auc_fraction(self.ctx.y.iloc[d['query']].to_numpy(),score));known=next(v for v in self.report['confirmation'] if v['tag']==tag);assert abs(value-known['auc'])<1e-12;core=(score-.05*ranks[226])/.95;confidence=1/(1+(np.ptp(np.stack([ranks[n] for n in [225,226,227]]),axis=0)/.1)**2);self.cache[tag]=dict(query=d['query'],score=score,auc=value,global_rank=ranks[226],core=core,confidence=confidence)
        return self.cache[tag]
