"""226 baseline with explicit global226 and cohort225 replacement roles."""
import pandas as pd
from conditional_baseline_v226 import Baseline226
class ReadoutBaseline226(Baseline226):
    def data(self,tag):
        d=super().data(tag);old=self.old.data(tag);return dict(query=d['query'],score=d['score'],auc=d['auc'],new_rank=d['global_rank'],weighted_rank=old['weighted_rank'],weighted_effective_weight=old['weighted_effective_weight'])
    def mix(self,tag,p,mode,weight):
        d=self.data(tag);rank=pd.Series(p).rank(pct=True).to_numpy()
        if mode=='add':return d['score']+weight*(rank-d['score'])
        if mode=='replace_global226':return d['score']+weight*.05*(rank-d['new_rank'])
        assert mode=='replace_cohort225';return d['score']+weight*d['weighted_effective_weight']*(rank-d['weighted_rank'])
