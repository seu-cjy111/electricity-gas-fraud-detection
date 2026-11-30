"""Full226 score, global226 rank and unchanged weighted225 cohort."""
from full_baseline_v226 import data as current
from full_baseline_v225 import data as old
def data():
    d=current();p=old();assert d['ids'].equals(p['ids']);return dict(ids=d['ids'],score=d['score'],new_rank=d['global_rank'],weighted_rank=p['weighted_rank'],weighted_effective_weight=p['weighted_effective_weight'])
