"""Exact full222 score and its two replaceable components."""
from pathlib import Path
import numpy as np,pandas as pd
from full_baseline_v215 import data as old_data
from v18_support import read_json,digest
BASE=Path(__file__).resolve().parent
def data():
    d=old_data();ids=d['ids'];path=BASE/'outputs/submission_v222/submission_v222.csv';assert digest(path)=='5bdd07456318998c6b05884b356ea3c3fae92ae19aea5dbfb847120fe06f8b57';score=pd.read_csv(path,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();ref=read_json(path.parent/'candidate_verification.json')['full_model']['customer_forecasts'];assert digest(ref['path'])==ref['sha256'];rank=pd.read_csv(ref['path'],float_precision='round_trip').set_index('client_id').loc[ids,'prediction'].rank(pct=True).to_numpy();assert np.max(np.abs(score-(d['score']+.05*(rank-d['score']))))<1e-15;return dict(ids=ids,score=score,new_rank=rank,new_weight=.05,monthly_rank=d['monthly_rank'],monthly_effective_weight=.95*d['monthly_effective_weight'])
