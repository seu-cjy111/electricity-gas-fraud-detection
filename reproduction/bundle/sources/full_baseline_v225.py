"""Frozen full225 scores and weighted branch for new replacements."""
from pathlib import Path
import numpy as np,pandas as pd
from full_baseline_v222 import data as old_data
from v18_support import read_json,digest
BASE=Path(__file__).resolve().parent
def data():
    d=old_data();path=BASE/'outputs/submission_v225/submission_v225.csv';assert digest(path)=='fdeddccdc6a88ff790add12b302d5f6a407ee4e3cbde7c01cbd079a55141f3af';score=pd.read_csv(path,float_precision='round_trip').set_index('client_id').loc[d['ids'],'target'].to_numpy();ref=read_json(path.parent/'candidate_verification.json')['full_model']['customer_forecasts'];assert digest(ref['path'])==ref['sha256'];rank=pd.read_csv(ref['path'],float_precision='round_trip').set_index('client_id').loc[d['ids'],'prediction'].rank(pct=True).to_numpy();assert np.max(np.abs(score-(d['score']+d['monthly_effective_weight']*(rank-d['monthly_rank']))))<1e-15;return dict(ids=d['ids'],score=score,new_rank=d['new_rank'],weighted_rank=rank,weighted_effective_weight=d['monthly_effective_weight'],retired_monthly_rank=d['monthly_rank'])
