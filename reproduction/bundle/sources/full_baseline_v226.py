"""Full226 score decomposed into its95% core and5% new global readout."""
from pathlib import Path
import numpy as np,pandas as pd
from full_baseline_v225 import data as old_data
from v18_support import read_json,digest
BASE=Path(__file__).resolve().parent
def data():
    d=old_data();ids=d['ids'];path=BASE/'outputs/submission_v226/submission_v226.csv';assert digest(path)=='3cbddc86ecdb4825472ea014e40f81031d872a6c056c14040e263e0c7a67d647';score=pd.read_csv(path,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();ranks={}
    for n in [225,226,227]:
        ref=read_json(BASE/f'outputs/submission_v{n}/candidate_verification.json')['full_model']['customer_forecasts'];assert digest(ref['path'])==ref['sha256'];f=pd.read_csv(ref['path'],float_precision='round_trip').set_index('client_id');assert f.index.is_unique and len(f)==len(ids);ranks[n]=f.loc[ids,'prediction'].rank(pct=True).to_numpy()
    assert np.max(np.abs(score-(d['score']+.05*(ranks[226]-d['new_rank']))))<1e-15;core=(score-.05*ranks[226])/.95;confidence=1/(1+(np.ptp(np.stack([ranks[n] for n in [225,226,227]]),axis=0)/.1)**2);return dict(ids=ids,score=score,global_rank=ranks[226],core=core,confidence=confidence)
