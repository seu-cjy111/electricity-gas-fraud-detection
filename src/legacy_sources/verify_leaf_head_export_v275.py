"""Independent full275 exploratory CSV and native leaf-logistic replay; never promotes pointers."""
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb,joblib
from scipy.special import expit
from scipy.stats import rankdata
from v18_support import read_json,save_json,digest
from export_ranking_tail_v269 import full_frame
OUT=BASE/'outputs/submission_v275_exploratory'

def main():
    record=read_json(OUT/'candidate_verification.json');config=read_json(OUT/'candidate_configuration.json')
    assert record['original_validation_passed'] is False and record['status']=='exploratory_only_not_promoted'
    assert all(digest(BASE/p)==h for p,h in config['code'].items()) and digest(OUT/'full_leaf_head.joblib')==record['full_head_sha256'] and digest(OUT/'customer_forecasts.csv')==record['forecasts_sha256'] and digest(OUT/'submission_v275_exploratory.csv')==record['sha256']
    positions=np.unique(np.linspace(0,58068,1024,dtype=int));frame,_=full_frame('test',positions=positions);tree=lgb.Booster(model_file=config['source_model']);assert digest(config['source_model'])==config['source_model_sha256'];leaves=tree.predict(frame,pred_leaf=True,num_threads=2).astype('int32')
    bundle=joblib.load(OUT/'full_leaf_head.joblib');enc=bundle['encoder'];head=bundle['classifier'];coef=np.asarray(head.coef_).reshape(-1);margin=np.full(len(frame),np.asarray(head.intercept_).reshape(-1)[0]);offset=0
    for j,levels in enumerate(enc.categories_):
        assert np.array_equal(levels,np.arange(len(levels)));margin+=coef[offset+leaves[:,j]];offset+=len(levels)
    assert offset==len(coef);native=head.predict_proba(enc.transform(leaves))[:,1];assert np.allclose(native,expit(margin),rtol=0,atol=1e-12)
    forecasts=pd.read_csv(OUT/'customer_forecasts.csv',float_precision='round_trip').set_index('client_id');assert forecasts.index.is_unique and len(forecasts)==58069
    assert np.allclose(native,forecasts.loc[frame.index,'prediction'],rtol=0,atol=1e-12)
    ids=pd.read_csv(BASE/'SampleSubmission.csv').client_id;parent=BASE/'outputs/submission_v248/submission_v248.csv';assert digest(parent)==config['baseline_sha256']
    base=pd.read_csv(parent,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();new=rankdata(forecasts.loc[ids,'prediction'],method='average')/len(ids);refs=read_json(OUT/'fusion_references.json');ranks={}
    for version,ref in refs.items():
        assert digest(ref['path'])==ref['sha256'];f=pd.read_csv(ref['path'],float_precision='round_trip').set_index('client_id').loc[ids];ranks[version]=rankdata(f.prediction,method='average')/len(ids)
    row=config['selected'];w=row['weight']
    if row['mode']=='add':score=(1-w)*base+w*new
    elif row['mode']=='replace_global244_mix':score=base+.05*w*(new-(.75*ranks['226']+.25*ranks['244']))
    else:
        from full_readout_baseline_v226 import data
        d=data();assert d['ids'].equals(ids);score=base+w*d['weighted_effective_weight']*(new-ranks['225'])
    result=pd.read_csv(OUT/'submission_v275_exploratory.csv',float_precision='round_trip');assert result.columns.tolist()==['client_id','target'] and result.client_id.equals(ids) and result.client_id.is_unique and len(result)==58069 and result.target.between(0,1).all()
    error=float(np.max(np.abs(score-result.target.to_numpy())));assert error<2e-15
    save_json(OUT/'independent_replay.json',dict(passed=True,csv_sha256=record['sha256'],native_queries_checked=len(positions),independent_leaf_coefficient_sum_verified=True,full_fusion_max_difference=error,rows=58069,status='exploratory_only_not_promoted',online_gain_unknown=True,best_online_pointer_unchanged=True,verifier_sha256=digest(__file__)))
    print(dict(round=275,passed=True,file=str((OUT/'submission_v275_exploratory.csv').resolve()),max_error=error,sha256=record['sha256']),flush=True)

if __name__=='__main__':main()
