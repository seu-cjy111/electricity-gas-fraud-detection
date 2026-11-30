"""Explicit exploratory export: positive fivefold mean, failed historical alternative, no promotion."""
from pathlib import Path
import sys,time,gc
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb,joblib
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_array,hash_ids
from verified_cached_weights_v225 import load as weights
from export_ranking_tail_v269 import full_frame
OUT=BASE/'outputs/submission_v275_exploratory'

def main():
    cv=BASE/'outputs/v275_leaf_head';report=read_json(cv/'report.json');check=read_json(cv/'independent_check.json');uncertainty=read_json(cv/'paired_bootstrap.json')
    assert check['passed'] and len(report['confirmation'])==6 and len(check['checks'])==8
    mean=float(np.mean([v['gain'] for v in report['confirmation'][:5]]));assert mean>0
    # This export deliberately does not change the original validation verdict.
    assert report['validated_positive'] is False
    OUT.mkdir(exist_ok=True);start=time.monotonic();source=BASE/'outputs/submission_v244/full_readout.txt';old=read_json(BASE/'outputs/submission_v244/candidate_verification.json')['full_model'];assert digest(source)==old['sha256']
    selected=report['selected'];xa,m=full_frame('train');xb,_=full_frame('test');aids=xa.index.to_numpy(dtype=str);bids=xb.index.to_numpy(dtype=str);y=np.load(m['files']['train_y']['path'])
    matrix=read_json(BASE/'outputs/submission_v244/full_matrix.json');assert hash_array(xa.to_numpy(dtype='float64'))==matrix['train_matrix_sha256'] and hash_array(y)==matrix['training_labels_sha256']
    parent=BASE/'outputs/submission_v248/submission_v248.csv'
    config=dict(version=275,status='exploratory_only_not_promoted',baseline=248,baseline_sha256=digest(parent),selected=selected,reference_C=selected['reference_C'],actual_C=selected['reference_C']*10000/len(y),source_model=str(source.resolve()),source_model_sha256=old['sha256'],training_ids_sha256=hash_ids(aids),test_ids_sha256=hash_ids(bids),report_sha256=digest(cv/'report.json'),independent_check_sha256=digest(cv/'independent_check.json'),paired_bootstrap_sha256=digest(cv/'paired_bootstrap.json'),original_validation_passed=False,failed_alternative_gain=report['confirmation'][-1]['gain'],code={p:digest(BASE/p) for p in ['export_leaf_head_v275.py','export_ranking_tail_v269.py','verified_cached_weights_v225.py']})
    guard(OUT/'candidate_configuration.json',config)
    tree=lgb.Booster(model_file=str(source));pa=tree.predict(xa,pred_leaf=True,num_threads=2).astype('int32');pb=tree.predict(xb,pred_leaf=True,num_threads=2).astype('int32');del xa,xb;gc.collect()
    path=OUT/'full_leaf_head.joblib'
    if not path.exists():
        enc=OneHotEncoder(categories=[np.arange(t['num_leaves']) for t in tree.dump_model()['tree_info']],handle_unknown='error',sparse_output=True,dtype=np.float64);x=enc.fit_transform(pa);w,wr=weights('full_train',aids,y,np.array([],dtype=str));head=LogisticRegression(C=config['actual_C'],solver='lbfgs',class_weight='balanced',max_iter=600,tol=1e-6,random_state=275)
        print(dict(round=275,phase='fitting_exploratory_full_leaf_head',clients=len(y),leaf_columns=x.shape[1]),flush=True)
        with threadpool_limits(limits=2):head.fit(x,y,sample_weight=w)
        assert int(head.n_iter_.max())<600;joblib.dump(dict(encoder=enc,classifier=head,source_model=str(source.resolve()),source_model_sha256=old['sha256']),path,compress=3);save_json(OUT/'full_training.json',dict(weights_manifest_sha256=wr,weights_sha256=hash_array(w),iterations=int(head.n_iter_.max()),no_test_labels=True));del x
    bundle=joblib.load(path)
    with threadpool_limits(limits=2):p=bundle['classifier'].predict_proba(bundle['encoder'].transform(pb))[:,1]
    forecasts=OUT/'customer_forecasts.csv';pd.DataFrame(dict(client_id=bids,prediction=p)).to_csv(forecasts,index=False)
    sample=pd.read_csv(BASE/'SampleSubmission.csv').client_id;newrank=pd.Series(p,index=bids).loc[sample].rank(pct=True).to_numpy();base=pd.read_csv(parent,float_precision='round_trip').set_index('client_id').loc[sample,'target'].to_numpy();refs={}
    for v in [225,226,244]:
        fp=BASE/f'outputs/submission_v246/model{v}_corrected_forecasts.csv';frame=pd.read_csv(fp,float_precision='round_trip').set_index('client_id').loc[sample];refs[str(v)]=dict(path=str(fp.resolve()),sha256=digest(fp),rank=frame.prediction.rank(pct=True).to_numpy())
    w=selected['weight'];mode=selected['mode']
    if mode=='add':score=base+w*(newrank-base)
    elif mode=='replace_global244_mix':score=base+.05*w*(newrank-(.75*refs['226']['rank']+.25*refs['244']['rank']))
    else:
        from full_readout_baseline_v226 import data
        d=data();assert d['ids'].equals(sample);score=base+w*d['weighted_effective_weight']*(newrank-refs['225']['rank'])
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    output=OUT/'submission_v275_exploratory.csv';pd.DataFrame(dict(client_id=sample,target=score)).to_csv(output,index=False)
    back=pd.read_csv(output,float_precision='round_trip');assert len(back)==58069 and back.client_id.is_unique and back.client_id.equals(sample) and np.array_equal(back.target,score)
    save_json(OUT/'fusion_references.json',{k:{kk:vv for kk,vv in v.items() if kk!='rank'} for k,v in refs.items()})
    assert digest(source)==old['sha256'] and digest(parent)==config['baseline_sha256'] and all(digest(BASE/p)==h for p,h in config['code'].items())
    save_json(OUT/'candidate_verification.json',dict(file=str(output.resolve()),sha256=digest(output),rows=58069,status='exploratory_only_not_promoted',five_fold_mean_auc=float(np.mean([v['auc'] for v in report['confirmation'][:5]])),five_fold_mean_gain=mean,alternative_auc=report['confirmation'][-1]['auc'],alternative_gain=report['confirmation'][-1]['gain'],original_validation_passed=False,full_head_sha256=digest(path),forecasts_sha256=digest(forecasts),online_gain_unknown=True,uploaded_by_agent=False,best_online_pointer_unchanged=True,elapsed_seconds=round(time.monotonic()-start,1)))
    print(dict(round=275,file=str(output.resolve()),status='exploratory_only_pending_independent_replay'),flush=True)

if __name__=='__main__':main()
