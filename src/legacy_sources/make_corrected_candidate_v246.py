"""Keep244 validated policy, repair test inputs for225/226/244 replayable branches only."""
from pathlib import Path
import sys,subprocess,gc,time
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids
from full_readout_baseline_v226 import data as baseline_data
ROOT=BASE/'outputs/v246_corrected_inference'
OUT=BASE/'outputs/submission_v246'

def main():
    start=time.monotonic();ROOT.mkdir(exist_ok=True);OUT.mkdir(exist_ok=True)
    audit=read_json('outputs/v246_feature_cache_audit/report.json')
    assert audit['training_values_bitwise_unchanged'] and audit['test_overrides_verified_against_raw_invoices']
    assert digest(audit['override_path'])==audit['override_sha256']
    report=read_json('outputs/v244_frozen_readout/report.json')
    cvcheck=read_json('outputs/v244_frozen_readout/independent_check.json')
    parent=read_json('outputs/submission_v244/candidate_verification.json')
    replay=read_json('outputs/submission_v244/independent_replay.json')
    assert report['validated_positive'] and cvcheck['validated_positive'] and replay['csv_sha256']==parent['sha256']
    assert digest(parent['file'])==parent['sha256']
    selection=report['selected'];assert selection['mode']=='replace_global226' and selection['weight']==.25
    source=BASE/'outputs/submission_v222/full_tabm';m=read_json(source/'input_manifest.json')
    testids=np.load(m['files']['test_ids']['path']);patch=pd.read_pickle(audit['override_path']).loc[testids]
    ref=m['files']['test_x'];assert digest(ref['path'])==ref['sha256']
    raw=np.load(ref['path']);old_raw=raw.copy();changed=[]
    for col in audit['aliases']:
        if col in m['columns']:
            j=m['columns'].index(col);raw[:,j]=patch[col].to_numpy(dtype='float64');changed.append(col)
    assert changed
    unchanged=[j for j,c in enumerate(m['columns']) if c not in changed]
    assert np.array_equal(raw[:,unchanged],old_raw[:,unchanged],equal_nan=True)
    path=ROOT/'test_x.npy'
    if path.exists():assert np.array_equal(np.load(path),raw,equal_nan=True)
    else:np.save(path,raw,allow_pickle=False)
    guard(ROOT/'input_receipt.json',dict(original_input_manifest_sha256=digest(source/'input_manifest.json'),
        original_test_array_sha256=ref['sha256'],corrected_test_array_sha256=digest(path),
        training_array_sha256=m['files']['train_x']['sha256'],training_array_unchanged=True,
        overrides_sha256=audit['override_sha256'],test_ids_sha256=hash_ids(testids),affected_columns=changed,
        affected_customers=int(np.any(~np.isclose(raw[:,[m['columns'].index(c) for c in changed]],
                  old_raw[:,[m['columns'].index(c) for c in changed]],rtol=0,atol=0,equal_nan=True),axis=1).sum())))
    for variant in ['original222','weighted244']:
        subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',
            str(BASE/'corrected_test_tabm_features_v246.py'),'--variant',variant],cwd=BASE,check=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    forecasts={};old_forecasts={};model_refs={}
    for version in [225,226,244]:
        folder=BASE/f'outputs/submission_v{version}';cfg=read_json(folder/'candidate_configuration.json')
        receipt=read_json(folder/'candidate_verification.json');model_ref=receipt['full_model']
        assert digest(model_ref['path'])==model_ref['sha256']
        model=lgb.Booster(model_file=model_ref['path']);variant='weighted244' if version==244 else 'original222'
        features=read_json(ROOT/variant/'manifest.json')
        for f in features['files'].values():assert digest(f['path'])==f['sha256']
        pool=np.load(features['files']['pool']['path']);head=np.load(features['files']['heads']['path'])
        arrays=[raw,pool]+([head] if len(cfg['columns'])==1636 else [])
        assert cfg['columns'][:356]==m['columns']
        frame=pd.DataFrame(np.concatenate(arrays,axis=1),index=testids,columns=cfg['columns'])
        cats=[c for c in frame if c in m['categorical']]
        assert len(cats)==len(model.pandas_categorical)
        for c,levels in zip(cats,model.pandas_categorical):frame[c]=pd.Categorical(frame[c],categories=levels)
        assert model.feature_name()==frame.columns.tolist()
        prediction=model.predict(frame,num_threads=4)
        assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
        out=OUT/f'model{version}_corrected_forecasts.csv'
        pd.DataFrame(dict(client_id=testids,prediction=prediction)).to_csv(out,index=False)
        forecasts[version]=pd.Series(prediction,index=testids)
        oldref=model_ref['customer_forecasts'];assert digest(oldref['path'])==oldref['sha256']
        old=pd.read_csv(oldref['path'],float_precision='round_trip').set_index('client_id')
        old_forecasts[version]=old.loc[testids,'prediction']
        model_refs[str(version)]=dict(path=model_ref['path'],sha256=model_ref['sha256'],
            corrected_forecasts=str(out.resolve()),corrected_forecasts_sha256=digest(out))
        del frame,arrays,pool,head,model;gc.collect()
    d=baseline_data();ids=d['ids'];base=pd.read_csv(parent['file'],float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy()
    new_rank={n:forecasts[n].loc[ids].rank(pct=True).to_numpy() for n in forecasts}
    old_rank={n:old_forecasts[n].loc[ids].rank(pct=True).to_numpy() for n in old_forecasts}
    #244 = unchanged historical core + .0375*rank226 + .0125*rank244; cohort225 has its own known coefficient.
    coefficients={225:d['weighted_effective_weight'],226:np.full(len(ids),.05*(1-selection['weight'])),244:np.full(len(ids),.05*selection['weight'])}
    expected=d['score']+.05*selection['weight']*(old_rank[244]-old_rank[226])
    assert np.max(np.abs(base-expected))<1e-15
    score=base.copy()
    for n in [225,226,244]:score+=coefficients[n]*(new_rank[n]-old_rank[n])
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    path=OUT/'submission_v246.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(path,index=False)
    saved=pd.read_csv(path,float_precision='round_trip')
    assert saved.client_id.equals(ids) and saved.client_id.is_unique and len(saved)==58069
    assert np.array_equal(saved.target,score)
    config=dict(parent=244,parent_csv_sha256=parent['sha256'],selection=selection,
        feature_audit_sha256=digest(BASE/'outputs/v246_feature_cache_audit/report.json'),
        corrected_input_receipt_sha256=digest(ROOT/'input_receipt.json'),models=model_refs,
        corrected_components=[225,226,244],historical_other_components_not_replayed=True,
        training_and_validation_features_bitwise_unchanged=True,no_training=True,no_test_labels_used=True,
        code={p:digest(BASE/p) for p in ['make_corrected_candidate_v246.py','corrected_test_tabm_features_v246.py']})
    guard(OUT/'candidate_configuration.json',config)
    receipt=dict(file=str(path.resolve()),sha256=digest(path),rows=58069,
        five_fold_mean_auc=parent['five_fold_mean_auc'],mean_gain_vs226=parent['mean_gain_vs226'],
        alternative_auc=parent['alternative_auc'],alternative_gain_vs226=parent['alternative_gain_vs226'],
        cv_metrics_inherited_from244_with_unchanged_train_features=True,
        test_feature_fix_gain_not_measurable_without_test_labels=True,no_new_fraud_auc_claimed=True,
        no_training=True,original_caches_and_models_unchanged=True,uploaded_by_agent=False,
        elapsed_seconds=round(time.monotonic()-start,1))
    save_json(OUT/'candidate_verification.json',receipt);print(receipt,flush=True)

if __name__=='__main__':main()
