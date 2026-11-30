"""Full-data ranking continuation only after six-split positive validation and replay."""
from pathlib import Path
from fractions import Fraction
import sys,argparse,time,gc,shutil
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb
from scipy.special import expit
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids,hash_array
from ranking_tail_objective_v269 import RankingTail

def full_frame(role,positions=None):
    source=BASE/'outputs/submission_v222/full_tabm';m=read_json(source/'input_manifest.json')
    ids=np.load(m['files'][role+'_ids']['path']);cfg=read_json(BASE/'outputs/submission_v244/candidate_configuration.json')
    if role=='train':
        ref=m['files']['train_x'];assert digest(ref['path'])==ref['sha256'];paths=[Path(ref['path'])]+[BASE/'outputs/submission_v244/full_features'/name/'train.npy' for name in ['pool','heads']]
        for name,p in zip(['pool','heads'],paths[1:]):assert digest(p)==read_json(p.parent/'manifest.json')['features']['train']['sha256']
    else:
        receipt=read_json(BASE/'outputs/v246_corrected_inference/input_receipt.json');raw=BASE/'outputs/v246_corrected_inference/test_x.npy';assert digest(raw)==receipt['corrected_test_array_sha256'] and hash_ids(ids)==receipt['test_ids_sha256']
        neural=read_json(BASE/'outputs/v246_corrected_inference/weighted244/manifest.json');paths=[raw]+[Path(neural['files'][name]['path']) for name in ['pool','heads']]
        assert all(digest(v['path'])==v['sha256'] for v in neural['files'].values())
    arrays=[np.load(p,mmap_mode='r') if positions is None else np.load(p,mmap_mode='r')[positions] for p in paths]
    if positions is not None:ids=ids[positions]
    frame=pd.DataFrame(np.concatenate(arrays,axis=1),index=ids,columns=cfg['columns'])
    prefix=lgb.Booster(model_file=str(BASE/'outputs/submission_v244/full_readout.txt'))
    for col,levels in zip(m['categorical'],prefix.pandas_categorical):frame[col]=pd.Categorical(frame[col],categories=levels)
    return frame,m

def main(number):
    cv=BASE/f'outputs/v{number}_ranking_tail';r=read_json(cv/'report.json');check=read_json(cv/'independent_check.json');plan=read_json(cv/'plan.json')
    assert r['validated_positive'] and check['validated_positive'] and len(check['checks'])==6
    gains=[Fraction(v['exact_gain']['numerator'],v['exact_gain']['denominator']) for v in r['confirmation']]
    assert sum(gains[:5],Fraction(0))>0 and gains[-1]>0 and all(digest(BASE/p)==h for p,h in plan['code'].items())
    assert shutil.disk_usage(BASE).free>20*2**30
    out=BASE/f'outputs/submission_v{number}';out.mkdir(exist_ok=True);start=time.monotonic()
    source=BASE/'outputs/submission_v244/full_readout.txt';source_ref=read_json(BASE/'outputs/submission_v244/candidate_verification.json')['full_model'];assert digest(source)==source_ref['sha256']
    xa,m=full_frame('train');xb,_=full_frame('test');y=np.load(m['files']['train_y']['path'])
    old_matrix=read_json(BASE/'outputs/submission_v244/full_matrix.json');assert hash_array(xa.to_numpy(dtype='float64'))==old_matrix['train_matrix_sha256'] and hash_array(y)==old_matrix['training_labels_sha256']
    prefix=lgb.Booster(model_file=str(source));before=prefix.predict(xb,raw_score=True,num_threads=2)
    saved=pd.read_csv(BASE/'outputs/submission_v246/model244_corrected_forecasts.csv',float_precision='round_trip').set_index('client_id').loc[xb.index]
    assert np.allclose(expit(before),saved.prediction,rtol=0,atol=1e-12)
    config=dict(baseline=248,baseline_sha256=digest(BASE/'outputs/submission_v248/submission_v248.csv'),selected=r['selected'],parameters=plan['parameters'],mode=plan['mode'],prefix_model=str(source.resolve()),prefix_sha256=digest(source),prefix_iterations=prefix.current_iteration(),extra_trees=80,columns=xa.columns.tolist(),cv_report_sha256=digest(cv/'report.json'),cv_check_sha256=digest(cv/'independent_check.json'),train_matrix_sha256=old_matrix['train_matrix_sha256'],test_matrix_sha256=hash_array(xb.to_numpy(dtype='float64')),corrected_input_receipt_sha256=digest(BASE/'outputs/v246_corrected_inference/input_receipt.json'),code={p:digest(BASE/p) for p in ['export_ranking_tail_v269.py','ranking_tail_objective_v269.py']})
    guard(out/'candidate_configuration.json',config);path=out/'full_readout.txt'
    if not path.exists():
        params=plan['parameters'].copy();params['objective']=RankingTail(plan['mode'],seed=269)
        def heartbeat(env):
            if (env.iteration+1-prefix.current_iteration())%20==0:print(dict(round=number,phase='training_full_ranking_tail',added=env.iteration+1-prefix.current_iteration(),total_new=80),flush=True)
        heartbeat.order=20
        model=lgb.LGBMClassifier(**params);model.fit(xa,y,init_model=prefix,callbacks=[heartbeat]);model.booster_.save_model(str(path));del model
    model=lgb.Booster(model_file=str(path));assert model.current_iteration()==prefix.current_iteration()+80
    assert np.allclose(model.predict(xb,num_iteration=prefix.current_iteration(),raw_score=True,num_threads=2),before,rtol=0,atol=1e-12)
    p=expit(model.predict(xb,raw_score=True,num_threads=2));assert np.array_equal(p,expit(lgb.Booster(model_file=str(path)).predict(xb,raw_score=True,num_threads=2)))
    fp=out/'customer_forecasts.csv';pd.DataFrame(dict(client_id=xb.index,prediction=p)).to_csv(fp,index=False)
    ids=pd.read_csv(BASE/'SampleSubmission.csv').client_id;newrank=pd.Series(p,index=xb.index).loc[ids].rank(pct=True).to_numpy()
    del xa,xb,model;gc.collect()
    parent=BASE/'outputs/submission_v248/submission_v248.csv';base=pd.read_csv(parent,float_precision='round_trip').set_index('client_id').loc[ids,'target'].to_numpy();row=r['selected'];w=row['weight'];refs={}
    for v in [225,226,244]:
        path_ref=BASE/f'outputs/submission_v246/model{v}_corrected_forecasts.csv';frame=pd.read_csv(path_ref,float_precision='round_trip').set_index('client_id').loc[ids];refs[str(v)]=dict(path=str(path_ref.resolve()),sha256=digest(path_ref));refs[str(v)]['rank']=frame.prediction.rank(pct=True).to_numpy()
    if row['mode']=='add':score=base+w*(newrank-base)
    elif row['mode']=='replace_global244_mix':score=base+.05*w*(newrank-(.75*refs['226']['rank']+.25*refs['244']['rank']))
    else:
        from full_readout_baseline_v226 import data
        d=data();assert d['ids'].equals(ids);score=base+w*d['weighted_effective_weight']*(newrank-refs['225']['rank'])
    assert np.isfinite(score).all() and ((score>=0)&(score<=1)).all()
    output=out/f'submission_v{number}.csv';pd.DataFrame(dict(client_id=ids,target=score)).to_csv(output,index=False)
    readback=pd.read_csv(output,float_precision='round_trip');assert readback.client_id.equals(ids) and readback.client_id.is_unique and len(readback)==58069 and np.array_equal(readback.target,score)
    save_json(out/'fusion_references.json',{k:{kk:vv for kk,vv in v.items() if kk!='rank'} for k,v in refs.items()})
    assert digest(source)==source_ref['sha256'] and digest(parent)==config['baseline_sha256'] and all(digest(BASE/p)==h for p,h in config['code'].items())
    save_json(out/'candidate_verification.json',dict(file=str(output.resolve()),sha256=digest(output),rows=58069,five_fold_mean_auc=float(np.mean([v['auc'] for v in r['confirmation'][:5]])),mean_gain_vs248=float(sum(gains[:5],Fraction(0))/5),alternative_auc=r['confirmation'][-1]['auc'],alternative_gain_vs248=float(gains[-1]),full_model_sha256=digest(path),forecast_sha256=digest(fp),prefix_unchanged=True,corrected248_baseline_preserved=True,old_submissions_unchanged=True,uploaded_by_agent=False,online_gain_unknown=True,elapsed_seconds=round(time.monotonic()-start,1)))
    print(dict(round=number,phase='exported_pending_independent_replay',file=str(output.resolve())),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round',dest='number',type=int,choices=[269,270],required=True);main(p.parse_args().number)
