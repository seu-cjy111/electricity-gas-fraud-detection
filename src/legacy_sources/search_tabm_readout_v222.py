"""New readout of already-trained219 features; wait for221 to avoid three simultaneous fits."""
from pathlib import Path
import sys,time
BASE=Path(__file__).resolve().parent
def wait_for_221():
    while not(BASE/'outputs/v221_realmlp/report.json').exists():time.sleep(20)
sys.path.insert(0,str(BASE/'.packages'))
import subprocess,gc
from fractions import Fraction
import numpy as np,pandas as pd,lightgbm as lgb
from refine_v22_weights import Experiment
from conditional_baseline_v215 import Baseline215
from exact_auc_comparison import auc_fraction
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids,hash_array
import embedding_tree_runtime_v159 as neural
OUT=BASE/'outputs/v222_tabm_readout';NEW=[f'TabM222_mean_{j:03d}' for j in range(128)]+[f'TabM222_std_{j:03d}' for j in range(128)]
def pack(v):return dict(numerator=v.numerator,denominator=v.denominator,value=float(v))
def unpack(v):return Fraction(v['numerator'],v['denominator'])
def status(phase,**kw):
    v=dict(current_round=222,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw);save_json('outputs/continuous_search/tabm_readout222_state.json',v);print(v,flush=True)
def main():
    OUT.mkdir(exist_ok=True);status('waiting_for221_completion_no_training');wait_for_221();start=time.monotonic();ctx=Experiment();baseline=Baseline215(ctx);params=read_json('outputs/v205_selected_search/plan.json')['parameters'].copy();params['n_jobs']=2;plan=dict(baseline=215,baseline_csv_sha256=digest(BASE/'outputs/submission_v215/submission_v215.csv'),parameters=params,maximum_rounds=1200,early_stopping=100,features='Existing205 raw+96 original157 plus256 new frozen219 backbone mean/std coordinates',no_new_neural_training=True,neural_source='219 best.pt per same outer fold; validation used for encoder epoch selection, no validation gradients',selection='First2 exact positive mean winner fixed, then five-fold mean and2027 exact gain must both be positive.',weights=dict(add=[.005,.01,.025,.05,.1],replace_monthly=[.25,.5,1.]),independent_new_test=False,code={p:digest(BASE/p) for p in ['search_tabm_readout_v222.py','extract_tabm_features_v222.py','tabm_worker_v219.py','exact_auc_comparison.py','conditional_baseline_v215.py']});guard(OUT/'plan.json',plan);preserved={p.relative_to(BASE).as_posix():digest(p) for p in (BASE/'outputs').glob('submission_v*/submission_v*.csv')};guard(OUT/'preserved_files.json',preserved);cache={}
    def prediction(tag):
        if tag in cache:return cache[tag]
        a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];source=BASE/'outputs/v219_tabm'/tag
        while not(source/'metrics.json').exists():
            status('waiting_for_existing219_encoder',tag=tag);time.sleep(20)
            if (BASE/'outputs/v219_tabm/report.json').exists() and not(source/'metrics.json').exists():raise RuntimeError('Encoder unavailable; no duplicate fit allowed.')
        folder=OUT/'student';folder.mkdir(exist_ok=True);mp=folder/f'{tag}_metrics.json';path=folder/f'{tag}.csv';modelpath=folder/f'{tag}.txt'
        if not mp.exists():
            status('extracting_frozen219_features',tag=tag);subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',str(BASE/'extract_tabm_features_v222.py'),'--tag',tag],cwd=BASE,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));m=read_json(source/'input_manifest.json');assert m['training_ids_sha256']==hash_ids(ctx.index[a]) and m['query_ids_sha256']==hash_ids(ctx.index[b]);rep=BASE/'outputs/v222_tabm_features'/tag;meta=read_json(rep/'manifest.json');assert meta['source_model_unchanged'] and meta['source_probabilities_exactly_replayed'];frames=[]
            for role,ix in [('train',a),('valid',b)]:
                ref=m['files'][role+'_x'];assert digest(ref['path'])==ref['sha256'] and digest(rep/f'{role}.npy')==meta['features'][role]['sha256'];raw=pd.DataFrame(np.load(ref['path']),index=ctx.index[ix],columns=m['columns']);z=np.load(rep/f'{role}.npy');frames.append(raw.join(pd.DataFrame(z,index=raw.index,columns=NEW),validate='one_to_one'))
            xa,xb=frames;neural.categorical(xa,xb,m['categorical']);guard(folder/f'{tag}_configuration.json',dict(plan_sha256=digest(OUT/'plan.json'),source_manifest_sha256=digest(source/'input_manifest.json'),new_features_manifest_sha256=digest(rep/'manifest.json'),training_ids_sha256=hash_ids(ctx.index[a]),query_ids_sha256=hash_ids(ctx.index[b]),training_labels_sha256=hash_array(ctx.y.iloc[a].to_numpy()),train_matrix_sha256=hash_array(xa.to_numpy(dtype='float64')),query_matrix_sha256=hash_array(xb.to_numpy(dtype='float64')),columns=xa.columns.tolist()));status('training_one_tree_on_frozen_features',tag=tag);tick=time.monotonic();fitted=lgb.LGBMClassifier(**params);fitted.fit(xa,ctx.y.iloc[a],eval_set=[(xb,ctx.y.iloc[b])],eval_metric='auc',callbacks=[lgb.early_stopping(100,first_metric_only=True),lgb.log_evaluation(200)]);p=fitted.predict_proba(xb)[:,1];fitted.booster_.save_model(str(modelpath),num_iteration=fitted.best_iteration_);assert np.allclose(p,lgb.Booster(model_file=str(modelpath)).predict(xb),rtol=0,atol=1e-12);pd.DataFrame(dict(client_id=ctx.index[b],target=ctx.y.iloc[b].to_numpy(),prediction=p)).to_csv(path,index=False);save_json(mp,dict(auc=float(auc_fraction(ctx.y.iloc[b].to_numpy(),p)),best_iteration=int(fitted.best_iteration_),prediction_sha256=digest(path),model_sha256=digest(modelpath),saved_model_replay_passed=True,no_new_neural_training=True,elapsed_seconds=round(time.monotonic()-tick,2)));del frames,xa,xb,raw,z,fitted;gc.collect()
        metrics=read_json(mp);assert digest(path)==metrics['prediction_sha256'] and digest(modelpath)==metrics['model_sha256'];frame=pd.read_csv(path,float_precision='round_trip').set_index('client_id');assert frame.index.is_unique and len(frame)==len(b);frame=frame.loc[ctx.index[b]];assert np.array_equal(frame.target,ctx.y.iloc[b]);cache[tag]=frame.prediction.to_numpy();return cache[tag]
    rows=[dict(mode=mode,weight=w,scores=[],gains=[],exact_gains=[]) for mode,weights in plan['weights'].items() for w in weights]
    for i in [1,2]:
        tag=f'fold_{i}';p=prediction(tag);d=baseline.data(tag);y=ctx.y.iloc[d['query']].to_numpy();old=auc_fraction(y,d['score'])
        for r in rows:
            value=auc_fraction(y,baseline.mix(tag,p,r['mode'],r['weight']));delta=value-old;r['scores'].append(float(value));r['gains'].append(float(delta));r['exact_gains'].append(pack(delta));mean=sum([unpack(v) for v in r['exact_gains']],Fraction(0))/len(r['gains']);r['mean_gain']=float(mean);r['exact_mean_gain']=pack(mean)
        save_json(OUT/'screening.json',rows);status('screen_fold_complete',tag=tag,best_mean_gain=max(r['mean_gain'] for r in rows))
    eligible=[r for r in rows if unpack(r['exact_mean_gain'])>0];selected=max(eligible,key=lambda r:unpack(r['exact_mean_gain'])) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']:
            p=prediction(tag);d=baseline.data(tag);y=ctx.y.iloc[d['query']].to_numpy();value=auc_fraction(y,baseline.mix(tag,p,selected['mode'],selected['weight']));delta=value-auc_fraction(y,d['score']);results.append(dict(tag=tag,auc=float(value),baseline_auc=d['auc'],gain=float(delta),exact_gain=pack(delta)));save_json(OUT/'confirmation.json',results);status('confirmation_fold_complete',tag=tag,gain=float(delta))
    passed=bool(results and sum([unpack(r['exact_gain']) for r in results[:5]],Fraction(0))>0 and unpack(results[-1]['exact_gain'])>0);assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in plan['code'].items());save_json(OUT/'report.json',dict(selected=selected,best_attempt=max(rows,key=lambda r:unpack(r['exact_mean_gain'])),screening=rows,confirmation=results,validated_positive=passed,no_new_neural_training=True,old_artifacts_unchanged=True,no_submission_generated=True,independent_new_test=False,elapsed_seconds=round(time.monotonic()-start,1)));status('completed',validated_positive=passed)
if __name__=='__main__':main()
