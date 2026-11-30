"""Retrospective combination of cached205/206/207 view predictions; no refits."""
from pathlib import Path
import sys,time
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from conditional_baseline_v204 import Baseline204
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
OUT=BASE/'outputs/v212_multiview_search'
SOURCES={205:'outputs/v205_selected_search/v205_selected_tree',206:'outputs/v206_reconstruction_search/v206_reconstruction_tree',207:'outputs/v207_attention_raw_search/v207_attention_raw_tree'}

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic();plan=dict(source_baseline=204,views=SOURCES,combinations=[[205,206,207],[205,207],[206,207],[205,206]],replacement_weights=[.25,.5,1.],representation='Mean within-query percentile ranks of cached student predictions, replacing original174 residual monthly branch.',selection='Select first2 positive mean recipe, evaluate unchanged all6 historical splits. All underlying6fold results already viewed; this is retrospective reuse, never new independent confirmation.',runner_sha256=digest(__file__),no_new_cv_models=True);guard(OUT/'plan.json',plan);ctx=Experiment();base=Baseline204(ctx);cache={};hashes={}
    def ranks(tag,version):
        key=(tag,version)
        if key not in cache:
            d=base.data(tag);root=BASE/SOURCES[version];p=root/f'{tag}.csv';m=read_json(root/f'{tag}_metrics.json');assert digest(p)==m['prediction_sha256'] and digest(root/f'{tag}.txt')==m['model_sha256'];f=pd.read_csv(p,float_precision='round_trip').set_index('client_id').loc[ctx.index[d['query']]];assert np.array_equal(f.target,ctx.y.iloc[d['query']]);cache[key]=f.prediction.rank(pct=True).to_numpy();hashes[f'{version}/{tag}']=digest(p)
        return cache[key]
    def score(tag,r):
        d=base.data(tag);rank=np.mean([ranks(tag,k) for k in r['views']],axis=0);return d['score']+r['weight']*d['monthly_effective_weight']*(rank-d['monthly_rank'])
    rows=[dict(views=v,weight=w,scores=[],gains=[]) for v in plan['combinations'] for w in plan['replacement_weights']]
    for tag in ['fold_1','fold_2']:
        d=base.data(tag)
        for r in rows:
            auc=float(roc_auc_score(ctx.y.iloc[d['query']],score(tag,r)));r['scores'].append(auc);r['gains'].append(auc-d['auc']);r['mean_gain']=float(np.mean(r['gains']))
        save_json(OUT/'screening.json',rows);print(dict(tag=tag,best_mean_gain=max(r['mean_gain'] for r in rows)),flush=True)
    eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']:
            d=base.data(tag);auc=float(roc_auc_score(ctx.y.iloc[d['query']],score(tag,selected)));known207=next(r for r in read_json('outputs/v207_attention_raw_search/report.json')['confirmation'] if r['tag']==tag);results.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc'],gain_vs207=auc-known207['auc']));print(results[-1],flush=True)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0);beats207=bool(results and np.mean([r['gain_vs207'] for r in results[:5]])>0 and results[-1]['gain_vs207']>0);guard(OUT/'source_hashes.json',hashes);save_json(OUT/'report.json',dict(selected=selected,screening=rows,confirmation=results,validated_positive=passed,beats207_mean_and_alternative=beats207,elapsed_seconds=round(time.monotonic()-start,1),new_cv_models_trained=0,post_confirmation_analysis=True,independent_new_test=False,no_submission_generated=True));print(dict(passed=passed,beats207=beats207),flush=True)

if __name__=='__main__':main()
