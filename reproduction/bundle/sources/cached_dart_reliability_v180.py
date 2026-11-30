"""Post-confirmation cached conservative/smooth reliability search of existing DART fits."""
from pathlib import Path
import sys,time,json
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from cached_reliability_v177 import support
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
OUT=BASE/'outputs/v180_dart_reliability'
def gate(frame,recipe):
    if recipe['type']=='raw_hard':return frame.JOINT174_shared_months.ge(recipe['start']).to_numpy(dtype=float)
    return support(frame,recipe)
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);base=read_json('v166_candidate_config.json');p178=read_json('outputs/v178_reliability/plan.json');s178=read_json('outputs/v178_reliability/selection.json')['selected'];dart=read_json('outputs/v176_dart/predeclared_plan.json')['model']
    recipes=[dict(name='long108_all',type='raw_hard',start=108)]+[dict(name=f'long{m}_reliable',type='hard',start=m) for m in [96,108,120,132]]+[
        dict(name=f'ramp{a}_{b}_reliable',type='ramp',start=a,full=b) for a,b in [(84,132),(96,144),(108,156)]]
    candidates=[dict(recipe=r,weight=w) for r in recipes for w in [.005,.01,.025,.05] if not(r['type']=='raw_hard' and w==.05)]
    plan=dict(baseline='v178_reliability',baseline_csv_sha256=digest(BASE/'outputs/submission_v178/submission_v178.csv'),candidates=candidates,dart_model=dart,
        feature_sha256=p178['feature_sha256'],code_sha256=digest(Path(__file__)),support_code_sha256=digest(BASE/'cached_reliability_v177.py'),
        selection='All cached five folds and2027 participate; require positive mean and alternate vs178, choose maximum mean. No independent confirmation.',
        original179_five_fold_and_alternate_results_seen=True,no_training=True,post_confirmation_tuning=True,no_automatic_upload=True)
    guard(OUT/'plan.json',plan);ctx=Experiment();frame=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl').loc[ctx.index];assert digest(BASE/'outputs/v174_cross_fuel/features.pkl')==plan['feature_sha256']
    confidence=support(frame,s178['recipe']);data={}
    for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
        _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];original=ctx.blend(base,tag);new=pd.Series(ctx.prediction(p178['model'],tag)).rank(pct=True).to_numpy();baseline=original+s178['weight']*confidence[b]*(new-original)
        auc=float(roc_auc_score(ctx.y.iloc[b],baseline));assert abs(auc-next(r for r in s178['results'] if r['tag']==tag)['auc'])<1e-12
        pred=pd.Series(ctx.prediction(dart,tag)).rank(pct=True).to_numpy();data[tag]=dict(b=b,y=ctx.y.iloc[b].to_numpy(),baseline=baseline,difference=pred-baseline,auc=auc)
    rows=[]
    for candidate in candidates:
        reliability=gate(frame,candidate['recipe']);results=[]
        for tag,d in data.items():
            p=d['baseline']+candidate['weight']*reliability[d['b']]*d['difference'];auc=float(roc_auc_score(d['y'],p));results.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc']))
        rows.append(dict(**candidate,results=results,mean_gain=float(np.mean([r['gain'] for r in results[:5]])),alternate_gain=results[-1]['gain']))
    eligible=[r for r in rows if r['mean_gain']>0 and r['alternate_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None
    save_json(OUT/'search.json',rows);guard(OUT/'selection.json',dict(selected=selected,post_confirmation_tuning=True))
    report=dict(selected=selected,positive=bool(selected),recipes_tested=len(rows),eligible_count=len(eligible),elapsed_seconds=round(time.monotonic()-start,2),no_training=True,no_submission_generated=True,post_confirmation_tuning=True,independent_new_test=False)
    save_json(OUT/'report.json',report);print(json.dumps(report),flush=True)
if __name__=='__main__':main()
