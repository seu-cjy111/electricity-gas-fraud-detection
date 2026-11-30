"""Frozen199 expert gated by its label-free per-meter support; cached CV only."""
from pathlib import Path
import sys,time
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from conditional_baseline_v196 import Baseline196
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard
OUT=BASE/'outputs/v200_interval_support'
RULES=[dict(name=f'forecast_any_{n}',kind='forecast',minimum=n,both=False) for n in [2,4,6]]+[
    dict(name='forecast_both_2',kind='forecast',minimum=2,both=True),dict(name='forecast_soft',kind='soft'),
    dict(name='season_12',kind='season',minimum=12,rank=3.,overlap=.2),dict(name='season_24',kind='season',minimum=24,rank=4.,overlap=.1),dict(name='season_full_rank',kind='season',minimum=12,rank=4.9,overlap=.2)]

def quality(frame,rule):
    assert 'target' not in frame;parts=[]
    for label in ['ELEC','GAZ']:
        p='INTERVAL199_'+label+'_';count=frame[p+'forecast_bills'].fillna(0).to_numpy();history=frame[p+'history_bills'].fillna(0).to_numpy();overlap=frame[p+'overlap_share'].fillna(1).to_numpy();rank=frame[p+'season_rank'].fillna(0).to_numpy();usable=frame[p+'usable_meter_share'].fillna(0).to_numpy()
        if rule['kind']=='forecast':s=(count>=rule['minimum'])&(history>=8)&(overlap<=.2)&(usable>=.5)&frame[p+'forecast_mean'].notna().to_numpy()
        elif rule['kind']=='soft':s=np.minimum(count/6,1)*np.minimum(history/24,1)*(1-overlap)*frame[p+'forecast_mean'].notna().to_numpy()
        else:s=(frame[p+'nonoverlap_bills'].fillna(0).to_numpy()>=rule['minimum'])&(rank>=rule['rank'])&(overlap<=rule['overlap'])&(usable>=.8)
        parts.append(np.asarray(s,dtype='float64'))
    q=np.minimum(*parts) if rule.get('both',False) else np.maximum(*parts);assert np.isfinite(q).all() and q.min()>=0 and q.max()<=1;return q

def preflight():
    from interval_seasonal_features_v199 import FIELDS
    x=pd.DataFrame(0.,index=['none','electricity','both'],columns=FIELDS)
    for label in ['ELEC','GAZ']:
        for key,value in dict(forecast_bills=6,history_bills=24,overlap_share=.05,season_rank=5,nonoverlap_bills=24,usable_meter_share=1,forecast_mean=0).items():x.loc[['both']+(['electricity'] if label=='ELEC' else []),'INTERVAL199_'+label+'_'+key]=value
    x.loc['none']=np.nan
    for r in RULES:
        v=quality(x,r);assert v[0]==0 and v[2]>0
        if r.get('both'):assert v[1]==0
        else:assert v[1]>0
    print('200 support gates passed missing/one-fuel/both-fuel checks.',flush=True)

def main():
    start=time.monotonic();preflight();OUT.mkdir(exist_ok=True);ctx=Experiment();baseline=Baseline196(ctx);source=read_json('outputs/v199_interval_search/plan.json');fmeta=read_json('outputs/v199_interval_features/manifest.json');frame=pd.read_pickle(BASE/'outputs/v199_interval_features/features.pkl').loc[ctx.index];assert digest(BASE/'outputs/v199_interval_features/features.pkl')==fmeta['features_sha256']
    recipes=[dict(rule=r,mode=mode,weight=w) for r in RULES for mode,weights in [('add',[.01,.025,.05,.1]),('replace_monthly',[.5,1.])] for w in weights]
    plan=dict(baseline=196,source_model=source['model'],source199_plan_sha256=digest(BASE/'outputs/v199_interval_search/plan.json'),features_sha256=fmeta['features_sha256'],recipes=recipes,code_sha256=digest(Path(__file__)),quality_inputs_label_free=True,no_training=True,no_arbitrary_gain_threshold=True,independent_new_test=False,selection='Freeze one positive mean winner on folds1/2, then confirm five-fold mean and2027 both positive vs196. All splits historically reused.');guard(OUT/'plan.json',plan)
    masks={r['name']:quality(frame,r) for r in RULES};cache={};pred_hashes={}
    def data(tag):
        if tag not in cache:
            old=baseline.data(tag);prefix=BASE/source['model']['folder']/tag;metrics=read_json(str(prefix)+'_metrics.json');assert digest(Path(str(prefix)+'.txt'))==metrics['model_sha256'] and digest(Path(str(prefix)+'.csv'))==metrics['prediction_sha256'];p=pd.read_csv(str(prefix)+'.csv').set_index('client_id');ix=ctx.index[old['query']];assert p.index.is_unique and len(p)==len(ix) and np.array_equal(p.loc[ix,'target'],ctx.y.loc[ix]);pred_hashes[tag]=dict(model_sha256=metrics['model_sha256'],prediction_sha256=metrics['prediction_sha256']);cache[tag]=(old,p.loc[ix,'prediction'].rank(pct=True).to_numpy())
        return cache[tag]
    def assess(r,tag):
        old,p=data(tag);q=masks[r['rule']['name']][old['query']];effect=p-old['score'] if r['mode']=='add' else old['monthly_effective_weight']*(p-old['monthly_rank']);s=old['score']+r['weight']*q*effect;auc=float(roc_auc_score(ctx.y.iloc[old['query']],s));return dict(tag=tag,auc=auc,baseline_auc=old['auc'],gain=auc-old['auc'],enabled_clients=int((q>0).sum()))
    if (OUT/'screening.json').exists():rows=read_json(OUT/'screening.json')
    else:
        rows=[]
        for r in recipes:
            results=[assess(r,t) for t in ['fold_1','fold_2']];rows.append(dict(recipe=r,results=results,mean_gain=float(np.mean([v['gain'] for v in results]))))
        save_json(OUT/'screening.json',rows)
    eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));print('200 frozen two-fold selection: '+str(selected),flush=True)
    if '--screen-only' in sys.argv:return
    results=[assess(selected['recipe'],tag) for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']] if selected else [];passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0)
    report=dict(selected=selected,confirmation=results,validated_positive=passed,mean_gain=float(np.mean([r['gain'] for r in results[:5]])) if results else None,alternative_gain=results[-1]['gain'] if results else None,prediction_hashes=pred_hashes,no_training=True,independent_new_test=False,elapsed_seconds=round(time.monotonic()-start,2));save_json(OUT/'report.json',report);assert digest(Path(__file__))==plan['code_sha256'];print(report,flush=True)

if __name__=='__main__':main()
