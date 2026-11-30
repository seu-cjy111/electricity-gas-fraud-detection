"""Reuse v174 fits; predeclare label-free support gates before scoring."""
from pathlib import Path
import sys,time,json
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from fast_goss_search_v139 import guard
from v18_support import read_json,save_json,digest
OUT=BASE/'outputs/v175_conditional_cross'
def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);base=read_json('v166_candidate_config.json');parent='v159_neural_representation_lgb'
    model=read_json('outputs/v174_search/predeclared_plan.json')['model'];features=pd.read_pickle(BASE/'outputs/v174_cross_fuel/features.pkl')
    gates=[dict(months=12,coverage=.5,residual=0.),dict(months=24,coverage=.5,residual=0.),dict(months=36,coverage=.5,residual=.5),dict(months=60,coverage=.5,residual=.75)]
    plan=dict(source='v166_candidate_config.json',source_sha256=digest(BASE/'v166_candidate_config.json'),model=model,gates=gates,add_weights=[.025,.05,.1],replace_weights=[.5,1.],
        feature_sha256=digest(BASE/'outputs/v174_cross_fuel/features.pkl'),screen_folds=[1,2],freeze_before_remaining_confirmation=True,
        no_training=True,previous_174_confirmation_seen=True,independent_new_test=False,
        hypothesis='Only enable joint-fuel predictions with enough genuinely shared months; this is a new conditional rule, not a repeated model fit.')
    guard(OUT/'plan.json',plan);ctx=Experiment();features=features.loc[ctx.index]
    masks=[(features.JOINT174_shared_months.ge(g['months'])&features.JOINT174_shared_span_coverage.ge(g['coverage'])&features.JOINT174_residual_pair_share.ge(g['residual'])).to_numpy() for g in gates]
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))}
    def scores(tag,gate,strategy,weight):
        _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];baseline=ctx.blend(base,tag)
        new=pd.Series(ctx.prediction(model,tag)).rank(pct=True).to_numpy();mask=masks[gate][b]
        if strategy=='add':candidate=baseline+mask*weight*(new-baseline)
        else:
            old=pd.Series(ctx.prediction(base['models'][parent],tag)).rank(pct=True).to_numpy()
            candidate=baseline+mask*weight*base['weights'][parent]*(new-old)
        assert np.array_equal(candidate[~mask],baseline[~mask]) and np.isfinite(candidate).all() and candidate.min()>=0 and candidate.max()<=1
        before=float(roc_auc_score(ctx.y.iloc[b],baseline));auc=float(roc_auc_score(ctx.y.iloc[b],candidate))
        return dict(tag=tag,auc=auc,baseline_auc=before,gain=auc-before,enabled_clients=int(mask.sum()),customers=len(b))
    rows=[]
    for i in range(len(gates)):
        for strategy,weights in [('add',plan['add_weights']),('replace',plan['replace_weights'])]:
            for weight in weights:
                result=[scores(f'fold_{f}',i,strategy,weight) for f in [1,2]]
                rows.append(dict(gate=i,strategy=strategy,weight=weight,screen=result,mean_gain=float(np.mean([r['gain'] for r in result]))))
    save_json(OUT/'screening.json',rows);eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None
    guard(OUT/'fixed_selection.json',dict(selected=selected));confirmation=[]
    if selected:
        confirmation=[scores(tag,selected['gate'],selected['strategy'],selected['weight']) for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']]
    passed=bool(confirmation and np.mean([r['gain'] for r in confirmation[:5]])>0 and confirmation[-1]['gain']>0)
    report=dict(selected=selected,best_screen=max(rows,key=lambda r:r['mean_gain']),confirmation=confirmation,validated_positive=passed,
        elapsed_seconds=round(time.monotonic()-start,2),no_training=True,no_submission_generated=True,independent_new_test=False)
    assert all(digest(BASE/p)==h for p,h in preserved.items());save_json(OUT/'report.json',report)
    status=dict(current_round=175,phase='completed',updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),validated_positive=passed,retained_online_best_round=166)
    save_json('outputs/continuous_search/conditional175_state.json',status)
    print(json.dumps(report,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
