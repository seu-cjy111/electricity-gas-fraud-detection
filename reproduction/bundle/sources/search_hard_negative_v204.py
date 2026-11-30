"""Invoice-coverage harmonic features, selected against frozen196."""
from pathlib import Path
import sys,time,gc,traceback
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
from sklearn.metrics import roc_auc_score
from v18_support import read_json,save_json,digest,clone
from fast_goss_search_v139 import guard,hash_array
from refine_v22_weights import Experiment
from conditional_baseline_v200 import Baseline200
import embedding_tree_runtime_v159 as original_runtime
import hard_negative_runtime_v204 as runtime
OUT=BASE/'outputs/v204_hard_search';STATE=BASE/'outputs/continuous_search/hard204_state.json'

def status(**kw):
    v=read_json(STATE) if STATE.exists() else {};v.update(kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False);save_json(STATE,v)
    c=read_json('outputs/continuous_search/current_run.json');c.update(current_round=204,phase=v['phase'],controller_state=STATE.relative_to(BASE).as_posix(),updated_at=v['updated_at'],online_best_round=200,highest_verified_online_auc=.909706246,scope='Inner cross-fitted raw teachers for soft hard-negative weights; first two folds, freeze one recipe before cached split confirmation.',latest_completed_round=203);save_json('outputs/continuous_search/current_run.json',c)
    lines=['# 冲榜实时进度','',v['updated_at']+'（北京时间）','',f'第204轮：内部交叉预测挖掘难负样本；阶段：{v["phase"]}；划分：{v.get("tag","—")}。',
        '训练折内部两个固定200轮教师生成正常客户难度；保持两类总权重不变，只改变正常客户之间的权重。教师不使用神经表示，外层验证不参与难度挖掘。',
        '与196版精确重构结果对照；先两折选定一个组合，再完成剩余划分。历史划分多次使用，不能视为独立新测试。',
        '复用已有每折神经表示，不重训编码器。线上最好200版0.909706246。不自动上传。']
    if 'best_mean_gain' in v:lines.append(f'两折初筛当前最佳变化：{v["best_mean_gain"]:+.9f}。')
    if 'error' in v:lines.append('错误：'+v['error'])
    (BASE/'训练实时进度.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(v,flush=True)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);status(phase='preparing_inner_cross_fitted_training')
    runtime.preflight();ctx=Experiment();baseline=Baseline200(ctx);original=read_json('outputs/v174_search/predeclared_plan.json')['model'];raw=original['neural_embedding_feature_signature']['raw_columns']
    spec=clone(original);spec.update(folder='outputs/v204_hard_search/v204_hard_negative_tree',fresh_folder='outputs/v204_hard_search/v204_hard_negative_tree',round_runner_sha256=digest(Path(__file__)),columns=raw+original_runtime.LATENT)
    spec['neural_embedding_feature_signature']=original_runtime.signature(spec['parameters'],raw,spec['categorical']);spec['hard_negative_signature']=dict(runtime_sha256=digest(BASE/'hard_negative_runtime_v204.py'),teacher=runtime.TEACHER,inner_folds=2,negative_weights='.5+1.5*inner_negative_percentile^2, negative mean1; positive1',teachers_raw_only=True)
    plan=dict(baseline='v200_interval_support',baseline_csv_sha256=digest(BASE/'outputs/submission_v200/submission_v200.csv'),model=spec,
        weights=dict(add=[.005,.01,.025,.05,.1],replace_monthly=[.25,.5,1.]),selection='Select positive first-two-fold mean, freeze one recipe, then confirm five-fold mean and2027 both positive. All splits historically reused.',
        first_two_only_when_negative=True,no_neural_retraining=True,no_automatic_upload=True,independent_new_test=False,no_arbitrary_gain_threshold=True)
    guard(OUT/'plan.json',plan);status(phase='loading_cached_features')
    from new_rounds_v46_support import load_pool
    from window_client_features_v102 import additions as windows
    from monthly_profile_features_v148 import additions as monthly
    from cross_fuel_monthly_v174 import additions as joint
    load_pool(ctx);ctx.X=ctx.X.join(windows(),validate='one_to_one').join(monthly(),validate='one_to_one').join(joint(),validate='one_to_one');X=ctx.X[raw].copy();ctx.X=None;gc.collect()
    code=['search_hard_negative_v204.py','hard_negative_runtime_v204.py','conditional_baseline_v200.py','embedding_tree_runtime_v159.py']
    manifest=dict(plan=plan,matrix_sha256=hash_array(X.to_numpy()),code={p:digest(BASE/p) for p in code},preserved_files={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))})
    if (OUT/'manifest.json').exists():manifest['preserved_files']=read_json(OUT/'manifest.json')['preserved_files']
    guard(OUT/'manifest.json',manifest);rows=[dict(mode=m,weight=w,scores=[],gains=[]) for m,ws in plan['weights'].items() for w in ws]
    for f in [1,2]:
        tag=f'fold_{f}';_,b=ctx.folds[f-1];p=runtime.fit_cv(ctx,X,spec,tag,manifest,status);old=baseline.data(tag)['auc']
        for r in rows:
            auc=float(roc_auc_score(ctx.y.iloc[b],baseline.mix(tag,p,r['mode'],r['weight'])));r['scores'].append(auc);r['gains'].append(auc-old);r['mean_gain']=float(np.mean(r['gains']))
        save_json(OUT/'screening.json',rows);status(phase='screen_fold_complete',tag=tag,best_mean_gain=max(r['mean_gain'] for r in rows))
    eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{f}' for f in range(1,6)]+['seed2027']:
            _,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];p=runtime.fit_cv(ctx,X,spec,tag,manifest,status);old=baseline.data(tag)['auc'];auc=float(roc_auc_score(ctx.y.iloc[b],baseline.mix(tag,p,selected['mode'],selected['weight'])));results.append(dict(tag=tag,auc=auc,baseline_auc=old,gain=auc-old));save_json(OUT/'confirmation.json',results);status(phase='confirmation_fold_complete',tag=tag)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0)
    assert all(digest(BASE/p)==h for p,h in manifest['preserved_files'].items()) and all(digest(BASE/p)==h for p,h in manifest['code'].items())
    report=dict(selected=selected,screening=rows,confirmation=results,validated_positive=passed,elapsed_seconds=round(time.monotonic()-start,1),old_artifacts_unchanged=True,no_submission_generated=True,independent_new_test=False);save_json(OUT/'report.json',report);status(phase='completed',validated_positive=passed)

if __name__=='__main__':
    try:main()
    except Exception as e:status(phase='failed',error=repr(e));traceback.print_exc();raise
