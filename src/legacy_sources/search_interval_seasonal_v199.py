"""Invoice-coverage harmonic features, selected against frozen196."""
from pathlib import Path
import sys,time,gc,traceback
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
from sklearn.metrics import roc_auc_score
from v18_support import read_json,save_json,digest,clone
from fast_goss_search_v139 import guard,hash_array
from refine_v22_weights import Experiment
from conditional_baseline_v196 import Baseline196
import embedding_tree_runtime_v159 as runtime
OUT=BASE/'outputs/v199_interval_search';STATE=BASE/'outputs/continuous_search/interval199_state.json'

def status(**kw):
    v=read_json(STATE) if STATE.exists() else {};v.update(kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False);save_json(STATE,v)
    c=read_json('outputs/continuous_search/current_run.json');c.update(current_round=199,phase=v['phase'],controller_state=STATE.relative_to(BASE).as_posix(),updated_at=v['updated_at'],online_best_round=196,highest_verified_online_auc=.909694065,scope='New per-meter invoice-coverage harmonic inputs; first two folds, freeze one recipe before cached split confirmation.',latest_completed_round=198);save_json('outputs/continuous_search/current_run.json',c)
    lines=['# 冲榜实时进度','',v['updated_at']+'（北京时间）','',f'第199轮：按账期覆盖拟合季节曲线；阶段：{v["phase"]}；划分：{v.get("tag","—")}。',
        '新增48项无标签特征：每只表计的账期季节拟合、重叠账期标记及近期用量相对历史曲线偏离。复用每折神经表示，树参数沿用174版。',
        '与196版精确重构结果对照；先两折选定一个组合，再完成剩余划分。历史划分多次使用，不能视为独立新测试。',
        '197与198轮未通过复查；线上最好196版0.909694065。不自动上传。']
    if 'best_mean_gain' in v:lines.append(f'两折初筛当前最佳变化：{v["best_mean_gain"]:+.9f}。')
    if 'error' in v:lines.append('错误：'+v['error'])
    (BASE/'训练实时进度.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(v,flush=True)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);status(phase='building_new_features')
    from interval_seasonal_features_v199 import additions,preflight
    preflight();extra=additions();ctx=Experiment();baseline=Baseline196(ctx);original=read_json('outputs/v174_search/predeclared_plan.json')['model'];raw=original['neural_embedding_feature_signature']['raw_columns']+list(extra)
    spec=clone(original);spec.update(folder='outputs/v199_interval_search/v199_interval_tree',fresh_folder='outputs/v199_interval_search/v199_interval_tree',round_runner_sha256=digest(Path(__file__)),columns=raw+runtime.LATENT)
    spec['neural_embedding_feature_signature']=runtime.signature(spec['parameters'],raw,spec['categorical']);spec['interval_feature_signature']=dict(builder_sha256=digest(BASE/'interval_seasonal_features_v199.py'),manifest_sha256=digest(BASE/'outputs/v199_interval_features/manifest.json'),features_sha256=digest(BASE/'outputs/v199_interval_features/features.pkl'))
    plan=dict(baseline='v196_robust_fusion',baseline_csv_sha256=digest(BASE/'outputs/submission_v196/submission_v196.csv'),model=spec,
        weights=dict(add=[.005,.01,.025,.05,.1],replace_monthly=[.25,.5,1.]),selection='Select positive first-two-fold mean, freeze one recipe, then confirm five-fold mean and2027 both positive. All splits historically reused.',
        first_two_only_when_negative=True,no_neural_retraining=True,no_automatic_upload=True,independent_new_test=False,no_arbitrary_gain_threshold=True)
    guard(OUT/'plan.json',plan);status(phase='loading_cached_features')
    from new_rounds_v46_support import load_pool
    from window_client_features_v102 import additions as windows
    from monthly_profile_features_v148 import additions as monthly
    from cross_fuel_monthly_v174 import additions as joint
    load_pool(ctx);ctx.X=ctx.X.join(windows(),validate='one_to_one').join(monthly(),validate='one_to_one').join(joint(),validate='one_to_one').join(extra,validate='one_to_one');X=ctx.X[raw].copy();ctx.X=None;del extra;gc.collect()
    code=['search_interval_seasonal_v199.py','interval_seasonal_features_v199.py','conditional_baseline_v196.py','embedding_tree_runtime_v159.py']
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
