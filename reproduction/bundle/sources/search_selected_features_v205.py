"""Outer-training-only stable gain selection, uniform student weights, frozen204 baseline."""
from pathlib import Path
import sys,time,gc,traceback
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from conditional_baseline_v204 import Baseline204
from v18_support import read_json,save_json,digest,clone
from fast_goss_search_v139 import guard,hash_array,hash_ids
import embedding_tree_runtime_v159 as runtime
OUT=BASE/'outputs/v205_selected_search';STATE=BASE/'outputs/continuous_search/selected205_state.json'

def choose(raw,gains,cats,k=256):
    g=[v/max(float(v.sum()),1e-30) for v in gains];stable=np.sqrt(g[0]*g[1]);order=sorted(range(len(raw)),key=lambda i:(-stable[i],raw[i]));keep={raw[i] for i in order[:k]}|set(cats);return [c for c in raw if c in keep]

def select(ctx,tag,original):
    a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];raw=original['neural_embedding_feature_signature']['raw_columns'];gains=[];teachers=[];root=BASE/'outputs/v204_hard_weights'/tag
    for j in [1,2]:
        c=read_json(root/f'teacher_{j}_configuration.json');assert c['outer_contract']['outer_train_ids_sha256']==hash_ids(ctx.index[a]) and c['outer_contract']['outer_query_ids_sha256']==hash_ids(ctx.index[b]) and c['outer_contract']['outer_train_labels_sha256']==hash_array(ctx.y.iloc[a].to_numpy());p=root/f'teacher_{j}.txt';m=read_json(root/f'teacher_{j}_metrics.json');assert digest(p)==m['model_sha256'];model=runtime.lgb.Booster(model_file=str(p));assert model.feature_name()==raw;gains.append(model.feature_importance(importance_type='gain'));teachers.append(dict(path=str(p.resolve()),sha256=m['model_sha256']))
    columns=choose(raw,gains,original['categorical']);contract=dict(rule='Top256 geometric mean of normalized gains from two honest inner raw teachers, plus all categories; preserve original field order.',retained=columns,source_raw_count=len(raw),teachers=teachers,outer_train_ids_sha256=hash_ids(ctx.index[a]),outer_query_ids_sha256=hash_ids(ctx.index[b]),no_outer_query_labels_used=True,code_sha256=digest(Path(__file__)))
    guard(OUT/f'{tag}_selection.json',contract);return columns,contract

def status(**kw):
    v=read_json(STATE) if STATE.exists() else {};v.update(kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False);save_json(STATE,v);c=read_json('outputs/continuous_search/current_run.json');c.update(current_round=205,phase=v['phase'],controller_state=STATE.relative_to(BASE).as_posix(),updated_at=v['updated_at'],online_best_round=204,highest_verified_online_auc=.909706823,target_public_auc=.91,scope='Train-only supervised feature selection; raw260+96 neural, uniform sample weights. First2 then frozen recipe confirmation.',latest_completed_round=204);save_json('outputs/continuous_search/current_run.json',c)
    lines=['# 冲榜实时进度','',v['updated_at']+'（北京时间）','',f'第205轮：训练折内部监督特征筛选；阶段：{v["phase"]}；划分：{v.get("tag","—")}。','仅用对应外层训练集内部教师选约260项稳定原始字段，保留全部96神经坐标；恢复统一样本权重、树参数不变，不重训教师或神经编码器。','先两折固定一个正向组合，再完成其余历史划分。不自动上传。线上最好204版0.909706823，目标线上0.91。历史划分已反复使用。']
    if 'best_mean_gain' in v:lines.append(f'两折初筛当前最佳变化：{v["best_mean_gain"]:+.9f}。')
    if 'error' in v:lines.append('错误：'+v['error'])
    (BASE/'训练实时进度.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(v,flush=True)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);assert choose(['a','b','c'],[np.array([1.,4.,0]),np.array([1.,1.,0])],['c'],1)==['b','c'];status(phase='loading_cached_features');ctx=Experiment();base=Baseline204(ctx);original=read_json('outputs/v174_search/predeclared_plan.json')['model'];raw=original['neural_embedding_feature_signature']['raw_columns']
    plan=dict(baseline=204,baseline_csv_sha256=digest(BASE/'outputs/submission_v204/submission_v204.csv'),baseline_config_sha256=digest(BASE/'outputs/submission_v204/candidate_configuration.json'),parameters=original['parameters'],raw_columns=raw,categorical=original['categorical'],selection_rule='Top256 stable geometric normalized gain, plus categories, all96 neural retained. Separate selection per outer fold. Uniform sample weights.',weights=dict(add=[.005,.01,.025,.05,.1],replace_monthly=[.25,.5,1.]),recipe_selection='Freeze positive first2 mean winner, then require positive five-fold mean and2027 vs204. Reused splits are not independent.',no_neural_retraining=True,no_teacher_retraining=True,no_arbitrary_gain_threshold=True,no_automatic_upload=True,independent_new_test=False);guard(OUT/'plan.json',plan)
    from new_rounds_v46_support import load_pool
    from window_client_features_v102 import additions as windows
    from monthly_profile_features_v148 import additions as monthly
    from cross_fuel_monthly_v174 import additions as joint
    load_pool(ctx);ctx.X=ctx.X.join(windows(),validate='one_to_one').join(monthly(),validate='one_to_one').join(joint(),validate='one_to_one');core=ctx.X[raw].copy();ctx.X=None;gc.collect();code=['search_selected_features_v205.py','conditional_baseline_v204.py','embedding_tree_runtime_v159.py'];preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))};guard(OUT/'manifest.json',dict(plan=plan,core_matrix_sha256=hash_array(core.to_numpy()),code={p:digest(BASE/p) for p in code},preserved_files=preserved));cache={};models={}
    def prediction(tag):
        if tag not in cache:
            columns,selection=select(ctx,tag,original);spec=clone(original);spec.update(folder='outputs/v205_selected_search/v205_selected_tree',fresh_folder='outputs/v205_selected_search/v205_selected_tree',columns=columns+runtime.LATENT,round_runner_sha256=digest(Path(__file__)));spec['neural_embedding_feature_signature']=runtime.signature(spec['parameters'],columns,spec['categorical']);spec['supervised_selection_signature']=dict(selection_sha256=digest(OUT/f'{tag}_selection.json'),teachers=selection['teachers'],selector_code_sha256=digest(Path(__file__)));guard(OUT/f'{tag}_model.json',spec);models[tag]=spec;X=core[columns].copy();manifest=dict(matrix_sha256=hash_array(X.to_numpy()));cache[tag]=runtime.fit_cv(ctx,X,spec,tag,manifest,status);del X;gc.collect()
        return cache[tag]
    rows=[dict(mode=m,weight=w,scores=[],gains=[]) for m,ws in plan['weights'].items() for w in ws]
    for f in [1,2]:
        tag=f'fold_{f}';p=prediction(tag);d=base.data(tag)
        for r in rows:
            auc=float(roc_auc_score(ctx.y.iloc[d['query']],base.mix(tag,p,r['mode'],r['weight'])));r['scores'].append(auc);r['gains'].append(auc-d['auc']);r['mean_gain']=float(np.mean(r['gains']))
        save_json(OUT/'screening.json',rows);status(phase='screen_fold_complete',tag=tag,best_mean_gain=max(r['mean_gain'] for r in rows))
    eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']:
            p=prediction(tag);d=base.data(tag);auc=float(roc_auc_score(ctx.y.iloc[d['query']],base.mix(tag,p,selected['mode'],selected['weight'])));results.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc']));save_json(OUT/'confirmation.json',results);status(phase='confirmation_fold_complete',tag=tag)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0);manifest=read_json(OUT/'manifest.json');assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in manifest['code'].items());save_json(OUT/'report.json',dict(selected=selected,best_attempt=max(rows,key=lambda r:r['mean_gain']),screening=rows,confirmation=results,models=models,validated_positive=passed,elapsed_seconds=round(time.monotonic()-start,1),old_artifacts_unchanged=True,no_submission_generated=True,independent_new_test=False));status(phase='completed',validated_positive=passed)

if __name__=='__main__':
    try:main()
    except Exception as e:status(phase='failed',error=repr(e));traceback.print_exc();raise
