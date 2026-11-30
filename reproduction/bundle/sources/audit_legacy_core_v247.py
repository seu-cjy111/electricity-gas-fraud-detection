"""Counterfactual replay of known bad test aliases on saved outer-fold legacy models; no fitting."""
from pathlib import Path
from fractions import Fraction
from datetime import datetime,timezone,timedelta
import sys,time,gc
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb
from refine_v22_weights import Experiment
from conditional_baseline_v196 import Baseline196
from readout_baseline_v226 import ReadoutBaseline226
from cached_dynamic_pruning_v194 import row_weights,score_standard,forward
from cached_robust_retune_v196 import robust
from cached_interval_support_v200 import quality
from exact_auc_comparison import auc_fraction
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids
import embedding_tree_runtime_v159 as neural
OUT=BASE/'outputs/v247_legacy_corruption_probe'
TAGS=[f'fold_{i}' for i in range(1,6)]+['seed2027']
CANDIDATES=['v161_representation_leaves127','v88_lgb_persistent_usage','v102_lgb_customer_windows',
            'v148_monthly_lgb','v159_neural_representation_lgb','v142_balanced_leaves63']

def pack(v):return dict(numerator=v.numerator,denominator=v.denominator,value=float(v))
def unpack(v):return Fraction(v['numerator'],v['denominator'])

def status(phase,**kw):
    now=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec='seconds')
    value=dict(current_round=247,phase=phase,updated_at=now,**kw)
    save_json('outputs/continuous_search/legacy247_state.json',value);print(value,flush=True)
    text='# 实时进度\n\n'+now+'（北京时间）\n\n第247轮：旧核心模型的输入故障模拟对照，不训练新模型。\n\n阶段：'+phase+'；划分：'+kw.get('tag','准备中')+'。\n\n线上最好246版0.909974379。\n'
    if 'repair_gain' in kw:text+=f"\n该划分正确输入相对故障模拟的AUC变化：{kw['repair_gain']:+.12f}，不等于超越既有本地基线的涨幅。\n"
    (BASE/'训练实时进度.md').write_text(text,encoding='utf-8')

def load_core(ctx):
    from new_rounds_v46_support import load_pool
    from window_client_features_v102 import additions as windows
    from monthly_profile_features_v148 import additions as monthly
    from cross_fuel_monthly_v174 import additions as joint
    load_pool(ctx)
    ctx.X=ctx.X.join(windows(),validate='one_to_one').join(monthly(),validate='one_to_one').join(joint(),validate='one_to_one')
    assert ctx.X.index.equals(ctx.index) and 'target' not in ctx.X
    return ctx.X

def categorical(frame,spec,model):
    cats=[c for c in frame if c in spec['categorical']]
    assert len(cats)==len(model.pandas_categorical)
    for col,levels in zip(cats,model.pandas_categorical):frame[col]=pd.Categorical(frame[col],categories=levels)
    assert frame.columns.tolist()==model.feature_name()

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True)
    ctx=Experiment();base=read_json('v166_candidate_config.json');audit=read_json('outputs/v246_feature_cache_audit/report.json')
    assert audit['training_values_bitwise_unchanged'] and audit['test_overrides_verified_against_raw_invoices']
    inventory=[];chosen=[]
    for key in CANDIDATES:
        spec=base['models'][key];paths=[BASE/spec['fresh_folder' if t=='seed2027' else 'folder']/(t+'.txt') for t in TAGS]
        available=all(p.exists() for p in paths)
        inventory.append(dict(key=key,saved_all_six_fold_models=available,missing=[str(p.relative_to(BASE)) for p in paths if not p.exists()],
                              affected_fields=[c for c in audit['aliases'] if c in spec['columns']]))
        if available:chosen.append(key)
    assert chosen
    plan=dict(baseline=246,baseline_csv_sha256=digest(BASE/'outputs/submission_v246/submission_v246.csv'),
        hypothesis='Bad zeroed test aliases harm frozen core predictions. Simulate them on validation inputs, leaving labels and all models unchanged.',
        candidates=CANDIDATES,selected_only_by_saved_model_availability=chosen,inventory=inventory,
        aliases=audit['aliases'],feature_audit_sha256=digest(BASE/'outputs/v246_feature_cache_audit/report.json'),
        corruption='Set each available finite value in these four aliases to0; preserve missingness. Use temporary frame copies only.',
        selection='Exact-positive mean repair effect on first2 folds then same fixed model set on five folds and2027. Not a new fraud model or gain over previously published local CV.',
        no_training=True,no_old_cache_mutation=True,independent_new_test=False,
        source_full_metadata_sha256=digest(BASE/'outputs/submission_v166/submission_metadata.json'),
        code={p:digest(BASE/p) for p in ['audit_legacy_core_v247.py','conditional_baseline_v196.py','readout_baseline_v226.py','exact_auc_comparison.py']})
    guard(OUT/'plan.json',plan)
    if (OUT/'report.json').exists():print('Reused completed247 diagnostic; no duplicate inference.',flush=True);return
    status('loading_existing_raw_features',models=len(chosen))
    core=load_core(ctx);old=Baseline196(ctx);current=ReadoutBaseline226(ctx)
    cfg200=read_json('outputs/submission_v200/candidate_configuration.json')
    q=quality(pd.read_pickle(BASE/'outputs/v199_interval_features/features.pkl').loc[ctx.index],cfg200['selected']['rule'])
    report244=read_json('outputs/v244_frozen_readout/report.json');selection=report244['selected']
    assert selection['mode']=='replace_global226' and selection['weight']==.25
    results=[]
    def evaluate(tag):
        a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
        folder=OUT/tag;folder.mkdir(exist_ok=True)
        if (folder/'comparison.json').exists():return read_json(folder/'comparison.json')
        d=old.data(tag);assert np.array_equal(d['query'],b)
        ranks=pd.DataFrame({k:ctx.prediction(old.base['models'][k],tag) for k in old.keys}).rank(pct=True).to_numpy()
        altered=ranks.copy();checks=[];latent=None
        for key in chosen:
            spec=base['models'][key];source=BASE/spec['fresh_folder' if tag=='seed2027' else 'folder']
            modelpath=source/(tag+'.txt');metrics=read_json(source/(tag+'_metrics.json'))
            assert digest(modelpath)==metrics['model_sha256']
            model=lgb.Booster(model_file=str(modelpath));columns=spec['columns']
            rawcols=[c for c in columns if not c.startswith('NN159_')]
            frame=core.iloc[b][rawcols].copy()
            if len(rawcols)!=len(columns):
                if latent is None:
                    src=BASE/'outputs/v219_tabm'/tag;manifest=read_json(src/'input_manifest.json');ref=manifest['files']['valid_x']
                    assert manifest['query_ids_sha256']==hash_ids(ctx.index[b]) and digest(ref['path'])==ref['sha256']
                    raw=np.load(ref['path'],mmap_mode='r');ix=[manifest['columns'].index(c) for c in neural.LATENT]
                    z=np.asarray(raw[:,ix],dtype='float32');assert np.array_equal(z.astype('float64'),raw[:,ix])
                    latent=pd.DataFrame(z,index=ctx.index[b],columns=neural.LATENT)
                frame=frame.join(latent,validate='one_to_one')
            frame=frame[columns];categorical(frame,spec,model)
            cached=ctx.prediction(spec,tag);before=model.predict(frame,num_threads=4)
            error=float(np.max(np.abs(before-cached)));assert error<1e-12,(key,tag,error)
            assert np.array_equal(pd.Series(before).rank(pct=True),pd.Series(cached).rank(pct=True)),(key,tag,'rank mismatch')
            corrupted=frame.copy()
            for col in audit['aliases']:
                if col in corrupted:
                    v=corrupted[col].to_numpy(copy=True);v[np.isfinite(v)]=0.;corrupted[col]=v
            bad=model.predict(corrupted,num_threads=4)
            altered[:,old.keys.index(key)]=pd.Series(bad).rank(pct=True).to_numpy()
            pd.DataFrame(dict(client_id=ctx.index[b],target=ctx.y.iloc[b].to_numpy(),correct=cached,corrupted=bad)).to_csv(folder/(key+'.csv'),index=False)
            checks.append(dict(key=key,model_sha256=digest(modelpath),old_prediction_max_error=error,
                correct_auc=float(auc_fraction(ctx.y.iloc[b].to_numpy(),cached)),corrupted_auc=float(auc_fraction(ctx.y.iloc[b].to_numpy(),bad))))
            status('component_replay_complete',tag=tag,key=key)
            del frame,corrupted,model;gc.collect()
        weights=row_weights(old.w,old.keys,old.cfg['conditional_reduction'],old.u[b],old.g[b]);r=old.parent['robust_recipe']
        def consensus(table):
            s=score_standard(table,weights);return s+r['blend']*(robust(table,weights,'trimmed',r['rule']['trim'])-s)
        dart=pd.Series(ctx.prediction(old.p180['dart_model'],tag)).rank(pct=True).to_numpy()
        correct196=forward(consensus(ranks),d['monthly_rank'],dart,old.u[b],old.g[b])
        bad196=forward(consensus(altered),d['monthly_rank'],dart,old.u[b],old.g[b])
        assert np.max(np.abs(correct196-d['score']))<1e-12
        root=BASE/'outputs/v244_frozen_readout/student';forecast=pd.read_csv(root/(tag+'.csv'),float_precision='round_trip').set_index('client_id').loc[ctx.index[b]]
        true=current.mix(tag,forecast.prediction.to_numpy(),selection['mode'],selection['weight'])
        expected=next(x for x in report244['confirmation'] if x['tag']==tag)
        y=ctx.y.iloc[b].to_numpy();true_auc=auc_fraction(y,true);assert abs(float(true_auc)-expected['auc'])<1e-12
        propagation=.95*(1-cfg200['selected']['weight']*q[b])
        bad_score=true+propagation*(bad196-correct196)
        bad_auc=auc_fraction(y,bad_score);gain=true_auc-bad_auc
        pd.DataFrame(dict(client_id=ctx.index[b],target=y,correct_score=true,corrupted_score=bad_score)).to_csv(folder/'ensemble_comparison.csv',index=False)
        value=dict(tag=tag,correct_auc=float(true_auc),simulated_corrupted_auc=float(bad_auc),repair_gain=float(gain),exact_repair_gain=pack(gain),
            published_local_cv_gain_is_zero=True,model_checks=checks,training_ids_sha256=hash_ids(ctx.index[a]),query_ids_sha256=hash_ids(ctx.index[b]))
        save_json(folder/'comparison.json',value);status('split_complete',tag=tag,repair_gain=float(gain));return value
    for tag in TAGS[:2]:results.append(evaluate(tag));save_json(OUT/'comparisons.json',results)
    screen=sum([unpack(r['exact_repair_gain']) for r in results],Fraction(0))/2
    if screen>0:
        for tag in TAGS[2:]:results.append(evaluate(tag));save_json(OUT/'comparisons.json',results)
    passed=bool(len(results)==6 and sum([unpack(r['exact_repair_gain']) for r in results[:5]],Fraction(0))>0 and unpack(results[-1]['exact_repair_gain'])>0)
    assert all(digest(BASE/p)==h for p,h in plan['code'].items())
    save_json(OUT/'report.json',dict(results=results,screen_exact_mean_repair_gain=pack(screen),validated_corruption_harm=passed,
        models_replayed=chosen,no_training=True,old_caches_unchanged=True,published_local_auc_unchanged=True,
        counterfactual_diagnostic_not_new_model_gain=True,elapsed_seconds=round(time.monotonic()-start,1)))
    status('completed',validated_corruption_harm=passed)

if __name__=='__main__':
    try:main()
    except Exception as e:status('failed',error=repr(e));raise
