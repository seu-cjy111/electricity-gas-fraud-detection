"""Screen invoice seasonal context without repeating historical122 fits."""
from pathlib import Path
import sys,json,time,subprocess,io
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
import probe_advanced_native107 as native
import seasonal_bill_inputs_v152 as inputs_module
from v18_support import clone,digest,read_json,save_json
from refine_v22_weights import Experiment
from bill_variant_search import mixture
from fast_goss_search_v139 import guard
OUT=BASE/'outputs/v152_seasonal_probe';FORMAL=BASE/'outputs/v152_search';STATE=BASE/'outputs/continuous_search/seasonal152_state.json'

def status(**kw):
    v=read_json(STATE) if STATE.exists() else {};v.update(kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False);save_json(STATE,v)
def call(script,*args):
    subprocess.run([sys.executable,'-u','-X','utf8',script,*args],cwd=BASE,check=True,stdout=sys.stdout,stderr=sys.stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))

def main():
    assert read_json('outputs/continuous_search/focal151_state.json')['phase']=='completed'
    qa=read_json('outputs/continuous_search/seasonal152_preflight.json')
    assert qa['passed'] and qa['feature_code_sha256']==digest(BASE/'seasonal_bill_inputs_v152.py')
    source=read_json('best_cv_config.json')['source_candidate'];assert source=='v148_candidate_config.json'
    base=read_json(source);parent='v122_extension_bag';ctx=Experiment();status(phase='loading_new_bill_features',source=source)
    inputs=inputs_module.load('train');assert inputs['client_index'].equals(ctx.index)
    parameters=clone(base['models'][parent]['parameters']);assert parameters['objective']=='customer_logmeanexp_logistic_v90'
    OUT.mkdir(exist_ok=True);FORMAL.mkdir(exist_ok=True)
    plan=dict(source=source,source_sha256=digest(BASE/source),input_module=inputs_module.__name__,input_manifest=read_json(inputs_module.OUT/'train_manifest.json'),
        parameters=parameters,temperature=.5,mode='coverage',maximum_iterations=900,early_stopping_rounds=90,
        weights=[.025,.05,.1,.2],minimum_screen_gain=.00005,minimum_full_gain=.00002,minimum_alternative_gain=.00002,minimum_fold_wins=3,
        clear_first_fold_loss=-.0002,selection='One addition fraction chosen using folds1/2, fixed before all confirmation folds.',
        novelty='New invoice-specific own seasonal comparisons; original122 rows/sampling/loss/parameters unchanged.',
        no_unchanged_old_models_retrained=True,uploaded_by_agent=False)
    guard(OUT/'predeclared_plan.json',plan)
    files=['search_seasonal_bag_v152.py','seasonal_bill_inputs_v152.py','seasonal_bag_runtime_v152.py','probe_advanced_native107.py',
        'structural_bag_objectives_v103.py','multiple_instance_objective_v90.py','tempered_bag_objective_v95.py','bill_variant_search.py','refine_v22_weights.py','blend_methods_v12.py']
    files+=list(base['models'][parent]['extension_bag_signature']['dependency_code'])+['bill_window_inputs_v122.py','monthly_profile_features_v148.py']
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))}
    manifest=dict(baseline_source=source,code={p:digest(BASE/p) for p in dict.fromkeys(files)},preserved_files=preserved,plan=plan)
    if (FORMAL/'runner_manifest.json').exists():manifest['preserved_files']=read_json(FORMAL/'runner_manifest.json')['preserved_files']
    guard(FORMAL/'runner_manifest.json',manifest)
    frozen={**plan,'code':manifest['code']};guard(OUT/'runner_manifest.json',frozen);native.OUT=OUT;native.PARAMS=parameters
    old=ctx.scores(base,folds=(1,2,3,4,5));rows=[dict(weight=w,scores=[],gains=[]) for w in plan['weights']]
    for f in [1,2]:
        status(phase='screening',fold=f);tag=f'fold_{f}';_,b=ctx.folds[f-1];p=native.fit(ctx,inputs,tag,frozen)['bag']
        for r in rows:
            auc=float(roc_auc_score(ctx.y.iloc[b],mixture(ctx,base,tag,p,r['weight'],'add',parent)))
            r['scores'].append(auc);r['gains'].append(auc-old[f-1]);r['mean_gain']=float(np.mean(r['gains']))
        save_json(OUT/'screening.json',rows);print('Seasonal invoice screen:',json.dumps(rows),flush=True)
        if f==1 and max(r['mean_gain'] for r in rows)<plan['clear_first_fold_loss']:break
    eligible=[r for r in rows if len(r['scores'])==2 and r['mean_gain']>plan['minimum_screen_gain']]
    selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None
    guard(OUT/'fixed_selection.json',dict(selected=selected,selected_before_confirmation=True));results=[]
    tags=[f'fold_{f}' for f in range(1,6)]+['seed2027']
    if selected:
        for tag in tags:
            status(phase='confirming',tag=tag);_,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
            p=native.fit(ctx,inputs,tag,frozen)['bag']
            auc=float(roc_auc_score(ctx.y.iloc[b],mixture(ctx,base,tag,p,selected['weight'],'add',parent)))
            original=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(base,tag)))
            results.append(dict(tag=tag,auc=auc,baseline_auc=original,gain=auc-original));save_json(OUT/'confirmation_progress.json',results)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>plan['minimum_full_gain'] and results[-1]['gain']>plan['minimum_alternative_gain'] and sum(r['gain']>0 for r in results[:5])>=3)
    retained=clone(base)
    if passed:
        status(phase='exporting_validated_branch');inputs_module.load('test')
        from seasonal_bag_runtime_v152 import signature
        folder=BASE/'outputs/v152_seasonal_exports/bag';folder.mkdir(parents=True,exist_ok=True)
        spec=dict(kind='lightgbm',parameters=parameters,columns=list(inputs['features']),categorical=inputs_module.CATEGORICAL,
            folder=folder.relative_to(BASE).as_posix(),fresh_folder=folder.relative_to(BASE).as_posix(),existing_only=False,
            seasonal_bag_signature=signature(parameters,inputs_module.__name__,.5,'coverage'),native_maximum_iterations=900,
            native_probe_manifest_sha256=digest(OUT/'runner_manifest.json'),native_probe_implementation_sha256=digest(BASE/'probe_advanced_native107.py'))
        for tag in tags:
            tokens=pd.read_csv(OUT/f'{tag}.csv',dtype='string')[['client_id','target','bag']].rename(columns={'bag':'prediction'})
            buf=io.StringIO(newline='');tokens.to_csv(buf,index=False);dest=folder/f'{tag}.csv';payload=buf.getvalue().encode('utf-8')
            if dest.exists():assert dest.read_bytes()==payload
            else:dest.write_bytes(payload)
            met=read_json(OUT/f'{tag}_metrics.json');actual=pd.read_csv(dest)
            guard(folder/f'{tag}_configuration.json',dict(model=spec,native_source_prediction_sha256=digest(OUT/f'{tag}.csv')))
            guard(folder/f'{tag}_metrics.json',dict(auc=float(roc_auc_score(actual.target,actual.prediction)),best_iteration=met['best_iteration'],
                elapsed_seconds=met['elapsed_seconds'],classifier_retrained=False,native_source_metrics_sha256=digest(OUT/f'{tag}_metrics.json')))
        name='v152_seasonal_bag';retained['models'][name]=spec;retained['weights']={k:w*(1-selected['weight']) for k,w in base['weights'].items()}
        retained['weights'][name]=selected['weight'];retained['version']=name+f'_add{selected["weight"]}'
    stage=dict(screening_improvement=max(r['mean_gain'] for r in rows),stage_promoted=passed)
    if results:stage.update(cv=dict(mean_auc=float(np.mean([r['auc'] for r in results[:5]]))),fresh_split=dict(selected_auc=results[-1]['auc']))
    save_json(FORMAL/'seasonal_stage_report.json',stage)
    from finish_feature_round import finish
    finish(ctx,retained,base,152,FORMAL,['seasonal'],source,'第152轮：逐张账单季节对照',[
        '保持第122轮账单抽样、76个原字段及客户级损失；增加12个新字段，包括账单周期覆盖季节的常态及用量偏离。',
        '常态来自第148轮不读取标签的近似月度轮廓；至少36个观察月、完整12季节且残差支持率>=0.75才计算季节差。',
        '先两折筛选固定融合比例；完整五折及另一划分均提高才保留。客户划分不交叉，旧模型不重训，未上传。'])
    assert all(digest(BASE/p)==h for p,h in manifest['code'].items())
    if passed:
        status(phase='activating_seasonal_inference');call('integrate_seasonal_v152.py','--apply');call('summarize_local_search.py')
        status(phase='generating_submission');call('make_submission_best.py','--source','v152_candidate_config.json');call('verify_latest_submission.py');call('verify_submission_history.py','--round','152')
        import continue_advanced107_117 as history
        assert history.verified('v152_candidate_config.json');status(submission=read_json('latest_submission.json'))
    status(phase='completed',promoted=passed,retained_candidate='v152_candidate_config.json' if passed else source)

if __name__=='__main__':
    try:main()
    except Exception as error:status(phase='failed',error=repr(error));raise
