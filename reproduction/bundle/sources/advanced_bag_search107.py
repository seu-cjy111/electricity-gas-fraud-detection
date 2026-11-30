"""Sequential structural invoice experiments; client-disjoint splits and strict gates."""
import sys,argparse,importlib,time,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'.packages'))
import numpy as np,pandas as pd,scipy,sklearn
from sklearn.metrics import roc_auc_score
import probe_advanced_native107 as native
from advanced_prefix_reuse107 import reuse,proof
from refine_v22_weights import Experiment
from bill_variant_search import mixture,GRIDS
from v18_support import BASE,clone,digest,read_json,save_json
from finish_feature_round import finish


def guarded(path,value):
    if path.exists():assert read_json(path)==value
    else:save_json(path,value)


def main(number,source,phase="all"):
    assert number in list(range(107,115))+[116,117]
    mode='pairwise' if number==117 else 'coverage'
    out=BASE/f'outputs/v{number}_advanced_probe';out.mkdir(parents=True,exist_ok=True)
    state=read_json(source)
    eligible=[]
    for k,m in state['models'].items():
        sig=m.get('advanced_bag_signature') or m.get('structural_bag_signature') or m.get('bag_future_signature')
        if state['weights'][k]>0 and sig and sig['input_module'] in ['bill_window_inputs_v104','bill_episode_inputs_v116']:
            eligible.append(k)
    assert eligible
    parent=max(eligible,key=lambda k:int(k.split('_')[0][1:]))
    parent_sig=state['models'][parent].get('advanced_bag_signature') or state['models'][parent].get('structural_bag_signature') or state['models'][parent]['bag_future_signature']
    module_name='bill_episode_inputs_v116' if number==116 else parent_sig['input_module']
    module=importlib.import_module(module_name)
    qa=read_json('outputs/continuous_search/structural_objectives103_preflight.json')
    assert qa['passed'] and qa['code_sha256']==digest(BASE/'structural_bag_objectives_v103.py')
    if module.__name__=='bill_window_inputs_v104':
        coverage=read_json('outputs/continuous_search/coverage104_preflight.json')
        assert coverage['passed'] and all(digest(BASE/p)==h for p,h in coverage['code'].items())
    if module.__name__=='bill_episode_inputs_v116':
        episode=read_json('outputs/continuous_search/episode116_preflight.json')
        assert episode['passed'] and all(digest(BASE/p)==h for p,h in episode['code'].items())
    smoke=read_json('outputs/continuous_search/advanced_native107_preflight.json')
    assert smoke['passed'] and smoke['native_code_sha256']==digest(BASE/'probe_advanced_native107.py')
    inputs=module.load('train');ctx=Experiment();state=read_json(source)
    assert inputs['client_index'].equals(ctx.index) and ctx.X is None
    assert state['weights'][parent]>0
    params=clone(state['models'][parent]['parameters'])
    params['objective']='customer_bag_pairwise_logistic_v105' if mode=='pairwise' else 'customer_logmeanexp_logistic_v90'
    changes={109:{'num_leaves':31},110:{'num_leaves':127},111:{'min_data_in_leaf':1000},112:{'min_data_in_leaf':2000},113:{'lambda_l2':20.},114:{'lambda_l2':40.}}
    params.update(changes.get(number,{}))
    cap=1500 if number==107 else 1800 if number==117 else 2200
    if number==117:params['learning_rate']=.08
    preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))}
    code=['advanced_bag_search107.py','advanced_prefix_reuse107.py','probe_advanced_native107.py','structural_bag_objectives_v103.py',
        'advanced_bag_runtime_v107.py','bill_window_inputs_v101.py','bill_window_records_v101.py','bill_window_features_v101.py',
        'bill_neighbor_features_v98.py','bill_variant_search.py','tempered_bag_objective_v95.py','multiple_instance_objective_v90.py']
    if module.__name__=='bill_window_inputs_v104':code+=['bill_window_inputs_v104.py','bill_window_records_v104.py']
    if module.__name__=='bill_episode_inputs_v116':code+=['bill_episode_inputs_v116.py','bill_episode_records_v116.py','bill_episode_selection_v116.py','bill_window_records_v104.py']
    frozen=dict(baseline_source=source,baseline_sha256=digest(BASE/source),parent_branch=parent,
        input_module=module.__name__,input_manifest=read_json(module.OUT/'train_manifest.json'),
        parameters=params,mode=mode,temperature=.5,maximum_iterations=cap,early_stopping_rounds=120,
        native_fitter='probe_advanced_native107.py',reuse_roots=['outputs/v107_advanced_probe'] if number==108 else [],code={p:digest(BASE/p) for p in code},
        versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,lightgbm=native.shared_data.v2.lgb.__version__),
        preserved_files=preserved,strategies=GRIDS,screening_minimum_mean_gain=1e-5,
        full_minimum_mean_gain=1e-5,full_minimum_alternative_gain=1e-5,minimum_full_fold_wins=4,
        predeclared_futility='Stop after any completed fold when all recipes cannot achieve four fold wins, or after five folds if all fail mean/win gates')
    if (out/'runner_manifest.json').exists():
        recorded=read_json(out/'runner_manifest.json')
        frozen['preserved_files']=recorded['preserved_files']
    guarded(out/'runner_manifest.json',frozen)
    old=ctx.scores(state,folds=(1,2,3,4,5));_,b=ctx.fresh
    fresh_old=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,'seed2027')))
    assert abs(np.mean(old)-state['cv']['mean_auc'])<1e-12 and abs(fresh_old-state['fresh_split']['selected_auc'])<1e-12
    native.OUT=out;native.PARAMS=params
    pred={};scores={};screen=[];full=[];chosen=None;stopped=None
    def evaluate(tag):
        reuse(ctx,tag,frozen,out)
        pred[tag]=native.fit(ctx,inputs,tag,frozen)['bag']
        _,ids=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag.split('_')[-1])-1]
        scores[tag]={}
        for strategy,grid in GRIDS.items():
            for fraction in grid:
                k=f'{strategy}_{fraction}'
                p=mixture(ctx,state,tag,pred[tag],fraction,strategy,parent)
                scores[tag][k]=float(roc_auc_score(ctx.y.iloc[ids],p))
    print(f'Round {number}: {mode}, {module.__name__}, client-disjoint validation.',flush=True)
    for f in [1,2]:evaluate(f'fold_{f}')
    for strategy,grid in GRIDS.items():
        for fraction in grid:
            k=f'{strategy}_{fraction}';v=[scores[f'fold_{f}'][k] for f in [1,2]]
            screen.append(dict(strategy=strategy,fraction=fraction,screening_scores=v,screening_gain=float(np.mean(v)-np.mean(old[:2]))))
    save_json(out/'screening.json',screen);print(screen,flush=True)
    assert all(digest(BASE/p)==h for p,h in frozen['code'].items())
    assert all(digest(BASE/p)==h for p,h in frozen['preserved_files'].items())
    if phase=='screen':
        save_json(out/'progress.json',dict(status='screened',maximum_screening_gain=max(r['screening_gain'] for r in screen)))
        return
    equivalent=False
    if number==108:
        checks=[proof(ctx,t,frozen,'outputs/v107_advanced_probe') for t in [f'fold_{j}' for j in range(1,6)]+['seed2027']]
        equivalent=all(c is not None for c in checks)
        if equivalent:save_json(out/'cap_equivalence.json',dict(passed=True,proofs=checks,no_new_fit_needed=True))
    if phase=='reject':stopped='Not among the predeclared best two capacity screens; not fully confirmed'
    elif equivalent:stopped='All six1500-cap fits already early-stopped;2200 produces the same fits, no distinct model added'
    elif max(r['screening_gain'] for r in screen)>1e-5:
        for f in [3,4,5]:
            evaluate(f'fold_{f}')
            feasible=[]
            for r in screen:
                k=f'{r["strategy"]}_{r["fraction"]}';v=[scores[f'fold_{j}'][k] for j in range(1,f+1)]
                wins=sum(a>z for a,z in zip(v,old))
                feasible.append(dict(strategy=r['strategy'],fraction=r['fraction'],fold_aucs=v,fold_wins=wins,maximum_possible_wins=wins+5-f))
            save_json(out/'partial_comparisons.json',feasible)
            if all(r['maximum_possible_wins']<4 for r in feasible):
                stopped=f'All mixtures cannot reach four fold wins after fold {f}';break
        if stopped is None:
            possible=[r for r in feasible if r['fold_wins']>=4 and np.mean(r['fold_aucs'])-np.mean(old)>1e-5]
            if possible:
                evaluate('seed2027')
                for r in screen:
                    k=f'{r["strategy"]}_{r["fraction"]}';v=[scores[f'fold_{f}'][k] for f in range(1,6)]
                    fresh=scores['seed2027'][k]
                    full.append(dict(**r,fold_aucs=v,mean_auc=float(np.mean(v)),alternative_auc=fresh,
                        mean_gain=float(np.mean(v)-np.mean(old)),alternative_gain=fresh-fresh_old,
                        fold_wins=sum(a>z for a,z in zip(v,old))))
                passing=[r for r in full if r['mean_gain']>1e-5 and r['alternative_gain']>1e-5 and r['fold_wins']>=4]
                if passing:chosen=max(passing,key=lambda r:r['mean_auc'])
            else:stopped='All mixtures failed five-fold mean/win gate; alternative-split training unnecessary'
    else:stopped='Two-fold screening failed'
    report=dict(baseline_source=source,parent_branch=parent,input_module=module.__name__,mode=mode,
        screening=screen,full_confirmations=full,promotion_ready=chosen,promoted=False,
        stopped_reason=stopped,best_pointer_changed=False,uploaded_by_agent=False,completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(out/'report.json',report)
    assert all(digest(BASE/p)==h for p,h in frozen['code'].items())
    assert all(digest(BASE/p)==h for p,h in frozen['preserved_files'].items())
    # Record canonical forecasts and a candidate, without changing the best pointer.
    formal=BASE/f'outputs/v{number}_search';formal.mkdir(parents=True,exist_ok=True)
    guarded(formal/'runner_manifest.json',dict(baseline_source=source,preserved_files=frozen['preserved_files'],
        code=frozen['code'],native_manifest_sha256=digest(out/'runner_manifest.json')))
    retained=clone(state)
    if chosen:
        testing=module.load('test');del testing
        from advanced_bag_runtime_v107 import signature
        folder=BASE/f'outputs/v{number}_advanced_exports/bag';folder.mkdir(parents=True,exist_ok=True)
        tags=[f'fold_{i}' for i in range(1,6)]+['seed2027']
        spec=dict(kind='lightgbm',parameters=params,categorical=module.CATEGORICAL,
            columns=inputs['features'].columns.tolist(),folder=folder.relative_to(BASE).as_posix(),
            fresh_folder=folder.relative_to(BASE).as_posix(),existing_only=False,
            advanced_bag_signature=signature(params,module.__name__,.5,mode),
            native_maximum_iterations=cap,native_probe_manifest_sha256=digest(out/'runner_manifest.json'),native_probe_implementation_sha256=digest(BASE/'probe_advanced_native107.py'),
            native_probe_prediction_sha256={t:digest(out/f'{t}.csv') for t in tags})
        for tag in tags:
            met=read_json(out/f'{tag}_metrics.json')
            assert met['prediction_sha256']==digest(out/f'{tag}.csv') and met['model_sha256']==digest(out/f'{tag}_model.txt')
            tokens=pd.read_csv(out/f'{tag}.csv',dtype='string')[['client_id','target','bag']].rename(columns={'bag':'prediction'})
            buf=io.StringIO(newline='');tokens.to_csv(buf,index=False);payload=buf.getvalue().encode('utf-8')
            dest=folder/f'{tag}.csv'
            if dest.exists():assert dest.read_bytes()==payload
            else:dest.write_bytes(payload)
            actual=pd.read_csv(dest);prior=pd.read_csv(out/f'{tag}.csv')
            assert np.array_equal(actual.prediction,prior.bag)
            guarded(folder/f'{tag}_configuration.json',dict(model=spec,native_source_prediction_sha256=digest(out/f'{tag}.csv')))
            guarded(folder/f'{tag}_metrics.json',dict(auc=float(roc_auc_score(actual.target,actual.prediction)),best_iteration=met['best_iteration'],
                elapsed_seconds=met['elapsed_seconds'],classifier_retrained=False,native_source_metrics_sha256=digest(out/f'{tag}_metrics.json')))
        key=f'v{number}_advanced_bag';retained['models'][key]=spec
        fraction=chosen['fraction']
        if chosen['strategy']=='add':
            retained['weights']={k:w*(1-fraction) for k,w in state['weights'].items()};retained['weights'][key]=fraction
        else:
            retained['weights'][parent]*=1-fraction;retained['weights'][key]=state['weights'][parent]*fraction
        retained['version']=f'v{number}_{mode}_{chosen["strategy"]}_{fraction}'
    stage=dict(screening_improvement=max(r['screening_gain'] for r in screen),stage_promoted=chosen is not None,
        full_confirmations=full,stopped_reason=stopped,native_report_sha256=digest(out/'report.json'))
    if full:
        display=chosen or max(full,key=lambda r:r['mean_auc'])
        stage.update(cv=dict(mean_auc=display['mean_auc']),fresh_split=dict(selected_auc=display['alternative_auc'],baseline_auc=fresh_old))
    save_json(formal/'advanced_stage_report.json',stage)
    finish(ctx,retained,state,number,formal,['advanced'],source,f'第{number}轮：{mode}结构实验',[
        f'结构模式{mode}，输入模块{module.__name__}；客户划分、参数、输入和代码在训练前冻结。',
        '梯度经有限差分验证，正对角海森为完整海森上界；不构造账单级欺诈标签。',
        '先两折筛选，完整五折平均及另一历史划分均提高超过0.00001且至少4折改善才纳入。',
        '训练过程中若所有预设融合均不可能满足4折改善，按预先声明的规则停止。',
        '历史划分反复参与选择，不是独立新测试；未自动上传。'],f'第{number}轮验证说明.md')
    save_json(out/'progress.json',dict(status='completed',promoted=chosen is not None,stopped_reason=stopped))
    print(dict(round=number,promotion_ready=chosen,stopped_reason=stopped),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--round',type=int,required=True);p.add_argument('--source',required=True);p.add_argument('--phase',choices=['all','screen','reject'],default='all')
    a=p.parse_args();main(a.round,a.source,a.phase)



