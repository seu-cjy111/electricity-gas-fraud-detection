"""第46轮正读数停滞实验的固定客户划分、缓存、模型命名与完整复核。"""
from contextlib import contextmanager
from types import SimpleNamespace
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import v10_search_common as shared
import v19_search as engine
from refine_v22_weights import Experiment as CachedExperiment
from v18_support import BASE,clone,digest,read_json,save_json
from cached_weight_confirmation import confirm
from finish_feature_round import finish


class Experiment(CachedExperiment):
    def __init__(self,out):
        super().__init__()
        self.out=out

    def prediction(self,model,tag):
        folder=BASE/model['fresh_folder' if tag=='seed2027' else 'folder']
        if folder.resolve().is_relative_to(self.out.resolve()):
            return engine.Experiment.prediction(self,model,tag)
        return super().prediction(model,tag)

    def complete(self,candidate,baseline,name):
        retained,report=engine.Experiment.complete(self,candidate,baseline,name)
        path=self.out/f'{name}_candidate.json'
        saved=read_json(path)
        saved['source_report']=(self.out/f'{name}_report.json').relative_to(BASE).as_posix()
        save_json(path,saved)
        return saved if report['promoted'] else retained,report


def trials(state,key,label,number,runner,changes=None,columns=None,signatures=None):
    name=f'v{number}_{label}'
    assert name not in state['models'],'New model key must not overwrite an existing model'
    model=engine.variants(state,key,name,changes or {})[0]['models'][name]
    folder=f'outputs/v{number}_search/{name}'
    model.update(folder=folder,fresh_folder=folder,new_round_support_sha256=digest(__file__),
                 round_runner_sha256=digest(runner))
    if columns is not None:
        model['columns']=list(dict.fromkeys(columns))
    if signatures:
        model.update(clone(signatures))
    assert set(model['categorical']).issubset(model['columns'])
    kind=model['kind']
    total=sum(state['weights'][k] for k,m in state['models'].items() if m['kind']==kind)
    result=[]
    for mode in ['family','pair']:
        for fraction in [.25,.4,.5,.75,1.]:
            candidate=clone(state)
            candidate['models'][name]=clone(model)
            if mode=='family':
                for k,m in state['models'].items():
                    if m['kind']==kind:
                        candidate['weights'][k]=state['weights'][k]*(1-fraction)
                candidate['weights'][name]=total*fraction
            else:
                candidate['weights'][key]=state['weights'][key]*(1-fraction)
                candidate['weights'][name]=state['weights'][key]*fraction
            candidate['version']=f'{name}_{mode}_{fraction}'
            assert min(candidate['weights'].values())>=0 and abs(sum(candidate['weights'].values())-1)<1e-12
            result.append(candidate)
    return result


def load_pool(ctx):
    from meter_peer_features_v13 import additions as peers
    from peer_time_features_v17 import additions as times
    from peer_consumption_features_v20 import additions as consumption
    from reading_continuity_features_v21 import additions as readings
    from anomaly_features_v28 import additions as anomalies
    from meter_graph_features_v29 import additions as graph
    from corrected_date_features_v32 import additions as corrected
    from billing_cadence_features_v36 import additions as cadence
    from lifecycle_features_v41 import additions as lifecycle
    from flat_reading_features_v46 import additions as flat
    from meter_reconciliation_features_v50 import additions as reconciliation
    from persistent_usage_features_v88 import additions as persistent
    matrix=ctx.load_features().join(peers(),validate='one_to_one').join(times(),validate='one_to_one')
    matrix=matrix.join(consumption(),validate='one_to_one').join(readings(),validate='one_to_one')
    matrix=matrix.join(anomalies(),validate='one_to_one').join(graph(),validate='one_to_one')
    matrix=matrix.join(corrected(),validate='one_to_one').join(cadence(),validate='one_to_one')
    matrix=matrix.join(lifecycle(),validate='one_to_one').join(flat(),validate='one_to_one').join(reconciliation(),validate='one_to_one')
    matrix=matrix.join(persistent(),validate='one_to_one')
    assert matrix.index.equals(ctx.index) and matrix.columns.is_unique and 'target' not in matrix
    assert not np.isinf(matrix.to_numpy()).any()
    ctx.X=matrix


@contextmanager
def context(number,runner):
    old=engine.OUT,shared.OUT
    out=BASE/f'outputs/v{number}_search'
    try:
        engine.OUT=out
        shared.OUT=out
        out.mkdir(parents=True,exist_ok=True)
        recorded=read_json(out/'runner_manifest.json') if (out/'runner_manifest.json').exists() else None
        source=recorded['baseline_source'] if recorded else read_json('best_cv_config.json')['source_candidate']
        assert source in [f'v{n}_candidate_config.json' for n in range(18,number)]
        state=read_json(source)
        numbers=[7,16,17]+list(range(18,number))
        kept=[f'v{n}_candidate_config.json' for n in numbers if (BASE/f'v{n}_candidate_config.json').exists()]
        kept += [f'outputs/submission_v{n}/submission_v{n}.csv' for n in [4]+numbers
                 if (BASE/f'outputs/submission_v{n}/submission_v{n}.csv').exists()]
        if recorded:
            kept=list(recorded['preserved_files'])
        from corrected_date_features_v32 import dependencies
        code=list(dict.fromkeys([str(runner.relative_to(BASE)),'new_rounds_v46_support.py','lifecycle_features_v41.py','flat_reading_features_v46.py','meter_reconciliation_features_v50.py','persistent_usage_features_v88.py',
            'billing_cadence_features_v36.py','corrected_date_features_v32.py','build_corrected_date_matrix_v32.py',
            'anomaly_features_v28.py','meter_graph_features_v29.py','cached_weight_confirmation.py',
            'refine_v22_weights.py','v19_search.py','v18_support.py','v17_support.py','v10_search_common.py',
            'blend_methods_v12.py','finish_feature_round.py','make_submission_best.py','full_model_cache.py',
            'verify_latest_submission.py','pairwise_auc_objective.py','pairwise_model_runtime.py']+dependencies()))
        inputs=['train/client_train.csv','train/invoice_train.csv','test/client_test.csv','test/invoice_test.csv','SampleSubmission.csv']
        specification=dict(baseline_source=source,source=state,code={p:digest(BASE/p) for p in code},
            versions=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__,lightgbm=shared.data.v2.lgb.__version__,
                          catboost=shared.data.catboost.__version__,xgboost=shared.xgb.__version__),
            inputs={p:dict(size=(BASE/p).stat().st_size,mtime_ns=(BASE/p).stat().st_mtime_ns) for p in inputs},
            preserved_files={p:digest(BASE/p) for p in kept})
        guard=out/'runner_manifest.json'
        if guard.exists():
            assert read_json(guard)==specification,'流程或输入改变，请使用新实验目录'
        else:
            save_json(guard,specification)
        ctx=Experiment(out)
        assert abs(np.mean(ctx.scores(state,folds=(1,2,3,4,5)))-state['cv']['mean_auc'])<1e-12
        _,b=ctx.fresh
        assert abs(roc_auc_score(ctx.y.iloc[b],ctx.blend(state,'seed2027'))-state['fresh_split']['selected_auc'])<1e-12
        load_pool(ctx)
        yield SimpleNamespace(number=number,runner=runner,out=out,source=source,state=state,ctx=ctx)
    finally:
        engine.OUT,shared.OUT=old


def stage(env,state,name,candidates):
    for candidate in candidates:
        for key in set(candidate['models'])-set(state['models']):
            assert set(candidate['models'][key]['columns']).issubset(env.ctx.X.columns)
    native=engine.stage(env.ctx,state,name,candidates)
    return confirm(env.ctx,state,native,name,candidates,env.out)


def finalize(env,state,reference,names,title,description,document):
    return finish(env.ctx,state,reference,env.number,env.out,names,env.source,title,description,
                  document_name=document)
