"""Fixed extra client splits: retrain both bill branches, never move old OOFs."""
from types import SimpleNamespace
import gc, sys, scipy, sklearn
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
import probe_advanced_native107 as native
from blend_methods_v12 import combine
from v18_support import BASE, read_json, save_json, digest, clone

SEEDS = [2028, 2030]


def check(ctx, inputs, module_name, parameters, recipe, parent_weight, root):
    import bill_window_inputs_v104 as baseline_module
    baseline_spec = read_json('v104_candidate_config.json')['models']['v104_structural_bag']
    baseline_parameters = baseline_spec['parameters']
    commitment = dict(module=module_name, parameters=parameters, recipe=recipe,
                      seeds=SEEDS, comparison='rank mixture of only the old and new bill branches; not the complete ensemble',
                      selection='One recipe committed before extra split evaluation; no re-selection using these scores')
    path=root/'stability_commitment.json'
    if path.exists():assert read_json(path)==commitment
    else:save_json(path,commitment)
    if recipe['strategy']=='replace':alpha=recipe['fraction']
    else:
        f=recipe['fraction'];alpha=f/(parent_weight*(1-f)+f)
    rows=[]
    saved_out,saved_params=native.OUT,native.PARAMS
    try:
        for seed in SEEDS:
            split=train_test_split(np.arange(len(ctx.index)),test_size=.2,stratify=ctx.y,random_state=seed)
            adapter=SimpleNamespace(index=ctx.index,y=ctx.y,folds=[split])
            predictions={}
            for name in ['baseline','candidate']:
                current=baseline_module.load('train') if name=='baseline' else inputs
                params=baseline_parameters if name=='baseline' else parameters
                folder=BASE/'outputs/extension121_stability_baseline'/f'seed{seed}' if name=='baseline' else root/'stability'/f'seed{seed}'
                folder.mkdir(parents=True,exist_ok=True)
                native.OUT=folder;native.PARAMS=params
                module=baseline_module.OUT if name=='baseline' else __import__(module_name).OUT
                frozen=dict(mode='coverage',temperature=.5,maximum_iterations=900,early_stopping_rounds=120,
                    parameters=clone(params),split_seed=seed,split_unit='client',
                    versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,lightgbm=native.shared_data.v2.lgb.__version__),
                    input_manifest=read_json(module/'train_manifest.json'),
                    native_fitter_sha256=digest(BASE/'probe_advanced_native107.py'),
                    stability_implementation_sha256=digest(BASE/'extension_stability121.py'))
                print(f'Extra split {seed}: fitting {name} bill branch; no historical ensemble predictions reused.',flush=True)
                predictions[name]=native.fit(adapter,current,'fold_1',frozen)['bag']
                if name=='baseline':del current;gc.collect()
            ids=split[1];y=ctx.y.iloc[ids]
            old=float(roc_auc_score(y,predictions['baseline']))
            new=float(roc_auc_score(y,predictions['candidate']))
            mixed=combine(np.column_stack([predictions['baseline'],predictions['candidate']]),[1-alpha,alpha],'rank')
            mixed_auc=float(roc_auc_score(y,mixed))
            rows.append(dict(seed=seed,baseline_branch_auc=old,candidate_branch_auc=new,
                             fixed_branch_mixture_auc=mixed_auc,branch_mixture_gain=mixed_auc-old,
                             train_clients=len(split[0]),valid_clients=len(ids),client_disjoint=True))
            save_json(root/'stability_progress.json',rows)
        gains=[r['branch_mixture_gain'] for r in rows]
        passed=min(gains)>=0 and float(np.mean(gains))>1e-5
        result=dict(passed=passed,rows=rows,mean_branch_mixture_gain=float(np.mean(gains)),
            fixed_new_branch_weight=alpha,complete_ensemble_retrained=False,
            interpretation='Additional branch-only stability diagnostic; same historical clients, not independent data or online AUC',
            predeclared_gate='Both extra split branch mixtures non-decreasing, mean gain above0.00001')
        save_json(root/'stability.json',result)
        return result
    finally:native.OUT,native.PARAMS=saved_out,saved_params
