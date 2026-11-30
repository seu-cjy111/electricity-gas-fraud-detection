"""Paired branch checks against the current parent's proven extra-split fits."""
from types import SimpleNamespace
import gc,hashlib
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from blend_methods_v12 import combine
from advanced_prefix_reuse107 import reuse
from v18_support import BASE,read_json,save_json,digest,clone
import probe_refined_native129 as native

SEEDS=[2028,2030]


def baseline_forecast(ctx,key,spec,seed,split):
    number=int(key.split('_')[0][1:])
    refined=bool(spec.get('refined_bag_signature'))
    sig=spec.get('refined_bag_signature') or spec['extension_bag_signature']
    root=BASE/f'outputs/v{number}_{"refined" if refined else "advanced"}_probe/stability/seed{seed}'
    guard=read_json(root/'fold_1_configuration.json');frozen=guard['frozen'];metrics=read_json(root/'fold_1_metrics.json')
    assert frozen['parameters']==spec['parameters'] and frozen['temperature']==sig['temperature']
    assert frozen['input_manifest']==sig['train_manifest'] and frozen['split_seed']==seed
    fitter='probe_refined_native129.py' if refined else 'probe_advanced_native107.py'
    assert digest(BASE/fitter)==frozen['native_fitter_sha256']
    implementation='refined_stability129.py' if refined else 'extension_stability121.py'
    assert digest(BASE/implementation)==frozen['stability_implementation_sha256']
    assert digest(root/'fold_1.csv')==metrics['prediction_sha256'] and digest(root/'fold_1_model.txt')==metrics['model_sha256']
    a,b=split
    assert hashlib.sha256(a.tobytes()).hexdigest()==guard['train_client_indices_sha256']
    assert hashlib.sha256(b.tobytes()).hexdigest()==guard['valid_client_indices_sha256']
    frame=pd.read_csv(root/'fold_1.csv').set_index('client_id')
    assert frame.index.is_unique and len(frame)==len(b)
    frame=frame.loc[ctx.index[b]];assert np.array_equal(frame.target,ctx.y.iloc[b])
    return frame.bag.to_numpy(),root


def check(ctx,inputs,frozen,recipe,state,parent,root):
    spec=state['models'][parent]
    commitment=dict(parent=parent,parent_specification=spec,recipe=recipe,seeds=SEEDS,
                    comparison='Only current-parent/new bill branches refitted or provenance-checked on the same clients',
                    recipe_fixed_before_extra_splits=True)
    path=root/'stability_commitment.json'
    if path.exists():assert read_json(path)==commitment
    else:save_json(path,commitment)
    if recipe['strategy']=='replace':alpha=recipe['fraction']
    else:
        f=recipe['fraction'];alpha=f/(state['weights'][parent]*(1-f)+f)
    rows=[];saved_out,saved_params=native.OUT,native.PARAMS
    try:
        for seed in SEEDS:
            split=train_test_split(np.arange(len(ctx.index)),test_size=.2,stratify=ctx.y,random_state=seed)
            old,baseline_root=baseline_forecast(ctx,parent,spec,seed,split)
            adapter=SimpleNamespace(index=ctx.index,y=ctx.y,folds=[split])
            out=root/'stability'/f'seed{seed}';out.mkdir(parents=True,exist_ok=True)
            config={k:clone(frozen[k]) for k in ['mode','temperature','maximum_iterations','early_stopping_rounds','parameters','input_module','input_manifest','native_fitter','versions','code']}
            config.update(split_seed=seed,split_unit='client',native_fitter_sha256=digest(BASE/'probe_refined_native129.py'),
                          stability_implementation_sha256=digest(BASE/'refined_stability129.py'),
                          reuse_roots=[baseline_root.relative_to(BASE).as_posix()] if spec.get('refined_bag_signature') else [])
            manifest=out/'runner_manifest.json'
            if manifest.exists():assert read_json(manifest)==config
            else:save_json(manifest,config)
            native.OUT=out;native.PARAMS=frozen['parameters']
            print(f'Extra split {seed}: verified cached parent {parent}; fitting candidate tau={frozen["temperature"]}, cap={frozen["maximum_iterations"]}.',flush=True)
            reuse(adapter,'fold_1',config,out)
            new=native.fit(adapter,inputs,'fold_1',config)['bag']
            y=ctx.y.iloc[split[1]]
            oldauc=float(roc_auc_score(y,old));newauc=float(roc_auc_score(y,new))
            mixed=combine(np.column_stack([old,new]),[1-alpha,alpha],'rank')
            score=float(roc_auc_score(y,mixed))
            rows.append(dict(seed=seed,parent_branch_auc=oldauc,candidate_branch_auc=newauc,fixed_branch_mixture_auc=score,
                             gain=score-oldauc,parent=parent,parent_csv_sha256=digest(baseline_root/'fold_1.csv'),client_disjoint=True))
            save_json(root/'stability_progress.json',rows);gc.collect()
        gains=[r['gain'] for r in rows]
        result=dict(passed=min(gains)>=0 and float(np.mean(gains))>1e-5,rows=rows,mean_gain=float(np.mean(gains)),
                    complete_ensemble_retrained=False,scope='Branch-only paired diagnostic on reused historical clients; not independent test data',
                    fixed_new_branch_weight=alpha)
        save_json(root/'stability.json',result)
        return result
    finally:native.OUT,native.PARAMS=saved_out,saved_params
