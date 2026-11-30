"""Reuse only a complete, identically configured, already early-stopped GBDT fit."""
from pathlib import Path
import hashlib,time,shutil
from v18_support import BASE,read_json,save_json,digest,clone


def proof(ctx,tag,frozen,root):
    root=Path(root)
    if not root.is_absolute():root=BASE/root
    assert root.resolve().is_relative_to(BASE.resolve())
    if not (root/'runner_manifest.json').exists() or not (root/f'{tag}_metrics.json').exists():return None
    source=read_json(root/'runner_manifest.json');metrics=read_json(root/f'{tag}_metrics.json')
    if frozen['mode']!='coverage' or not frozen['parameters'].get('deterministic'):return None
    if frozen['parameters'].get('boosting_type','gbdt')!='gbdt':return None
    keys=['parameters','temperature','mode','input_module','input_manifest','native_fitter','versions','early_stopping_rounds','code']
    if any(source.get(k)!=frozen.get(k) for k in keys):return None
    if source['maximum_iterations']>frozen['maximum_iterations']:return None
    if not metrics.get('early_stopped') or metrics['iterations_evaluated']>=source['maximum_iterations']:return None
    if not (0<metrics['best_iteration']<=metrics['iterations_evaluated']):return None
    a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag.split('_')[-1])-1]
    old=read_json(root/f'{tag}_configuration.json')
    train_sha=hashlib.sha256(a.tobytes()).hexdigest();valid_sha=hashlib.sha256(b.tobytes()).hexdigest()
    if old['train_client_indices_sha256']!=train_sha or old['valid_client_indices_sha256']!=valid_sha:return None
    assert old['frozen']==source
    assert digest(root/f'{tag}.csv')==metrics['prediction_sha256']
    assert digest(root/f'{tag}_model.txt')==metrics['model_sha256']
    assert all(digest(BASE/p)==h for p,h in source['code'].items())
    return dict(source_root=root.relative_to(BASE).as_posix(),source_manifest_sha256=digest(root/'runner_manifest.json'),
        source_metrics_sha256=digest(root/f'{tag}_metrics.json'),original_cap=source['maximum_iterations'],
        requested_cap=frozen['maximum_iterations'],iterations_evaluated=metrics['iterations_evaluated'],
        best_iteration=metrics['best_iteration'],train_sha256=train_sha,valid_sha256=valid_sha)


def reuse(ctx,tag,frozen,out):
    if (out/f'{tag}.csv').exists() and (out/f'{tag}_metrics.json').exists():return False
    for source_root in frozen.get('reuse_roots',[]):
        checked=proof(ctx,tag,frozen,source_root)
        if checked is None:continue
        started=time.time();root=BASE/checked['source_root']
        guard=dict(frozen=frozen,train_client_indices_sha256=checked['train_sha256'],valid_client_indices_sha256=checked['valid_sha256'])
        path=out/f'{tag}_configuration.json'
        if path.exists():assert read_json(path)==guard
        else:save_json(path,guard)
        for filename in [f'{tag}.csv',f'{tag}_model.txt']:
            temporary=out/(filename+'.reuse_tmp');shutil.copyfile(root/filename,temporary);temporary.replace(out/filename)
        met=clone(read_json(root/f'{tag}_metrics.json'))
        met.update(original_elapsed_seconds=met['elapsed_seconds'],elapsed_seconds=round(time.time()-started,3),
            requested_maximum_iterations=frozen['maximum_iterations'],classifier_retrained=False,early_stop_prefix_reuse=checked)
        save_json(out/f'{tag}_metrics.json',met)
        print(f'Reused proven early-stopped fit {tag}: {checked["best_iteration"]} best / {checked["iterations_evaluated"]} evaluated; cap {checked["original_cap"]}->{checked["requested_cap"]}',flush=True)
        return True
    return False
