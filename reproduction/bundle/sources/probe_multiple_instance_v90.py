"""Isolated invoice learner: client-disjoint fits, bounded sampling, no pointer changes."""
from pathlib import Path
import gc
import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import sklearn
from refine_v22_weights import Experiment
from v18_support import BASE, clone, digest, read_json, save_json
from blend_methods_v12 import combine
from bill_level_features_v89 import load, CATEGORICAL
from multiple_instance_objective_v90 import CustomerBagObjective, risk, NAME
from v10_search_common import data as shared_data

OUT = BASE/'outputs/v90_bag_probe'
PARAMS = dict(objective=NAME, metric='None', learning_rate=.04, num_leaves=63,
    min_data_in_leaf=500, feature_fraction=.9, bagging_fraction=.8, bagging_freq=1,
    lambda_l2=10., lambda_l1=.1, max_bin=128, num_threads=8, seed=42,
    deterministic=True, force_col_wise=True, max_delta_step=2., verbosity=-1)
FRACTIONS = [.025, .05, .1, .2]
METHODS = ['bag']


def mixture(ctx, state, tag, prediction, fraction):
    values, weights, seen = [], [], {}
    def add(p, weight):
        signature = __import__('hashlib').sha256(p.tobytes()).hexdigest()
        if signature in seen:
            i = seen[signature]
            assert np.array_equal(values[i], p)
            weights[i] += weight
        else:
            seen[signature] = len(values)
            values.append(p)
            weights.append(weight)
    for key, model in state['models'].items():
        if state['weights'][key] > 0:
            add(np.asarray(ctx.prediction(model, tag), dtype='float64'), state['weights'][key]*(1-fraction))
    if fraction:
        add(np.asarray(prediction, dtype='float64'), fraction)
    return combine(np.column_stack(values), weights, state['blend_method'])


def fit(ctx, inputs, tag, frozen):
    path = OUT/f'{tag}.csv'
    metrics_path = OUT/f'{tag}_metrics.json'
    guard = OUT/f'{tag}_configuration.json'
    a, b = ctx.fresh if tag == 'seed2027' else ctx.folds[int(tag.split('_')[-1])-1]
    specification = dict(frozen=frozen, train_client_indices_sha256=__import__('hashlib').sha256(a.tobytes()).hexdigest(),
        valid_client_indices_sha256=__import__('hashlib').sha256(b.tobytes()).hexdigest())
    if guard.exists():
        assert read_json(guard) == specification
    else:
        save_json(guard, specification)
    if not (path.exists() and metrics_path.exists()):
        started = time.time()
        assert not np.intersect1d(a, b).size
        n = len(ctx.index)
        tr, va = np.full(n, -1, dtype='int32'), np.full(n, -1, dtype='int32')
        tr[a], va[b] = np.arange(len(a)), np.arange(len(b))
        cid = inputs['cid']
        ri, vi = np.flatnonzero(tr[cid] >= 0), np.flatnonzero(va[cid] >= 0)
        assert not np.intersect1d(cid[ri], cid[vi]).size
        local_train, local_valid = tr[cid[ri]], va[cid[vi]]
        train_y, valid_y = ctx.y.iloc[a].to_numpy(), ctx.y.iloc[b].to_numpy()
        label_train, label_valid = train_y[local_train], valid_y[local_valid]
        xa, xb = inputs['features'].iloc[ri].copy(), inputs['features'].iloc[vi].copy()
        prior = float(train_y.mean())
        assert 0 < prior < 1
        base_margin = float(np.log(prior/(1-prior)))
        lgb = shared_data.v2.lgb
        parameters = clone(PARAMS)
        parameters['objective'] = CustomerBagObjective(local_train,train_y,base_margin)
        da = lgb.Dataset(xa, label=label_train, categorical_feature=CATEGORICAL)
        db = lgb.Dataset(xb, label=label_valid, reference=da, categorical_feature=CATEGORICAL)
        def client_auc(prediction, dataset):
            assert np.array_equal(dataset.get_label(), label_valid)
            p = risk(prediction,local_valid,len(b),base_margin)
            return 'customer_bag_auc', float(roc_auc_score(valid_y,p)), True
        save_json(OUT/'progress.json', dict(split=tag, status='training',
            started_at=time.strftime('%Y-%m-%d %H:%M:%S'), train_customers=len(a),
            valid_customers=len(b), train_bills=len(ri), valid_bills=len(vi)))
        print(f'Customer-bag learner {tag}: {len(a)} train customers / {len(ri)} bills; '
              f'{len(b)} validation customers / {len(vi)} bills', flush=True)
        fitted = lgb.train(parameters, da, num_boost_round=900, valid_sets=[db], feval=client_auc,
            callbacks=[lgb.early_stopping(120, first_metric_only=True), lgb.log_evaluation(150)])
        prediction = fitted.predict(xb,num_iteration=fitted.best_iteration,raw_score=True)
        grouped = dict(bag=risk(prediction,local_valid,len(b),base_margin))
        model_file = OUT/f'{tag}_model.txt'
        fitted.save_model(str(model_file), num_iteration=fitted.best_iteration)
        frame = pd.DataFrame(dict(client_id=ctx.index[b], target=valid_y, **grouped))
        temporary = path.with_suffix('.csv.part')
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        metrics = dict(best_iteration=int(fitted.best_iteration), elapsed_seconds=round(time.time()-started, 2),
            auc={m: float(roc_auc_score(valid_y, grouped[m])) for m in METHODS},
            train_customers=len(a), valid_customers=len(b), train_bills=len(ri), valid_bills=len(vi),
            disjoint_customers=True, equal_customer_loss_weight=True, base_margin=base_margin,
            model_sha256=digest(model_file), prediction_sha256=digest(path))
        save_json(metrics_path, metrics)
        del fitted, xa, xb, da, db
        gc.collect()
    completed = read_json(metrics_path)
    assert completed['prediction_sha256'] == digest(path)
    assert completed['model_sha256'] == digest(OUT/f'{tag}_model.txt')
    frame = pd.read_csv(path).set_index('client_id').loc[ctx.index[b]]
    assert frame.index.is_unique and len(frame) == len(b)
    assert np.array_equal(frame.target, ctx.y.iloc[b])
    assert np.isfinite(frame[METHODS].to_numpy()).all()
    assert frame[METHODS].ge(0).all().all() and frame[METHODS].le(1).all().all()
    return {m: frame[m].to_numpy() for m in METHODS}


def main():
    math = read_json('outputs/continuous_search/multiple_instance90_math_preflight.json')
    assert math['passed'] and math['objective_sha256'] == digest(BASE/'multiple_instance_objective_v90.py')
    preflight = read_json('outputs/continuous_search/bill_level89_preflight.json')
    assert preflight['passed']
    assert digest(BASE/'bill_level_features_v89.py') == preflight['features_sha256']
    assert digest(BASE/'bill_level_runtime_v89.py') == preflight['runtime_sha256']
    native_preflight = read_json('outputs/continuous_search/multiple_instance90_native_preflight.json')
    assert native_preflight['passed'] and native_preflight['probe_sha256'] == digest(Path(__file__))
    inputs = load('train')
    OUT.mkdir(parents=True, exist_ok=True)
    existing = read_json(OUT/'runner_manifest.json') if (OUT/'runner_manifest.json').exists() else None
    source = existing['baseline_source'] if existing else read_json('best_cv_config.json')['source_candidate']
    state = read_json(source)
    ctx = Experiment()
    assert inputs['client_index'].equals(ctx.index)
    kept = list(existing['preserved_files']) if existing else [str(p.relative_to(BASE)).replace('\\','/')
        for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))]
    code = ['probe_multiple_instance_v90.py', 'bill_level_features_v89.py', 'bill_level_runtime_v89.py',
            'check_bill_level89.py', 'multiple_instance_objective_v90.py', 'check_multiple_instance90.py', 'refine_v22_weights.py', 'v19_search.py', 'v18_support.py',
            'blend_methods_v12.py']
    frozen = dict(baseline_source=source, baseline_sha256=digest(BASE/source),
        input_manifest=read_json('outputs/v89_bill_inputs/train_manifest.json'),
        code={p:digest(BASE/p) for p in code}, parameters=PARAMS, maximum_iterations=900,
        early_stopping_rounds=120, early_stopping_metric='validation customer logmeanexp pooled probability AUC',
        versions=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                      sklearn=sklearn.__version__, lightgbm=shared_data.v2.lgb.__version__, scipy=__import__('scipy').__version__),
        preserved_files={p:digest(BASE/p) for p in kept}, fractions=FRACTIONS, aggregations=METHODS,
        screening_minimum_mean_gain=1e-5, full_minimum_mean_gain=1e-5,
        full_minimum_alternative_gain=1e-5, minimum_full_fold_wins=4,
        customer_level_loss='One logistic loss per pooled customer; repeated Dataset labels are bookkeeping only',
        candidate_promotion_requires_full_inference_integration=True)
    if existing:
        assert existing == frozen, 'Changed inputs or code require a new probe directory'
    else:
        save_json(OUT/'runner_manifest.json', frozen)
    old = ctx.scores(state, folds=(1,2,3,4,5))
    assert abs(np.mean(old)-state['cv']['mean_auc']) < 1e-12
    _, b = ctx.fresh
    old_fresh = float(roc_auc_score(ctx.y.iloc[b], ctx.blend(state,'seed2027')))
    assert abs(old_fresh-state['fresh_split']['selected_auc']) < 1e-12
    predictions = {tag:fit(ctx,inputs,tag,frozen) for tag in ['fold_1','fold_2']}
    rows = []
    for method in METHODS:
        for fraction in FRACTIONS:
            scores = []
            for f in [1,2]:
                _, b = ctx.folds[f-1]
                p = mixture(ctx,state,f'fold_{f}',predictions[f'fold_{f}'][method],fraction)
                scores.append(float(roc_auc_score(ctx.y.iloc[b],p)))
            row = dict(aggregation=method, fraction=fraction, screening_scores=scores,
                       screening_gain=float(np.mean(scores)-np.mean(old[:2])))
            rows.append(row)
            print(row, flush=True)
    save_json(OUT/'screening.json', rows)
    full, chosen = [], None
    if max(r['screening_gain'] for r in rows) > 1e-5:
        for tag in ['fold_3','fold_4','fold_5','seed2027']:
            predictions[tag] = fit(ctx,inputs,tag,frozen)
        for row in rows:
            scores = []
            for f in range(1,6):
                _, b = ctx.folds[f-1]
                p = mixture(ctx,state,f'fold_{f}',predictions[f'fold_{f}'][row['aggregation']],row['fraction'])
                scores.append(float(roc_auc_score(ctx.y.iloc[b],p)))
            _, b = ctx.fresh
            p = mixture(ctx,state,'seed2027',predictions['seed2027'][row['aggregation']],row['fraction'])
            fresh = float(roc_auc_score(ctx.y.iloc[b],p))
            full.append(dict(**row, fold_aucs=scores, mean_auc=float(np.mean(scores)), alternative_auc=fresh,
                mean_gain=float(np.mean(scores)-np.mean(old)), alternative_gain=fresh-old_fresh,
                fold_wins=sum(a>z for a,z in zip(scores,old))))
        passing = [r for r in full if r['mean_gain']>1e-5 and r['alternative_gain']>1e-5 and r['fold_wins']>=4]
        if passing:
            chosen = max(passing,key=lambda r:r['mean_auc'])
    for p, sha in frozen['preserved_files'].items():
        assert digest(BASE/p) == sha
    assert all(digest(BASE/p) == sha for p,sha in frozen['code'].items())
    result = dict(baseline_source=source, screening=rows, full_confirmations=full, promotion_ready=chosen,
        promoted=False, best_pointer_changed=False, full_inference_integration_required=chosen is not None,
        uploaded_by_agent=False, completed_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    save_json(OUT/'report.json', result)
    save_json(OUT/'progress.json', dict(status='completed',promotion_ready=chosen is not None))
    print(json.dumps({k:v for k,v in result.items() if k not in ['screening','full_confirmations']},ensure_ascii=False),flush=True)


if __name__ == '__main__':
    main()
