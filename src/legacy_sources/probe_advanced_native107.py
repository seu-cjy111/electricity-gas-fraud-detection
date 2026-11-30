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
from multiple_instance_objective_v90 import NAME
from structural_bag_objectives_v103 import objective,risk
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
        parameters['objective'] = objective(local_train,train_y,base_margin,frozen['temperature'],frozen['mode'],xa.fuel.to_numpy(dtype='int32'))
        da = lgb.Dataset(xa, label=label_train, categorical_feature=CATEGORICAL)
        db = lgb.Dataset(xb, label=label_valid, reference=da, categorical_feature=CATEGORICAL)
        def client_auc(prediction, dataset):
            assert np.array_equal(dataset.get_label(), label_valid)
            p = risk(prediction,local_valid,len(b),base_margin,frozen['temperature'],frozen['mode'],xb.fuel.to_numpy(dtype='int32'))
            return 'customer_bag_auc', float(roc_auc_score(valid_y,p)), True
        save_json(OUT/'progress.json', dict(split=tag, status='training',
            started_at=time.strftime('%Y-%m-%d %H:%M:%S'), train_customers=len(a),
            valid_customers=len(b), train_bills=len(ri), valid_bills=len(vi)))
        print(f'Customer-bag learner {tag}: {len(a)} train customers / {len(ri)} bills; '
              f'{len(b)} validation customers / {len(vi)} bills', flush=True)
        evaluation_history={}
        fitted = lgb.train(parameters, da, num_boost_round=int(frozen['maximum_iterations']), valid_sets=[db], feval=client_auc,
            callbacks=[lgb.early_stopping(frozen.get('early_stopping_rounds',120), first_metric_only=True), lgb.log_evaluation(150), lgb.record_evaluation(evaluation_history)])
        prediction = fitted.predict(xb,num_iteration=fitted.best_iteration,raw_score=True)
        grouped = dict(bag=risk(prediction,local_valid,len(b),base_margin,frozen['temperature'],frozen['mode'],xb.fuel.to_numpy(dtype='int32')))
        model_file = OUT/f'{tag}_model.txt'
        fitted.save_model(str(model_file), num_iteration=fitted.best_iteration)
        frame = pd.DataFrame(dict(client_id=ctx.index[b], target=valid_y, **grouped))
        temporary = path.with_suffix('.csv.part')
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        metrics = dict(best_iteration=int(fitted.best_iteration), elapsed_seconds=round(time.time()-started, 2),
            auc={m: float(roc_auc_score(valid_y, grouped[m])) for m in METHODS},
            train_customers=len(a), valid_customers=len(b), train_bills=len(ri), valid_bills=len(vi),
            disjoint_customers=True, equal_customer_loss_weight=frozen['mode']!='pairwise', structural_mode=frozen['mode'], base_margin=base_margin,
            iterations_evaluated=len(evaluation_history['valid_0']['customer_bag_auc']),
            early_stopped=len(evaluation_history['valid_0']['customer_bag_auc'])<int(frozen['maximum_iterations']),
            maximum_iterations=int(frozen['maximum_iterations']),requested_maximum_iterations=int(frozen['maximum_iterations']),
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

