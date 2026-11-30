# -*- coding: utf-8 -*-
"""第十轮共用客户划分、预测缓存和验证；不上传或生成提交文件。"""
from pathlib import Path
import gc
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
import make_submission_v4 as data
import test_v5_cv as v5
import iterate_v6 as v6
from test_xgboost_route import xgb

BASE = Path(__file__).resolve().parent
OUT = BASE / 'outputs/v10_search'


def read_json(path):
    return json.loads((BASE/path).read_text(encoding='utf-8'))


def save_json(path, value):
    path = BASE/path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def base_state():
    c = read_json('v7_candidate_config.json')
    p = c['previous_config']
    cats = c['categorical_columns']
    return dict(version='v7_retained_reference', weights=dict(lightgbm=.5625, catboost=.1875, xgboost=.25),
                models=dict(
                    lightgbm=dict(kind='lightgbm', columns=p['lightgbm_columns'], categorical=cats,
                                  parameters=p['lightgbm_parameters'], folder='outputs/v6_iteration/add_distributions',
                                  fresh_folder='outputs/v6_iteration/fresh_selected_lgb', existing_only=True),
                    catboost=dict(kind='catboost', columns=p['catboost_columns'], categorical=cats,
                                  parameters=p['catboost_parameters'], folder='outputs/v6_iteration/catboost_v5',
                                  fresh_folder='outputs/v6_iteration/fresh_catboost_v5', existing_only=True),
                    xgboost=dict(kind='xgboost', columns=c['xgboost_columns'], categorical=cats,
                                 parameters=c['xgboost_parameters'], folder='outputs/xgboost_route/depth6',
                                 fresh_folder='outputs/xgboost_route/depth6', existing_only=True,
                                 fresh_restore_float32=True)),
                cv=c['cv'], fresh_split=c['fresh_split'])


class Experiment:
    def __init__(self):
        OUT.mkdir(parents=True, exist_ok=True)
        clients = pd.read_csv(BASE/'train/client_train.csv').set_index('client_id')
        self.index, self.y = clients.index, clients.target.astype('int8')
        self.folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(clients, self.y))
        self.fresh = train_test_split(np.arange(len(clients)), test_size=.2, stratify=self.y, random_state=2027)
        self.X = None
        self.cache = {}

    def load_features(self):
        if self.X is None:
            self.X, y, _ = data.features('train')
            self.X = self.X.join(v5.additions(), validate='one_to_one').join(v6.extra_features(), validate='one_to_one')
            assert self.X.index.equals(self.index) and np.array_equal(y, self.y)
        return self.X

    def new_model(self, state, kind, name, columns=None, changes=None):
        result = json.loads(json.dumps(state))
        model = result['models'][kind]
        model.update(folder=f'outputs/v10_search/{name}', fresh_folder=f'outputs/v10_search/{name}', existing_only=False)
        model.pop('fresh_restore_float32', None)
        if columns is not None:
            model['columns'] = columns
        model['parameters'].update(changes or {})
        result['version'] = name
        return result

    def prediction(self, model, tag):
        fresh = tag == 'seed2027'
        a, b = self.fresh if fresh else self.folds[int(tag.split('_')[-1])-1]
        folder = BASE/model['fresh_folder' if fresh else 'folder']
        path = folder/f'{tag}.csv'
        key = str(path)
        if key in self.cache:
            return self.cache[key]
        if not model['existing_only']:
            folder.mkdir(parents=True, exist_ok=True)
            spec = dict(model=model, split_seed=2027 if fresh else 42,
                        implementation_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
            manifest = folder/f'{tag}_configuration.json'
            if manifest.exists():
                assert json.loads(manifest.read_text(encoding='utf-8')) == spec, '配置变更，请更换输出目录'
            else:
                save_json(manifest, spec)
        if path.exists():
            saved = pd.read_csv(path).set_index('client_id')
            assert saved.index.is_unique and len(saved) == len(b)
            saved = saved.loc[self.index[b]]
            assert np.array_equal(saved.target, self.y.iloc[b])
            pred = saved.prediction.to_numpy()
            if fresh and model.get('fresh_restore_float32'):
                pred = pred.astype('float32').astype('float64')
        else:
            assert not model['existing_only'], f'缺少基准预测：{path}'
            X = self.load_features()
            columns, cats, params = model['columns'], model['categorical'], model['parameters']
            xa, xb = X.iloc[a][columns].copy(), X.iloc[b][columns].copy()
            kind = model['kind']
            for col in cats:
                if kind in ('catboost', 'xgboost'):
                    xa[col] = xa[col].fillna(-999).astype('int64').astype(str)
                    xb[col] = xb[col].fillna(-999).astype('int64').astype(str)
                if kind != 'catboost':
                    categories = sorted(xa[col].dropna().unique())
                    xa[col] = pd.Categorical(xa[col], categories=categories)
                    xb[col] = pd.Categorical(xb[col], categories=categories)
            print(f'\n训练 {folder.name} {tag}，{len(columns)} 个特征', flush=True)
            if kind == 'catboost':
                fitted = data.catboost.CatBoostClassifier(**params)
                fitted.fit(data.catboost.Pool(xa, self.y.iloc[a], cat_features=cats),
                           eval_set=data.catboost.Pool(xb, self.y.iloc[b], cat_features=cats),
                           early_stopping_rounds=150, use_best_model=True, verbose=300)
                iteration = int(fitted.get_best_iteration())+1
            elif kind == 'xgboost':
                fitted = xgb.XGBClassifier(**params)
                fitted.fit(xa, self.y.iloc[a], eval_set=[(xb, self.y.iloc[b])], verbose=400)
                iteration = int(fitted.best_iteration)+1
            else:
                fitted = data.v2.lgb.LGBMClassifier(n_estimators=5000, **params)
                fitted.fit(xa, self.y.iloc[a], eval_set=[(xb, self.y.iloc[b])], eval_metric='auc',
                           callbacks=[data.v2.lgb.early_stopping(240, first_metric_only=True), data.v2.lgb.log_evaluation(400)])
                iteration = int(fitted.best_iteration_)
            pred = fitted.predict_proba(xb)[:, 1].astype('float64')
            pd.DataFrame(dict(client_id=self.index[b], target=self.y.iloc[b].to_numpy(), prediction=pred)).to_csv(path, index=False)
            save_json(folder/f'{tag}_metrics.json', dict(auc=float(roc_auc_score(self.y.iloc[b], pred)), best_iteration=iteration))
            del xa, xb, fitted
            gc.collect()
        assert np.isfinite(pred).all() and ((pred >= 0) & (pred <= 1)).all()
        self.cache[key] = pred
        return pred

    def blend(self, state, tag):
        assert abs(sum(state['weights'].values())-1) < 1e-12
        return sum(state['weights'][kind]*self.prediction(model, tag) for kind, model in state['models'].items())

    def scores(self, state, folds=(1, 2)):
        return [float(roc_auc_score(self.y.iloc[self.folds[f-1][1]], self.blend(state, f'fold_{f}'))) for f in folds]

    def complete(self, candidate, baseline, name):
        scores = []
        oof = np.full(len(self.y), np.nan)
        fold_ids = np.zeros(len(self.y), dtype=int)
        for f, (_, b) in enumerate(self.folds, 1):
            tag = f'fold_{f}'
            p, old = self.blend(candidate, tag), self.blend(baseline, tag)
            oof[b], fold_ids[b] = p, f
            scores.append(dict(fold=f, auc=float(roc_auc_score(self.y.iloc[b], p)),
                               baseline_auc=float(roc_auc_score(self.y.iloc[b], old))))
            print(f'{name} 完整复核：'+json.dumps(scores[-1]), flush=True)
            pd.DataFrame(scores).to_csv(OUT/f'{name}_cv_scores.csv', index=False)
        assert np.isfinite(oof).all()
        _, b = self.fresh
        p, old = self.blend(candidate, 'seed2027'), self.blend(baseline, 'seed2027')
        fresh = dict(seed=2027, selected_auc=float(roc_auc_score(self.y.iloc[b], p)),
                     baseline_auc=float(roc_auc_score(self.y.iloc[b], old)))
        cv = dict(folds=scores, mean_auc=float(np.mean([s['auc'] for s in scores])),
                  oof_auc=float(roc_auc_score(self.y, oof)),
                  mean_improvement=float(np.mean([s['auc']-s['baseline_auc'] for s in scores])))
        passed = cv['mean_improvement'] > 0 and fresh['selected_auc'] > fresh['baseline_auc']
        report = dict(cv=cv, fresh_split=fresh, promoted=bool(passed), baseline_version=baseline['version'])
        candidate = candidate | dict(cv=cv, fresh_split=fresh, source_report=f'outputs/v10_search/{name}_report.json')
        pd.DataFrame(dict(client_id=self.index, target=self.y.to_numpy(), fold=fold_ids, prediction=oof)).to_csv(
            OUT/f'{name}_oof.csv', index=False)
        save_json(OUT/f'{name}_report.json', report)
        save_json(OUT/f'{name}_candidate.json', candidate)
        print(name+' 复核完成：'+json.dumps(report, ensure_ascii=False), flush=True)
        return (candidate if passed else baseline), report
