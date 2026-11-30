# -*- coding: utf-8 -*-
"""核验已完成的本地实验，更新最佳本地候选和中文说明。不会生成提交文件。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from summary_prediction_cache import PredictionCache

BASE = Path(__file__).resolve().parent
PREDICTIONS = PredictionCache()


def read_json(path):
    return json.loads((BASE / path).read_text(encoding='utf-8'))


def online_score(row):
    value=row['public_auc']
    if row.get('public_auc_is_approximate'):
        return f"约{value:.{row.get('reported_decimal_places',4)}f}"
    return f"{value:.9f}"


def branch_weights(config):
    if 'models' in config:
        grouped = dict(lightgbm=0.0, catboost=0.0, xgboost=0.0)
        for key, weight in config['weights'].items():
            kind=config['models'][key]['kind']
            grouped.setdefault(kind,0.0)
            grouped[kind] += weight
        return grouped
    branch = config if 'lightgbm_parameters' in config else config['previous_config']
    cw = branch['catboost_weight'] if 'catboost_weight' in branch else branch['weights']['catboost']
    xw = config.get('xgboost_weight', config.get('weights', {}).get('xgboost', 0.0))
    return dict(lightgbm=(1-xw)*(1-cw), catboost=(1-xw)*cw, xgboost=xw)


def validated_v10(clients, y, splits, fresh_ids, folder='outputs/v10_search',
                  config_path='v10_candidate_config.json', label='第十轮：融合与模型/同期变化对照'):
    if not (BASE/folder/'selected_oof.csv').exists():
        return None
    config = read_json(config_path)
    report = read_json(folder+'/report.json')
    # 秩融合有相邻浮点分数；round_trip避免CSV读回时合并/拆分理论上的并列值。
    frame = pd.read_csv(BASE/folder/'selected_oof.csv', float_precision='round_trip').set_index('client_id')
    assert frame.index.is_unique and len(frame) == len(clients)
    frame = frame.loc[clients.index]
    assert np.array_equal(frame.target, y)

    def predict(tag, ids, fresh=False):
        result = np.zeros(len(ids))
        predictions, weights = [], []
        for kind, model in config['models'].items():
            path = BASE/model['fresh_folder' if fresh else 'folder']/f'{tag}.csv'
            pred = PREDICTIONS(path,clients,y,ids)
            if fresh and model.get('fresh_restore_float32'):
                pred = pred.astype('float32').astype('float64')
            result += config['weights'][kind]*pred
            predictions.append(pred)
            weights.append(config['weights'][kind])
        if 'blend_method' in config:
            from blend_methods_v12 import combine
            assert hashlib.sha256((BASE/'blend_methods_v12.py').read_bytes()).hexdigest() == config['blend_source_sha256']
            return combine(np.column_stack(predictions), weights, config['blend_method'])
        return result

    aucs = []
    for f, (_, b) in enumerate(splits, 1):
        assert (frame.iloc[b].fold == f).all()
        p = predict(f'fold_{f}', b)
        assert np.allclose(p, frame.iloc[b].prediction, atol=1e-12, rtol=0)
        aucs.append(float(roc_auc_score(y[b], frame.iloc[b].prediction)))
    p = frame.prediction.to_numpy()
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    mean, overall = float(np.mean(aucs)), float(roc_auc_score(y, p))
    assert abs(mean-report['cv']['mean_auc']) < 1e-12
    assert abs(overall-report['cv']['oof_auc']) < 1e-12
    fresh_auc = float(roc_auc_score(y[fresh_ids], predict('seed2027', fresh_ids, fresh=True)))
    assert abs(fresh_auc-report['fresh_split']['selected_auc']) < 1e-12
    inherited = any(key in report and not report[key] for key in
                    ['method_promoted','peer_promoted','target_peer_promoted','weight_promoted','xgb_peer_promoted'])
    eligible = report['cv']['mean_improvement'] > 0 and fresh_auc > report['fresh_split']['baseline_auc'] and not inherited
    return dict(label=label, config_path=config_path,
                folder=folder, config=config, report=report, mean_auc=mean, oof_auc=overall,
                fresh_auc=fresh_auc, eligible=eligible, inherited=inherited)


def main():
    clients = pd.read_csv(BASE / 'train/client_train.csv').set_index('client_id')
    y = clients.target.to_numpy()
    fold_ids = np.zeros(len(clients), dtype=int)
    splits = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(clients, y))
    for f, (_, b) in enumerate(splits, 1):
        fold_ids[b] = f

    candidates = []
    _, fresh_ids = train_test_split(np.arange(len(clients)), test_size=.2, stratify=y, random_state=2027)

    def read_component(folder, tag, ids, field='prediction'):
        saved = pd.read_csv(BASE / folder / f'{tag}.csv').set_index('client_id')
        assert saved.index.is_unique and len(saved) == len(ids)
        saved = saved.loc[clients.index[ids]]
        assert np.array_equal(saved.target.to_numpy(), y[ids])
        return saved[field].to_numpy()

    routes = [
        ('第六版：分布特征与新版双模型', 'v6_candidate_config.json', 'outputs/v6_iteration'),
        ('第七版：增加XGBoost融合', 'v7_candidate_config.json', 'outputs/xgboost_route'),
        ('第八版：电表编号特征', 'v8_candidate_config.json', 'outputs/meter_number_route'),
        ('第九版：新特征下的参数微调', 'v9_candidate_config.json', 'outputs/v9_refinement'),
    ]
    for label, config_path, folder in routes:
        if not (BASE / config_path).exists():
            continue
        config = read_json(config_path)
        report = read_json(folder + '/report.json')
        if 'cv' not in report:
            continue
        oof = pd.read_csv(BASE / folder / 'selected_oof.csv', float_precision='round_trip').set_index('client_id')
        assert oof.index.is_unique and len(oof) == len(clients)
        assert set(oof.index) == set(clients.index)
        oof = oof.loc[clients.index]
        assert np.array_equal(oof.target.to_numpy(), y)
        assert np.array_equal(oof.fold.to_numpy(), fold_ids)
        p = oof.prediction.to_numpy()
        assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        aucs = [float(roc_auc_score(y[b], p[b])) for _, b in splits]
        mean_auc = float(np.mean(aucs))
        overall = float(roc_auc_score(y, p))
        assert abs(mean_auc - report['cv']['mean_auc']) < 1e-12
        assert abs(overall - report['cv']['oof_auc']) < 1e-12
        assert np.allclose(aucs, [r['auc'] for r in report['cv']['folds']], rtol=0, atol=1e-12)
        fresh = report['fresh_split']
        weights = branch_weights(config)
        if config_path.startswith('v9_'):
            lp_folder = 'outputs/v9_refinement/' + config['selected_experiment']
            lp_field = 'lightgbm_prediction'
        elif config_path.startswith('v8_'):
            lp_folder, lp_field = 'outputs/meter_number_route', 'lightgbm_prediction'
        else:
            lp_folder, lp_field = 'outputs/v6_iteration/add_distributions', 'prediction'
        reconstructed = np.full(len(clients), np.nan)
        for f, (_, b) in enumerate(splits, 1):
            tag = f'fold_{f}'
            reconstructed[b] = weights['lightgbm']*read_component(lp_folder, tag, b, lp_field)
            reconstructed[b] += weights['catboost']*read_component('outputs/v6_iteration/catboost_v5', tag, b)
            if weights['xgboost'] > 0:
                xname = read_json('outputs/xgboost_route/report.json')['selected']['experiment']
                reconstructed[b] += weights['xgboost']*read_component('outputs/xgboost_route/' + xname, tag, b)
        assert np.allclose(reconstructed, p, rtol=0, atol=1e-8)
        fresh_lp_folder = lp_folder if config_path.startswith(('v8_', 'v9_')) else 'outputs/v6_iteration/fresh_selected_lgb'
        fresh_p = weights['lightgbm']*read_component(fresh_lp_folder, 'seed2027', fresh_ids, lp_field)
        fresh_p += weights['catboost']*read_component('outputs/v6_iteration/fresh_catboost_v5', 'seed2027', fresh_ids)
        if weights['xgboost'] > 0:
            fresh_p += weights['xgboost']*read_component('outputs/xgboost_route/' + xname, 'seed2027', fresh_ids)
        assert abs(float(roc_auc_score(y[fresh_ids], fresh_p)) - fresh['selected_auc']) < 1e-12
        # 后续版本需在五折平均及另一划分均超过其直接基准，才晋升为最佳。
        eligible = label.startswith('第六版') or (
            report['cv']['mean_improvement'] > 0
            and fresh['selected_auc'] > fresh['baseline_auc']
        )
        candidates.append(dict(label=label, config_path=config_path, folder=folder,
                               config=config, report=report, mean_auc=mean_auc,
                               oof_auc=overall, fresh_auc=fresh['selected_auc'], eligible=eligible))
    v10 = validated_v10(clients, y, splits, fresh_ids)
    if v10 is not None:
        candidates.append(v10)
    v11 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v11_search',
                         config_path='v11_candidate_config.json', label='第十一轮：消耗构成与训练种子融合')
    if v11 is not None:
        candidates.append(v11)
    v12 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v12_blend',
                         config_path='v12_candidate_config.json', label='第十二轮：融合方式对照')
    if v12 is not None:
        candidates.append(v12)
    v13 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v13_peer',
                         config_path='v13_candidate_config.json', label='第十三轮：无标签表计关联统计')
    if v13 is not None:
        candidates.append(v13)
    v14 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v14_target_peers',
                         config_path='v14_candidate_config.json', label='第十四轮：交叉拟合的关联标签统计')
    if v14 is not None:
        candidates.append(v14)
    v15 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v15_peer_weights',
                         config_path='v15_candidate_config.json', label='第十五轮：关联分支权重优化')
    if v15 is not None:
        candidates.append(v15)
    v16 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v16_xgb_peer',
                         config_path='v16_candidate_config.json', label='第十六轮：XGBoost关联特征对照')
    if v16 is not None:
        candidates.append(v16)
    v17 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v17_search',
                         config_path='v17_candidate_config.json', label='第十七轮：关联信息与模型参数优化')
    if v17 is not None:
        candidates.append(v17)
    v18 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v18_search',
                         config_path='v18_candidate_config.json', label='第十八轮：融合权重、时间特征迁移与训练轮数')
    if v18 is not None:
        candidates.append(v18)
    v19 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v19_search',
                         config_path='v19_candidate_config.json', label='第十九轮：训练随机性、正则化和CatBoost参数')
    if v19 is not None:
        candidates.append(v19)
    v20 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v20_search',
                         config_path='v20_candidate_config.json', label='第二十轮：无标签同类用量基准')
    if v20 is not None:
        candidates.append(v20)
    v21 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v21_search',
                         config_path='v21_candidate_config.json', label='第二十一轮：相邻账单读数衔接')
    if v21 is not None:
        candidates.append(v21)
    v22 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v22_search',
                         config_path='v22_candidate_config.json', label='第二十二轮：新模型融合比例完整复核')
    if v22 is not None:
        candidates.append(v22)
    v23 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v23_search',
                         config_path='v23_candidate_config.json', label='第二十三轮：CatBoost训练容量与分箱')
    if v23 is not None:
        candidates.append(v23)
    v24 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v24_search',
                         config_path='v24_candidate_config.json', label='第二十四轮：新增特征跨模型对照')
    if v24 is not None:
        candidates.append(v24)
    v25 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v25_search',
                         config_path='v25_candidate_config.json', label='第二十五轮：已完成分支的互补复核')
    if v25 is not None:
        candidates.append(v25)
    v26 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v26_search',
                         config_path='v26_candidate_config.json', label='第二十六轮：类别处理参数对照')
    if v26 is not None:
        candidates.append(v26)
    v27 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v27_search',
                         config_path='v27_candidate_config.json', label='第二十七轮：接近最优的细分组复核')
    if v27 is not None:
        candidates.append(v27)
    v28 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v28_search',
                         config_path='v28_candidate_config.json', label='第二十八轮：类别分支融合比例复核')
    if v28 is not None:
        candidates.append(v28)
    v29 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v29_search',
                         config_path='v29_candidate_config.json', label='第二十九轮：无标签多尺度异常特征')
    if v29 is not None:
        candidates.append(v29)
    v30 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v30_search',
                         config_path='v30_candidate_config.json', label='第三十轮：客户与表计多跳关系')
    if v30 is not None:
        candidates.append(v30)
    v31 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v31_search',
                         config_path='v31_candidate_config.json', label='第三十一轮：树复杂度与随机性复核')
    if v31 is not None:
        candidates.append(v31)
    v32 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v32_search',
                         config_path='v32_candidate_config.json', label='第三十二轮：账单月日解释对照')
    if v32 is not None:
        candidates.append(v32)
    v33 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v33_search',
                         config_path='v33_candidate_config.json', label='第三十三轮：开户与账单日期关系')
    if v33 is not None:
        candidates.append(v33)
    v34 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v34_search',
                         config_path='v34_candidate_config.json', label='第三十四轮：日期处理后树复杂度复核')
    if v34 is not None:
        candidates.append(v34)
    v35 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v35_search',
                         config_path='v35_candidate_config.json', label='第三十五轮：CatBoost训练上限对照')
    if v35 is not None:
        candidates.append(v35)
    v36 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v36_search',
                         config_path='v36_candidate_config.json', label='第三十六轮：标注账期与实际间隔')
    if v36 is not None:
        candidates.append(v36)
    v37 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v37_blend',
                         config_path='v37_candidate_config.json', label='第三十七轮：新特征后融合复核')
    if v37 is not None:
        candidates.append(v37)
    v38 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v38_search',
                         config_path='v38_candidate_config.json', label='第三十八轮：新特征后学习率与正则化')
    if v38 is not None:
        candidates.append(v38)
    v39 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v39_search',
                         config_path='v39_candidate_config.json', label='第三十九轮：开户日历字段及类别处理')
    if v39 is not None:
        candidates.append(v39)
    v40 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v40_search',
                         config_path='v40_candidate_config.json', label='第四十轮：新日期关联时间特征迁移')
    if v40 is not None:
        candidates.append(v40)
    v41 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v41_search',
                         config_path='v41_candidate_config.json', label='第四十一轮：客户生命周期归一化')
    if v41 is not None:
        candidates.append(v41)
    v42 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v42_search',
                         config_path='v42_candidate_config.json', label='第四十二轮：欺诈样本训练权重')
    if v42 is not None:
        candidates.append(v42)
    v43 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v43_search',
                         config_path='v43_candidate_config.json', label='第四十三轮：XGBoost参数复核')
    if v43 is not None:
        candidates.append(v43)
    v44 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v44_search',
                         config_path='v44_candidate_config.json', label='第四十四轮：关联时间特征迁移')
    if v44 is not None:
        candidates.append(v44)
    v45 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v45_search',
                         config_path='v45_candidate_config.json', label='第四十五轮：未展开权重候选补充复核')
    if v45 is not None:
        candidates.append(v45)
    v46 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v46_search',
                         config_path='v46_candidate_config.json', label='第四十六轮：正读数连续停滞')
    if v46 is not None:
        candidates.append(v46)
    v47 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v47_search',
                         config_path='v47_candidate_config.json', label='第四十七轮：账期间隔特征')
    if v47 is not None:
        candidates.append(v47)
    v48 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v48_search',
                         config_path='v48_candidate_config.json', label='第四十八轮：新特征后的缓存融合')
    if v48 is not None:
        candidates.append(v48)
    v49 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v49_search',
                         config_path='v49_candidate_config.json', label='第四十九轮：LightGBM学习率与正则化')
    if v49 is not None:
        candidates.append(v49)
    v50 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v50_search',
                         config_path='v50_candidate_config.json', label='第五十轮：账单与读数差对照')
    if v50 is not None:
        candidates.append(v50)
    v51 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v51_search',
                         config_path='v51_candidate_config.json', label='第五十一轮：新特征后的缓存融合')
    if v51 is not None:
        candidates.append(v51)
    v52 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v52_search',
                         config_path='v52_candidate_config.json', label='第五十二轮：LightGBM学习率与正则化')
    if v52 is not None:
        candidates.append(v52)
    v53 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v53_search',
                         config_path='v53_candidate_config.json', label='第五十三轮：旧日期分支缓存消融')
    if v53 is not None:
        candidates.append(v53)
    v54 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v54_search',
                         config_path='v54_candidate_config.json', label='第五十四轮：读数特征跨模型迁移')
    if v54 is not None:
        candidates.append(v54)
    v55 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v55_search',
                         config_path='v55_candidate_config.json', label='第五十五轮：新特征后的树复杂度')
    if v55 is not None:
        candidates.append(v55)
    v56 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v56_search',
                         config_path='v56_candidate_config.json', label='第五十六轮：CatBoost深度与正则化')
    if v56 is not None:
        candidates.append(v56)
    v57 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v57_search',
                         config_path='v57_candidate_config.json', label='第五十七轮：CatBoost训练上限')
    if v57 is not None:
        candidates.append(v57)
    v58 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v58_search',
                         config_path='v58_candidate_config.json', label='第五十八轮：新特征后的采样比例')
    if v58 is not None:
        candidates.append(v58)
    v59 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v59_search',
                         config_path='v59_candidate_config.json', label='第五十九轮：开户日历与类别处理')
    if v59 is not None:
        candidates.append(v59)
    v60 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v60_search',
                         config_path='v60_candidate_config.json', label='第六十轮：固定训练种子互补性')
    if v60 is not None:
        candidates.append(v60)
    v61 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v61_search',
                         config_path='v61_candidate_config.json', label='第六十一轮：已接受特征的单模型合并')
    if v61 is not None:
        candidates.append(v61)
    v62 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v62_search',
                         config_path='v62_candidate_config.json', label='第六十二轮：CatBoost深度与正则化')
    if v62 is not None:
        candidates.append(v62)
    v63 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v63_search',
                         config_path='v63_candidate_config.json', label='第六十三轮：CatBoost训练上限')
    if v63 is not None:
        candidates.append(v63)
    v64 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v64_search',
                         config_path='v64_candidate_config.json', label='第六十四轮：新特征后的采样比例')
    if v64 is not None:
        candidates.append(v64)
    v65 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v65_search',
                         config_path='v65_candidate_config.json', label='第六十五轮：开户日历与类别处理')
    if v65 is not None:
        candidates.append(v65)
    v66 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v66_search',
                         config_path='v66_candidate_config.json', label='第六十六轮：固定训练种子互补性')
    if v66 is not None:
        candidates.append(v66)
    v67 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v67_search',
                         config_path='v67_candidate_config.json', label='第六十七轮：按类别采样')
    if v67 is not None:
        candidates.append(v67)
    v68 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v68_search',
                         config_path='v68_candidate_config.json', label='第六十八轮：特征合并范围消融')
    if v68 is not None:
        candidates.append(v68)
    v69 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v69_search',
                         config_path='v69_candidate_config.json', label='第六十九轮：新模型后的整体融合')
    if v69 is not None:
        candidates.append(v69)
    v70 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v70_search',
                         config_path='v70_candidate_config.json', label='第七十轮：CatBoost树生长策略')
    if v70 is not None:
        candidates.append(v70)
    v71 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v71_search',
                         config_path='v71_candidate_config.json', label='第七十一轮：新树结构后的融合复核')
    if v71 is not None:
        candidates.append(v71)
    v72 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v72_search',
                         config_path='v72_candidate_config.json', label='第七十二轮：近期分支占比')
    if v72 is not None:
        candidates.append(v72)
    v73 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v73_search',
                         config_path='v73_candidate_config.json', label='第七十三轮：类别编码阈值')
    if v73 is not None:
        candidates.append(v73)
    v74 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v74_search',
                         config_path='v74_candidate_config.json', label='第七十四轮：已完成分支互补性复查')
    if v74 is not None:
        candidates.append(v74)
    v75 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v75_search',
                         config_path='v75_candidate_config.json', label='第七十五轮：Depthwise补充复核')
    if v75 is not None:
        candidates.append(v75)
    v76 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v76_search',
                         config_path='v76_candidate_config.json', label='第七十六轮：非对称树特征迁移')
    if v76 is not None:
        candidates.append(v76)
    v77 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v77_search',
                         config_path='v77_candidate_config.json', label='第七十七轮：抽样排序目标融合')
    if v77 is not None:
        candidates.append(v77)
    v78 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v78_search',
                         config_path='v78_candidate_config.json', label='第七十八轮：对称CatBoost特征迁移')
    if v78 is not None:
        candidates.append(v78)
    v79 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v79_search',
                         config_path='v79_candidate_config.json', label='第七十九轮：排序模型学习率')
    if v79 is not None:
        candidates.append(v79)
    v80 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v80_search',
                         config_path='v80_candidate_config.json', label='第八十轮：排序模型复杂度与正则')
    if v80 is not None:
        candidates.append(v80)
    v81 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v81_search',
                         config_path='v81_candidate_config.json', label='第八十一轮：补齐暂缓的Depthwise验证')
    if v81 is not None:
        candidates.append(v81)
    v82 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v82_search',
                         config_path='v82_candidate_config.json', label='第八十二轮：非对称CatBoost特征迁移')
    if v82 is not None:
        candidates.append(v82)
    v83 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v83_search',
                         config_path='v83_candidate_config.json', label='第八十三轮：XGBoost特征迁移')
    if v83 is not None:
        candidates.append(v83)
    v84 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v84_search',
                         config_path='v84_candidate_config.json', label='第八十四轮：随机森林互补性')
    if v84 is not None:
        candidates.append(v84)
    v85 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v85_search',
                         config_path='v85_candidate_config.json', label='第八十五轮：补齐类别编码32候选')
    if v85 is not None:
        candidates.append(v85)
    v86 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v86_search',
                         config_path='v86_candidate_config.json', label='第八十六轮：地区账龄同类用量特征')
    if v86 is not None:
        candidates.append(v86)
    v87 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v87_search',
                         config_path='v87_candidate_config.json', label='第八十七轮：既有模型融合复核')
    if v87 is not None:
        candidates.append(v87)
    v88 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v88_search',
                         config_path='v88_candidate_config.json', label='第八十八轮：局部持续用量下降特征')
    if v88 is not None:
        candidates.append(v88)
    v89 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v89_search',
                         config_path='v89_candidate_config.json', label='第八十九轮：账单级模型融合')
    if v89 is not None:
        candidates.append(v89)
    v90 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v90_search',
                         config_path='v90_candidate_config.json', label='第九十轮：客户分组目标融合')
    if v90 is not None:
        candidates.append(v90)
    v91 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v91_search',
                         config_path='v91_candidate_config.json', label='第九十一轮：分组权重细查')
    if v91 is not None:
        candidates.append(v91)
    v92 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v92_search',
                         config_path='v92_candidate_config.json', label='第九十二轮：账单事件抽样')
    if v92 is not None:
        candidates.append(v92)
    v93 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v93_search',
                         config_path='v93_candidate_config.json', label='第九十三轮：账单客户历史上下文')
    if v93 is not None:
        candidates.append(v93)
    v94 = validated_v10(clients, y, splits, fresh_ids, folder='outputs/v94_search',
                         config_path='v94_candidate_config.json', label='第九十四轮：事件与历史分支联合权重')
    if v94 is not None:
        candidates.append(v94)
    for number,label in [(95,'事件账单与客户历史联合输入'),(96,'联合输入树复杂度'),(97,'客户汇总温度'),(98,'同表计相邻账单变化'),(99,'相邻账单与温度联合训练'),(100,'小树延长训练'),(101,'三五张账单窗口'),(102,'长窗口汇总接入主力模型'),(103,'电气分层聚合'),(104,'扩展直接账单覆盖'),(105,'客户账单排序损失'),(106,'长窗口汇总迁移CatBoost'),(107,'账单训练上限1500'),(108,'账单训练上限2200'),(109,'账单31叶'),(110,'账单127叶'),(111,'账单叶子1000'),(112,'账单叶子2000'),(113,'账单L2正则20'),(114,'账单L2正则40'),(115,'窗口特征转入XGBoost'),(116,'连续异常账单片段'),(117,'排序目标步长0.08'),(118,'账单叶子3000'),(119,'账单叶子4000'),(120,'叶子2000与L2正则40'),(121,'每类能源24条账单'),(122,'每类能源32条账单'),(123,'实际6/12个月窗口'),(124,'节点特征采样0.8'),(125,'账单随机切分'),(126,'账单分箱64'),(127,'账单分箱255'),(128,'24/32账单分支融合'),(129,'32条分支训练上限1500'),(130,'32条分支训练上限2200'),(131,'账单汇总温度0.25'),(132,'账单汇总温度0.35'),(133,'32条分支31叶'),(134,'32条分支127叶'),(135,'32条分支叶子样本1000'),(136,'32条分支叶子样本2000'),(141,'温度0.35近门槛复查'),(142,'保留正样本并减少负样本采样'),(144,'账单模型分阶段重加权'),(148,'账单周期展开月度形态特征'),(156,'逐张账单季节对照'),(154,'月度特征迁移到CatBoost'),(157,'账单级注意力模型'),(159,'神经表征交给树模型'),(160, '神经表征缓存调权'),(161, '神经表征树复杂度'),(162, '神经网络低学习率微调'),(163, '神经特征紧凑树'),(165, '神经网络排序损失'),(166, '神经分支与表征树缓存调权')]:
        result=validated_v10(clients,y,splits,fresh_ids,folder=f'outputs/v{number}_search',
                             config_path=f'v{number}_candidate_config.json',label=f'第{number}轮：{label}')
        if result is not None:
            candidates.append(result)
    assert candidates
    best = max((r for r in candidates if r['eligible']), key=lambda r: r['mean_auc'])
    actual_weights = branch_weights(best['config'])
    if 'models' in best['config']:
        light_keys=[key for key,m in best['config']['models'].items() if m['kind']=='lightgbm' and best['config']['weights'][key]>0]
        main_light=max(light_keys,key=lambda k:(best['config']['weights'][k],len(best['config']['models'][k]['columns'])))
        lp = best['config']['models'][main_light]['parameters']
    else:
        main_light='lightgbm'
        branch = best['config'] if 'lightgbm_parameters' in best['config'] else best['config']['previous_config']
        lp = branch['lightgbm_parameters']
    promoted = dict(best['config'])
    promoted.update(status='five_fold_and_alternative_split_checked',
                    source_candidate=best['config_path'], source_report=best['folder'] + '/report.json',
                    cv_mean_auc=best['mean_auc'], cv_oof_auc=best['oof_auc'],
                    note='最佳本地候选；CV参与选择，另一划分仍为同批历史客户，均不保证线上成绩。已提交版本保持原样。')
    (BASE / 'best_cv_config.json').write_text(json.dumps(promoted, ensure_ascii=False, indent=2), encoding='utf-8')

    online = read_json('online_results.json')
    for row in online:
        assert hashlib.sha256((BASE / row['file']).read_bytes()).hexdigest() == row['sha256']
    confirmed_online=max(online,key=lambda row:row['public_auc'])
    lines = [
        '# 当前最佳本地候选与实验记录', '',
        f"当前保留 **{best['label']}**，五折平均 AUC **{best['mean_auc']:.9f}**；另一划分 AUC **{best['fresh_auc']:.9f}**。", '',
        '`best_cv_config.json` 保存当前最佳本地候选。`best_auc_config.json` 仍保存此前已提交的第四版，原提交文件未改动。', '',
        f"已记录线上最高 AUC 为 **{online_score(confirmed_online)}**，对应 `{confirmed_online['version']}`；文件为 `{confirmed_online['file']}`。历史版本始终保留。", '',
        f"当前实际融合比例：LightGBM {actual_weights['lightgbm']:.2%}、CatBoost {actual_weights['catboost']:.2%}、XGBoost {actual_weights['xgboost']:.2%}、注意力模型 {actual_weights.get('torch_attention',0.):.2%}。", '',
        '| 方案 | 五折平均 AUC | seed=2027 划分 AUC | 状态 |',
        '|---|---:|---:|---|',
        '| 已提交第四版（本地验证） | 0.898244794 | — | 保留原文件 |',
        '| 第五版 LightGBM | 0.901456898 | 0.903375984 | 历史基准 |',
    ]
    for row in candidates:
        state = '当前最佳本地候选' if row is best else ('沿用上一轮，本项未纳入' if row.get('inherited') else ('通过两项复核' if row['eligible'] else '未晋升，保留实验记录'))
        lines.append(f"| {row['label']} | {row['mean_auc']:.9f} | {row['fresh_auc']:.9f} | {state} |")
    if 'models' in best['config']:
        lines += ['', '## 当前模型分支', '', '| 分支 | 特征数 | 总权重 |', '|---|---:|---:|']
        for key,model in best['config']['models'].items():
            weight=best['config']['weights'][key]
            if weight>0:
                lines.append(f'| {key} | {len(model["columns"])} | {weight:.4%} |')
        lines += ['', '融合计算方式：'+best['config'].get('blend_method','probability')+'。rank 使用模型预测百分位进行融合，输出是排序分数。']
    lines += ['', f'## 主要 LightGBM 分支参数（{main_light}）', '',
              '| 参数 | 保留值 |', '|---|---:|']
    for key in ['learning_rate', 'num_leaves', 'min_child_samples', 'colsample_bytree',
                'subsample', 'subsample_freq', 'reg_alpha', 'reg_lambda', 'random_state']:
        lines.append(f'| {key} | {lp.get(key, 0)} |')
    lines += ['', '训练轮数通过每折早停单独选择，未用验证折训练模型。CatBoost、XGBoost 的完整参数和特征顺序保存在候选配置中。',
              '', '## 本轮尝试', '',
              '- 更新 CatBoost 的特征和人工参数：单模型不如 LightGBM，融合后有收益。',
              '- LightGBM 叶子数、叶节点样本数和正则化对照：保留 63 个叶子、每叶最少 200 个样本的组合。',
              '- 表计代码/费率切换特征：前两折无收益，未扩大训练。',
              '- 消耗分位数、分布比例和连续零用量特征：有收益，纳入第六版。',
              '- XGBoost：人工比较深度 4 与 6，前两折选定深度及融合比例，再补全五折和另一划分。']
    meter_report = BASE / 'outputs/meter_number_route/report.json'
    if meter_report.exists():
        mr = read_json('outputs/meter_number_route/report.json')
        lines.append(f"- 电表编号数值、位数与前缀：前两折平均变化 {mr['screening_mean_improvement']:+.9f}；" +
                     ('已完成五折和另一划分复核。' if 'cv' in mr else '未达到扩大训练的门槛，未纳入最佳方案。'))
    if (BASE / 'outputs/v9_refinement/report.json').exists():
        pr = read_json('outputs/v9_refinement/report.json')
        lines.append(f"- 新特征下比较行采样 0.7 / 1.0、L1 正则化 1、127 个叶子：前两折最佳为 {pr['selected']['experiment']}，平均变化 {pr['selected']['mean_improvement']:+.9f}；" +
                     ('已完成五折和另一划分复核。' if 'cv' in pr else '未达到扩大训练的门槛，保留原参数。'))
        names = dict(row_sample70='行采样 0.7', row_sample100='行采样 1.0', l1_one='L1 正则化 1', leaves127='127 个叶子')
        screening = pd.DataFrame(pr['screening']).groupby('experiment')[['auc', 'baseline_auc']].mean()
        lines += ['', '以上四组仅前两折的对照如下，不能直接与五折平均混比：', '',
                  '| 参数方向 | 两折平均 AUC | 相对同两折基准 |', '|---|---:|---:|']
        for name, row in screening.iterrows():
            lines.append(f"| {names[name]} | {row.auc:.9f} | {row.auc-row.baseline_auc:+.9f} |")
    if v10 is not None:
        lines += ['', '第十轮四个方向的详细对照见 [第十轮验证说明.md](第十轮验证说明.md)。各版本已确认的线上成绩见后文，未提交候选只有本地验证结果。']
    if v11 is not None:
        lines += ['', '后续消耗构成和训练种子融合对照见 [第十一轮验证说明.md](第十一轮验证说明.md)。']
    if v12 is not None:
        lines += ['', '概率、秩、几何平均与logit融合对照见 [第十二轮验证说明.md](第十二轮验证说明.md)。']
    if v13 is not None:
        lines += ['', '无标签表计关联统计见 [第十三轮验证说明.md](第十三轮验证说明.md)。']
    if v14 is not None:
        lines += ['', '训练折内交叉拟合的关联标签统计见 [第十四轮验证说明.md](第十四轮验证说明.md)。']
    if v15 is not None:
        lines += ['', '关联分支权重优化见 [第十五轮验证说明.md](第十五轮验证说明.md)。']
    if v16 is not None:
        lines += ['', 'XGBoost关联统计特征对照见 [第十六轮验证说明.md](第十六轮验证说明.md)。']
    if v17 is not None:
        lines += ['', '进一步的关联信息、分割精度与模型参数对照见 [第十七轮验证说明.md](第十七轮验证说明.md)。']
    if v18 is not None:
        lines += ['', '融合比例、有效时间特征跨模型迁移和CatBoost训练轮数对照见 [第十八轮验证说明.md](第十八轮验证说明.md)。']
    if v19 is not None:
        lines += ['', '随机种子、LightGBM正则化与CatBoost参数对照见 [第十九轮验证说明.md](第十九轮验证说明.md)。']
    if v20 is not None:
        lines += ['', '不读取标签且排除客户自身的同类用量基准见 [第二十轮验证说明.md](第二十轮验证说明.md)。']
    if v21 is not None:
        lines += ['', '同客户同表计的相邻账单读数衔接见 [第二十一轮验证说明.md](第二十一轮验证说明.md)。']
    if v22 is not None:
        lines += ['', '新模型加入后的家族与分支权重复核见 [第二十二轮验证说明.md](第二十二轮验证说明.md)。']
    if v23 is not None:
        lines += ['', '较强正则化下的CatBoost训练容量与分箱对照见 [第二十三轮验证说明.md](第二十三轮验证说明.md)。']
    if v24 is not None:
        lines += ['', '新增同类用量与抄表特征的CatBoost和XGBoost对照见 [第二十四轮验证说明.md](第二十四轮验证说明.md)。']
    if v25 is not None:
        lines += ['', '已完成分支的小比例互补复核见 [第二十五轮验证说明.md](第二十五轮验证说明.md)。']
    if v26 is not None:
        lines += ['', '类别分割、类别正则化及CatBoost类别处理对照见 [第二十六轮验证说明.md](第二十六轮验证说明.md)。']
    if v27 is not None:
        lines += ['', '初筛接近并列的细分组方案补充复核见 [第二十七轮验证说明.md](第二十七轮验证说明.md)。']
    if v28 is not None:
        lines += ['', '类别分支完整预测的融合比例复核见 [第二十八轮验证说明.md](第二十八轮验证说明.md)。']
    if v29 is not None:
        lines += ['', '无标签多尺度异常特征的跨模型复核见 [第二十九轮验证说明.md](第二十九轮验证说明.md)。']
    if v30 is not None:
        lines += ['', '客户与表计多跳图统计的跨模型复核见 [第三十轮验证说明.md](第三十轮验证说明.md)。']
    if v31 is not None:
        lines += ['', '新特征下树复杂度、随机性及完整预测配比复核见 [第三十一轮验证说明.md](第三十一轮验证说明.md)。']
    if v32 is not None:
        lines += ['', '账单月日解释及重建时序特征的跨模型验证见 [第三十二轮验证说明.md](第三十二轮验证说明.md)。']
    if v33 is not None:
        lines += ['', '开户与账单日期关系验证见 [第三十三轮验证说明.md](第三十三轮验证说明.md)。']
    if v34 is not None:
        lines += ['', '日期处理后树复杂度复核见 [第三十四轮验证说明.md](第三十四轮验证说明.md)。']
    if v35 is not None:
        lines += ['', 'CatBoost训练上限对照见 [第三十五轮验证说明.md](第三十五轮验证说明.md)。']
    if v36 is not None:
        lines += ['', '标注账期与实际间隔对照见 [第三十六轮验证说明.md](第三十六轮验证说明.md)。']
    if v37 is not None:
        lines += ['', '新特征后融合方式及家族权重复核见 [第三十七轮验证说明.md](第三十七轮验证说明.md)。']
    if v38 is not None:
        lines += ['', '新特征后的学习率与正则化对照见 [第三十八轮验证说明.md](第三十八轮验证说明.md)。']
    if v39 is not None:
        lines += ['', '开户日历字段与类别处理对照见 [第三十九轮验证说明.md](第三十九轮验证说明.md)。']
    if v40 is not None:
        lines += ['', '新日期关联时间特征的跨模型迁移见 [第四十轮验证说明.md](第四十轮验证说明.md)。']
    if v41 is not None:
        lines += ['', '客户生命周期归一化见 [第四十一轮验证说明.md](第四十一轮验证说明.md)。']
    if v42 is not None:
        lines += ['', '欺诈样本训练权重见 [第四十二轮验证说明.md](第四十二轮验证说明.md)。']
    if v43 is not None:
        lines += ['', 'XGBoost参数复核见 [第四十三轮验证说明.md](第四十三轮验证说明.md)。']
    if v44 is not None:
        lines += ['', '关联时间特征迁移见 [第四十四轮验证说明.md](第四十四轮验证说明.md)。']
    if v45 is not None:
        lines += ['', '未展开权重候选的补充复核见 [第四十五轮验证说明.md](第四十五轮验证说明.md)。']
    if v46 is not None:
        lines += ['', '正读数连续停滞见 [第四十六轮验证说明.md](第四十六轮验证说明.md)。']
    if v47 is not None:
        lines += ['', '账期间隔特征见 [第四十七轮验证说明.md](第四十七轮验证说明.md)。']
    if v48 is not None:
        lines += ['', '新特征后的缓存融合见 [第四十八轮验证说明.md](第四十八轮验证说明.md)。']
    if v49 is not None:
        lines += ['', 'LightGBM学习率与正则化见 [第四十九轮验证说明.md](第四十九轮验证说明.md)。']
    if v50 is not None:
        lines += ['', '账单与读数差对照见 [第五十轮验证说明.md](第五十轮验证说明.md)。']
    if v51 is not None:
        lines += ['', '新特征后的缓存融合见 [第五十一轮验证说明.md](第五十一轮验证说明.md)。']
    if v52 is not None:
        lines += ['', 'LightGBM学习率与正则化见 [第五十二轮验证说明.md](第五十二轮验证说明.md)。']
    if v53 is not None:
        lines += ['', '旧日期分支缓存消融见 [第五十三轮验证说明.md](第五十三轮验证说明.md)。']
    if v54 is not None:
        lines += ['', '读数特征跨模型迁移见 [第五十四轮验证说明.md](第五十四轮验证说明.md)。']
    if v55 is not None:
        lines += ['', '新特征后的树复杂度见 [第五十五轮验证说明.md](第五十五轮验证说明.md)。']
    if v56 is not None:
        lines += ['', 'CatBoost深度与正则化见 [第五十六轮验证说明.md](第五十六轮验证说明.md)。']
    if v57 is not None:
        lines += ['', 'CatBoost训练上限见 [第五十七轮验证说明.md](第五十七轮验证说明.md)。']
    if v58 is not None:
        lines += ['', '新特征后的采样比例见 [第五十八轮验证说明.md](第五十八轮验证说明.md)。']
    if v59 is not None:
        lines += ['', '开户日历与类别处理见 [第五十九轮验证说明.md](第五十九轮验证说明.md)。']
    if v60 is not None:
        lines += ['', '固定训练种子对照见 [第六十轮验证说明.md](第六十轮验证说明.md)。']
    if v61 is not None:
        lines += ['', '已接受特征的单模型合并见 [第六十一轮验证说明.md](第六十一轮验证说明.md)。']
    if v62 is not None:
        lines += ['', 'CatBoost深度与正则化见 [第六十二轮验证说明.md](第六十二轮验证说明.md)。']
    if v63 is not None:
        lines += ['', 'CatBoost训练上限见 [第六十三轮验证说明.md](第六十三轮验证说明.md)。']
    if v64 is not None:
        lines += ['', '新特征后的采样比例见 [第六十四轮验证说明.md](第六十四轮验证说明.md)。']
    if v65 is not None:
        lines += ['', '开户日历与类别处理见 [第六十五轮验证说明.md](第六十五轮验证说明.md)。']
    if v66 is not None:
        lines += ['', '固定训练种子互补性见 [第六十六轮验证说明.md](第六十六轮验证说明.md)。']
    if v67 is not None:
        lines += ['', '类别采样对照见 [第六十七轮验证说明.md](第六十七轮验证说明.md)。']
    if v68 is not None:
        lines += ['', '特征合并范围消融见 [第六十八轮验证说明.md](第六十八轮验证说明.md)。']
    if v69 is not None:
        lines += ['', '整体融合复核见 [第六十九轮验证说明.md](第六十九轮验证说明.md)。']
    if v70 is not None:
        lines += ['', 'CatBoost树生长策略见 [第七十轮验证说明.md](第七十轮验证说明.md)。']
    if v71 is not None:
        lines += ['', '新树结构后的融合复核见 [第七十一轮验证说明.md](第七十一轮验证说明.md)。']
    if v72 is not None:
        lines += ['', '近期分支占比见 [第七十二轮验证说明.md](第七十二轮验证说明.md)。']
    if v73 is not None:
        lines += ['', '类别编码阈值见 [第七十三轮验证说明.md](第七十三轮验证说明.md)。']
    if v74 is not None:
        lines += ['', '已完成分支互补性复查见 [第七十四轮验证说明.md](第七十四轮验证说明.md)。']
    if v75 is not None:
        lines += ['', '另一树结构补充复核见 [第七十五轮验证说明.md](第七十五轮验证说明.md)。']
    if v76 is not None:
        lines += ['', '非对称树特征迁移见 [第七十六轮验证说明.md](第七十六轮验证说明.md)。']
    if v77 is not None:
        lines += ['', '排序目标融合见 [第七十七轮验证说明.md](第七十七轮验证说明.md)。']
    if v78 is not None:
        lines += ['', '对称CatBoost特征迁移见 [第七十八轮验证说明.md](第七十八轮验证说明.md)。']
    if v79 is not None:
        lines += ['', '排序模型学习率比较见 [第七十九轮验证说明.md](第七十九轮验证说明.md)。']
    if v80 is not None:
        lines += ['', '排序模型复杂度与正则比较见 [第八十轮验证说明.md](第八十轮验证说明.md)。']
    if v81 is not None:
        lines += ['', '暂缓Depthwise验证的补齐见 [第八十一轮验证说明.md](第八十一轮验证说明.md)。']
    if v82 is not None:
        lines += ['', '非对称CatBoost特征迁移见 [第八十二轮验证说明.md](第八十二轮验证说明.md)。']
    if v83 is not None:
        lines += ['', 'XGBoost特征迁移见 [第八十三轮验证说明.md](第八十三轮验证说明.md)。']
    if v84 is not None:
        lines += ['', '随机森林互补性见 [第八十四轮验证说明.md](第八十四轮验证说明.md)。']
    if v85 is not None:
        lines += ['', '类别编码32补充验证见 [第八十五轮验证说明.md](第八十五轮验证说明.md)。']
    if v86 is not None:
        lines += ['', '地区账龄同类用量特征见 [第八十六轮验证说明.md](第八十六轮验证说明.md)。']
    if v87 is not None:
        lines += ['', '既有模型融合复核见 [第八十七轮验证说明.md](第八十七轮验证说明.md)。']
    if v88 is not None:
        lines += ['', '局部持续用量下降特征见 [第八十八轮验证说明.md](第八十八轮验证说明.md)。']
    if v89 is not None:
        lines += ['', '账单级模型融合见 [第八十九轮验证说明.md](第八十九轮验证说明.md)。']
    if v90 is not None:
        lines += ['', '客户分组目标融合见 [第九十轮验证说明.md](第九十轮验证说明.md)。']
    if v91 is not None:
        lines += ['', '分组权重细查见 [第九十一轮验证说明.md](第九十一轮验证说明.md)。']
    if v92 is not None:
        lines += ['', '账单事件抽样见 [第九十二轮验证说明.md](第九十二轮验证说明.md)。']
    if v93 is not None:
        lines += ['', '账单客户历史上下文见 [第九十三轮验证说明.md](第九十三轮验证说明.md)。']
    if v94 is not None:
        lines += ['', '事件与历史分支联合权重见 [第九十四轮验证说明.md](第九十四轮验证说明.md)。']
    for number in [95, 96, 97, 98, 99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115, 116, 117, 118, 119, 120, 121, 122, 123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 134, 135, 136, 137, 138, 139, 140, 141, 142, 143, 144, 145, 146, 147, 148, 149, 150, 151, 152, 153, 154, 155, 156, 157, 158, 159, 160, 161, 162, 163, 164, 165, 166]:
        if (BASE/f'第{number}轮验证说明.md').exists():
            lines += ['',f'后续分组优化见 [第{number}轮验证说明.md](第{number}轮验证说明.md)。']
    lines += ['', '## 验证口径与复现', '',
              '- 同一客户只出现在一个验证折；五折均按客户分层，种子为 42。模型输入不含客户 ID。',
              '- 五折平均是每折 AUC 的平均；整体折外 AUC 将全部折外预测合并计算，两者分别记录。',
              '- 两折用于筛选，五折仍参与了模型选择；seed=2027 是同一批历史客户的另一划分，不是独立新测试集。',
              '- 已记录的线上成绩：' + '；'.join(f"{r['version'].split('_')[0]} 为 {online_score(r)}" for r in online) + '。本地 AUC 与线上成绩分别记录。',
              '- 本地实验与文件生成不会自动向比赛网站上传文件。', '',
              '按顺序在 Spyder 运行 `iterate_v6.py`、`test_xgboost_route.py`、`test_meter_number_route.py`、`refine_v9.py`。已有结果会被复用；修改数据、特征或参数后应使用新的输出目录并重建缓存。', '',
              '实验需要 pandas、numpy、scikit-learn、LightGBM、CatBoost、XGBoost。新环境建议 Python 3.11，安装命令：', '',
              '```powershell',
              'python -m pip install pandas numpy scikit-learn lightgbm catboost xgboost',
              '```', '',
              '各分折预测、参数、训练轮数和报告保存在 `outputs/v6_iteration/`、`outputs/xgboost_route/`、`outputs/meter_number_route/`、`outputs/v9_refinement/`。', '']
    if (BASE / 'outputs/submission_v7/submission_metadata.json').exists():
        prepared = read_json('outputs/submission_v7/submission_metadata.json')
        prepared_csv = BASE / 'outputs/submission_v7/submission_v7.csv'
        assert hashlib.sha256(prepared_csv.read_bytes()).hexdigest() == prepared['sha256']
        lines += ['## 已生成的第七版提交文件', '',
                  f'[submission_v7.csv]({prepared_csv.as_posix()})，包含 {prepared["test_clients"]:,} 位测试客户；列名为 `client_id,target`。', '',
                  f'原生成脚本为 `make_submission_v7.py`。最终模型使用全部训练客户，训练轮数取五折最佳轮数中位数：{prepared["full_train_rounds"]}。该脚本带有当时最佳配置的检查；最佳本地指针更新后，直接使用已保存的第七版CSV和模型即可。', '',
                  '本地验证 AUC 是对应方案的验证结果；此提交文件的线上成绩需以网站评分为准。', '']
    if (BASE/'latest_submission.json').exists():
        latest=read_json('latest_submission.json')
        if latest.get('status')=='prepared_locally' and latest['file']!='outputs/submission_v7/submission_v7.csv':
            csv_path=BASE/latest['file']
            prepared=read_json(csv_path.parent/'submission_metadata.json')
            assert hashlib.sha256(csv_path.read_bytes()).hexdigest()==latest['sha256']==prepared['sha256']
            lines += ['## 最新候选提交文件','',f'[{csv_path.name}]({csv_path.as_posix()})，{prepared["test_clients"]:,} 行，已另存，未自动上传。','',
                      f'对应本地五折平均 AUC {prepared["source_cv_mean_auc"]:.9f}，另一历史划分 {prepared["source_alternative_split_auc"]:.9f}。源配置：`{prepared["source_candidate"]}`。','',
                      '原第七版保留；已确认的线上最好成绩仍以 `online_results.json` 的记录为准。生成器为 `make_submission_best.py`。','']
    (BASE / '当前最佳方案说明.md').write_text('\n'.join(lines), encoding='utf-8')
    verification = dict(best_candidate=best['config_path'], mean_auc=best['mean_auc'],
                        oof_auc=best['oof_auc'], fresh_split_auc=best['fresh_auc'],
                        oof_clients=len(clients), unique_ids=True, labels_and_folds_checked=True,
                        ensemble_components_reconstructed=True, fresh_split_auc_recomputed=True,
                        probability_range_checked=True, submission_hashes_unchanged=True,
                        online_submission_count_recorded=len(online))
    (BASE / 'outputs/local_search_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    print(json.dumps(verification, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
