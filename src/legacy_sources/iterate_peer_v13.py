# -*- coding: utf-8 -*-
"""对提供的无标签表计关联统计做一次受控验证，不读取额外数据或提交。"""
import hashlib
import json
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import v10_search_common as shared
from v10_search_common import BASE, Experiment, read_json, save_json, base_state
from blend_methods_v12 import combine

OUT = BASE/'outputs/v13_peer'


class PeerExperiment(Experiment):
    def blend(self, state, tag):
        keys = list(state['models'])
        matrix = np.column_stack([self.prediction(state['models'][key], tag) for key in keys])
        return combine(matrix, [state['weights'][key] for key in keys], state.get('blend_method', 'probability'))


def main():
    shared.OUT = OUT
    ctx = PeerExperiment()
    original = read_json('v12_candidate_config.json')
    from meter_peer_features_v13 import additions
    peer = additions()
    X = ctx.load_features()
    if any('_v10_time_' in c for m in original['models'].values() for c in m['columns']):
        from energy_time_features_v10 import additions
        X = X.join(additions(), validate='one_to_one')
    if any('_v11_composition_' in c for m in original['models'].values() for c in m['columns']):
        from composition_features_v11 import additions
        X = X.join(additions(), validate='one_to_one')
    ctx.X = X.join(peer, validate='one_to_one')
    assert ctx.X.index.equals(ctx.index) and len(ctx.X)==135493
    candidate = json.loads(json.dumps(original))
    model = ctx.new_model(original, 'lightgbm', 'peer_lgb',
                         columns=original['models']['lightgbm']['columns']+peer.columns.tolist())['models']['lightgbm']
    model.update(folder='outputs/v13_peer/peer_lgb', fresh_folder='outputs/v13_peer/peer_lgb',
                 peer_feature_signature=read_json('outputs/v13_peer/feature_manifest.json'))
    candidate['models']['lightgbm_peer'] = model
    total = sum(w for key,w in original['weights'].items() if original['models'][key]['kind']=='lightgbm')
    for key in original['weights']:
        if original['models'][key]['kind']=='lightgbm':
            candidate['weights'][key] *= .5
    candidate['weights']['lightgbm_peer'] = total*.5
    candidate['version'] = 'v13_peer_trial'
    scores, old = ctx.scores(candidate), ctx.scores(original)
    improvement = float(np.mean(scores)-np.mean(old))
    report = dict(screening_auc=scores, baseline_screening_auc=old, screening_improvement=improvement,
                  peer_promoted=False, baseline_candidate='v12_candidate_config.json')
    print('表计关联两折对照：'+json.dumps(report), flush=True)
    if improvement > .0001 or (improvement > 0 and all(a>b for a,b in zip(scores,old))):
        retained, full = ctx.complete(candidate, original, 'peer')
        report.update(peer_cv=full['cv'], peer_fresh_split=full['fresh_split'], peer_promoted=full['promoted'])
    else:
        retained = original
    ref = base_state()
    rows, fold_ids, oof = [], np.zeros(len(ctx.y),dtype=int), np.full(len(ctx.y),np.nan)
    for f,(_,b) in enumerate(ctx.folds,1):
        p, previous = ctx.blend(retained,f'fold_{f}'), ctx.blend(ref,f'fold_{f}')
        oof[b],fold_ids[b] = p,f
        rows.append(dict(fold=f,auc=float(roc_auc_score(ctx.y.iloc[b],p)),baseline_auc=float(roc_auc_score(ctx.y.iloc[b],previous))))
    assert np.isfinite(oof).all() and ((oof>=0)&(oof<=1)).all()
    cv=dict(folds=rows,mean_auc=float(np.mean([r['auc'] for r in rows])),oof_auc=float(roc_auc_score(ctx.y,oof)),
            mean_improvement=float(np.mean([r['auc']-r['baseline_auc'] for r in rows])))
    _,b=ctx.fresh
    fresh=dict(seed=2027,selected_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(retained,'seed2027'))),
               baseline_auc=float(roc_auc_score(ctx.y.iloc[b],ctx.blend(ref,'seed2027'))))
    retained.update(version='v13_peer_candidate',cv=cv,fresh_split=fresh,source_report='outputs/v13_peer/report.json')
    report.update(cv=cv,fresh_split=fresh)
    save_json('v13_candidate_config.json',retained)
    save_json(OUT/'report.json',report)
    pd.DataFrame(dict(client_id=ctx.index,target=ctx.y.to_numpy(),fold=fold_ids,prediction=oof)).to_csv(OUT/'selected_oof.csv',index=False)
    for r in read_json('online_results.json'):
        assert hashlib.sha256((BASE/r['file']).read_bytes()).hexdigest()==r['sha256']
    lines=['# 第十三轮表计关联统计验证','',
           '仅从比赛提供的训练/测试输入中计算地区内同表计编号的客户数、共享占比和高频编号标记；不读取目标标签，不把重复编号断言为同一实体。','',
           '图结构统计使用全部提供的无标签输入；每折模型仍只用训练客户标签拟合。','',
           f'前两折平均变化：{improvement:+.9f}；是否纳入：{report["peer_promoted"]}。','',
           f'最终候选五折平均 AUC {cv["mean_auc"]:.9f}，另一历史划分 {fresh["selected_auc"]:.9f}。','',
           'CV和另一划分参与选择，不是独立测试或新线上成绩。原第七版保留；本轮未生成或上传新提交文件。','']
    (BASE/'第十三轮验证说明.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
