"""Client-window transfer into the strongest retained client-level XGBoost branch."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'.packages'))
import numpy as np
from sklearn.metrics import roc_auc_score
import new_rounds_v46_support as support
from contextlib import contextmanager
from new_rounds_v46_support import context as original_context,trials,finalize,clone,read_json,save_json
from v18_support import BASE,digest
from window_client_features_v102 import additions


@contextmanager
def context(number,runner,source):
    previous=support.read_json
    def selected(path):
        value=previous(path)
        if str(path)=='best_cv_config.json':
            value=clone(value);value['source_candidate']=source
        return value
    support.read_json=selected
    try:
        with original_context(number,runner) as env:yield env
    finally:support.read_json=previous


def main(source):
    preflight=read_json('outputs/continuous_search/client_windows102_preflight.json')
    assert preflight['passed'] and preflight['code_sha256']==digest(BASE/'window_client_features_v102.py')
    features=additions()
    signature=read_json('outputs/v102_window_client_features/feature_manifest.json')
    with context(115,Path(__file__).resolve(),source) as env:
        original=clone(env.state)
        assert env.source==source
        assert not set(features)&set(env.ctx.X)
        env.ctx.X=env.ctx.X.join(features,validate='one_to_one')
        keep=[c for c in features if features.loc[env.ctx.index,c].nunique(dropna=False)>1]
        save_json(env.out/'feature_plan.json',dict(proposed_columns=len(features.columns),kept_columns=keep,
            feature_signature=signature,selection_uses_training_features_only=True))
        parent=max((k for k,m in original['models'].items() if m['kind']=='xgboost' and original['weights'][k]>0),key=lambda k:original['weights'][k])
        assert original['weights'][parent]>0
        candidates=trials(original,parent,'xgb_customer_windows',115,env.runner,
            columns=original['models'][parent]['columns']+keep,
            signatures={'window_client_feature_signature':signature})
        save_json(env.out/'predeclared_plan.json',dict(parent=parent,parameters_unchanged=True,
            screening_min_gain=1e-5,full_min_mean_gain=1e-5,full_min_alternative_gain=1e-5,minimum_fold_wins=4,
            native_branches=1,labels_used_for_features=False,
            extra_feature_code={p:digest(BASE/p) for p in ['window_client_features_v102.py','bill_window_features_v101.py','bill_neighbor_features_v98.py','bill_window_records_v101.py']}))
        old=env.ctx.scores(original,folds=(1,2,3,4,5))
        _,b=env.ctx.fresh
        fresh_old=float(roc_auc_score(env.ctx.y.iloc[b],env.ctx.blend(original,'seed2027')))
        rows=[]
        for i,c in enumerate(candidates):
            key=next(iter(set(c['models'])-set(original['models'])))
            scores=env.ctx.scores(c,folds=(1,2))
            row=dict(index=i,model=key,experiment=c['version'],fold_aucs=scores,mean_gain=float(np.mean(scores)-np.mean(old[:2])))
            rows.append(row);print(row,flush=True)
        save_json(env.out/'customer_windows_screening.json',rows)
        best=max(rows,key=lambda r:r['mean_gain'])
        retained,full,chosen=clone(original),[],None
        if best['mean_gain']>1e-5:
            model=candidates[best['index']]['models'][best['model']]
            for tag in ['fold_3','fold_4','fold_5','seed2027']:env.ctx.prediction(model,tag)
            for i,c in enumerate(candidates):
                scores=env.ctx.scores(c,folds=(1,2,3,4,5))
                fresh=float(roc_auc_score(env.ctx.y.iloc[b],env.ctx.blend(c,'seed2027')))
                full.append(dict(index=i,experiment=c['version'],fold_aucs=scores,mean_auc=float(np.mean(scores)),fresh_auc=fresh,
                    mean_gain=float(np.mean(scores)-np.mean(old)),fresh_gain=fresh-fresh_old,
                    fold_wins=sum(a>z for a,z in zip(scores,old))))
            passing=[r for r in full if r['mean_gain']>1e-5 and r['fresh_gain']>1e-5 and r['fold_wins']>=4]
            if passing:chosen=max(passing,key=lambda r:r['mean_auc']);retained=clone(candidates[chosen['index']])
        stage=dict(screening_improvement=best['mean_gain'],stage_promoted=chosen is not None,
            screening=rows,full_confirmations=full,selected=retained['version'])
        if full:
            shown=chosen or max(full,key=lambda r:r['mean_auc'])
            stage.update(cv=dict(mean_auc=shown['mean_auc']),fresh_split=dict(selected_auc=shown['fresh_auc'],baseline_auc=fresh_old))
        save_json(env.out/'customer_windows_stage_report.json',stage)
        plan=read_json(env.out/'predeclared_plan.json')
        assert all(digest(BASE/p)==h for p,h in plan['extra_feature_code'].items())
        finalize(env,retained,original,['customer_windows'],'第115轮：长窗口汇总转入XGBoost',[
            '全历史账单生成226个分能源客户汇总字段，保持既有邻居窗口边界；不读取标签。',
            '保持当前XGBoost主分支参数不变，比较替换主分支及同家族权重；先两折筛选。',
            '五折及另一历史划分均提升超过0.00001且至少4折提高才保留；旧版文件保持不变。',
            '通过后需完成全量推理支持和提交文件核验；本轮不自动上传。'],'第115轮验证说明.md')

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--source',required=True)
    main(parser.parse_args().source)
