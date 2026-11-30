# -*- coding: utf-8 -*-
"""仅复用完整折外预测，为新的最佳模型小范围重调融合；不训练或上传。"""
import sys
import numpy as np
import pandas as pd
import v10_search_common as shared
import v19_search as engine
from v18_support import BASE,clone,digest,fingerprint,read_json,save_json
from finish_feature_round import finish

OUT=BASE/'outputs/v22_search'


class Experiment(engine.Experiment):
    def prediction(self,model,tag):
        fresh=tag=='seed2027'
        _,b=self.fresh if fresh else self.folds[int(tag.split('_')[-1])-1]
        folder=BASE/model['fresh_folder' if fresh else 'folder']
        path=folder/f'{tag}.csv'
        key=str(path)
        if key not in self.cache:
            assert path.exists(),'本轮只允许使用已完成的预测，不能触发新模型训练'
            guard=folder/f'{tag}_configuration.json'
            if not model.get('existing_only',False) and guard.exists():
                recorded=read_json(guard)
                if isinstance(recorded.get('model'),dict):
                    assert recorded['model']==model
            frame=pd.read_csv(path).set_index('client_id')
            assert frame.index.is_unique and len(frame)==len(b)
            frame=frame.loc[self.index[b]]
            assert np.array_equal(frame.target,self.y.iloc[b])
            p=frame.prediction.to_numpy()
            if fresh and model.get('fresh_restore_float32'):
                p=p.astype('float32').astype('float64')
            assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
            self.cache[key]=p
        return self.cache[key]

    def complete(self,candidate,baseline,name):
        retained,report=super().complete(candidate,baseline,name)
        path=OUT/f'{name}_candidate.json'
        saved=read_json(path)
        saved['source_report']=f'outputs/v22_search/{name}_report.json'
        save_json(path,saved)
        return saved if report['promoted'] else retained,report


def family_candidates(state):
    totals={kind:sum(state['weights'][k] for k,m in state['models'].items() if m['kind']==kind)
            for kind in ['lightgbm','catboost','xgboost']}
    trials=[]
    for cat in [.125,.175,.225,.275]:
        for xgb in [.15,.2,.25,.3]:
            target=dict(lightgbm=1-cat-xgb,catboost=cat,xgboost=xgb)
            c=clone(state)
            if any(abs(target[k]-totals[k])>1e-12 for k in target):
                for key,m in state['models'].items():
                    c['weights'][key]=state['weights'][key]*target[m['kind']]/totals[m['kind']]
            c['version']=f'v22_family_cat{cat}_xgb{xgb}'
            trials.append(c)
    return trials


def model_candidates(state,key):
    kind=state['models'][key]['kind']
    keys=[k for k,m in state['models'].items() if m['kind']==kind]
    total=sum(state['weights'][k] for k in keys)
    other=sum(state['weights'][k] for k in keys if k!=key)
    fallback=read_json('v18_candidate_config.json')
    profile={k:state['weights'][k] for k in keys if k!=key}
    if other<=1e-15:
        profile={k:fallback['weights'].get(k,0.) for k in keys if k!=key}
        other=sum(profile.values())
    assert other>0
    trials=[]
    for fraction in [.05,.1,.15,.25,.35,.5,.75]:
        c=clone(state)
        c['weights'][key]=total*fraction
        for k,w in profile.items():
            c['weights'][k]=total*(1-fraction)*w/other
        c['version']=f'v22_model_{key}_share{fraction}'
        trials.append(c)
    return trials


def confirm(ctx,state,name,candidates):
    report_path,after=OUT/f'{name}_stage_report.json',OUT/f'after_{name}.json'
    if report_path.exists() and after.exists():
        r=read_json(report_path)
        assert r['baseline_sha256']==fingerprint(state) and r['retained_sha256']==digest(after)
        return read_json(after)
    old=ctx.scores(state)
    rows=[]
    for c in candidates:
        assert abs(sum(c['weights'].values())-1)<1e-12 and min(c['weights'].values())>=0
        p=ctx.scores(c)
        rows.append(dict(experiment=c['version'],fold1_auc=p[0],fold2_auc=p[1],
                         improvement=float(np.mean(p)-np.mean(old)),both_up=all(a>b for a,b in zip(p,old))))
    positive=[i for i,r in enumerate(rows) if r['improvement']>1e-8]
    choices=[]
    if positive:
        choices.append(max(positive,key=lambda i:rows[i]['improvement']))
        consistent=[i for i in positive if rows[i]['both_up']]
        if consistent:
            i=max(consistent,key=lambda i:rows[i]['improvement'])
            if i not in choices:
                choices.append(i)
    reports,passing=[],[]
    for i in choices:
        retained,full=ctx.complete(candidates[i],state,name+f'_candidate{i}')
        reports.append(full)
        if full['promoted']:
            passing.append(retained)
    retained=max(passing,key=lambda c:c['cv']['mean_auc']) if passing else clone(state)
    pd.DataFrame(rows).to_csv(OUT/f'{name}_screening.csv',index=False)
    r=dict(screening=rows,screening_folds=[1,2],screening_improvement=max(row['improvement'] for row in rows),
           stage_promoted=bool(passing),baseline_sha256=fingerprint(state),baseline_version=state['version'],
           full_confirmations=reports,selected=retained['version'])
    if passing:
        r.update(cv=clone(retained['cv']),fresh_split=clone(retained['fresh_split']))
    save_json(after,retained)
    r['retained_sha256']=digest(after)
    save_json(report_path,r)
    print(name+' 权重确认完成，采用：'+str(bool(passing)),flush=True)
    return retained


def run_search():
    engine.OUT=OUT
    shared.OUT=OUT
    OUT.mkdir(parents=True,exist_ok=True)
    recorded=read_json(OUT/'runner_manifest.json') if (OUT/'runner_manifest.json').exists() else None
    source=recorded['baseline_source'] if recorded else read_json('best_cv_config.json')['source_candidate']
    assert source in [f'v{n}_candidate_config.json' for n in [18,19,20,21]]
    state=read_json(source)
    reference=clone(state)
    files=['train/client_train.csv','train/invoice_train.csv','test/client_test.csv','test/invoice_test.csv','SampleSubmission.csv']
    kept=[f'v{n}_candidate_config.json' for n in [7,16,17,18,19,20,21] if (BASE/f'v{n}_candidate_config.json').exists()]
    kept += [f'outputs/submission_v{n}/submission_v{n}.csv' for n in [4,7,16,17,18,19,20,21]
             if (BASE/f'outputs/submission_v{n}/submission_v{n}.csv').exists()]
    if recorded is not None:
        kept=list(recorded['preserved_files'])
    signature=dict(baseline_source=source,source=state,
                   code={f:digest(BASE/f) for f in ['refine_v22_weights.py','v19_search.py','v18_support.py','v10_search_common.py','blend_methods_v12.py','finish_feature_round.py']},
                   versions=dict(python=sys.version,pandas=pd.__version__,numpy=np.__version__),
                   inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files},
                   preserved_files={f:digest(BASE/f) for f in kept})
    guard=OUT/'runner_manifest.json'
    if guard.exists():
        assert read_json(guard)==signature,'输入或基准改变，请使用新的实验目录'
    else:
        save_json(guard,signature)
    ctx=Experiment()
    assert abs(np.mean(ctx.scores(state,folds=(1,2,3,4,5)))-state['cv']['mean_auc'])<1e-12
    names=['family_weights']
    state=confirm(ctx,state,'family_weights',family_candidates(state))
    newest=[k for k,m in state['models'].items() if state['weights'][k]>0 and
            any(f'/v{n}_search/' in m['folder'] for n in [19,20,21])]
    newest=sorted(newest,key=lambda k:state['weights'][k],reverse=True)[:3]
    for i,key in enumerate(newest,1):
        name=f'new_branch_{i}'
        state=confirm(ctx,state,name,model_candidates(state,key))
        names.append(name)
    finish(ctx,state,reference,22,OUT,names,source,'第二十二轮新模型融合比例复核',[
        '仅使用已经完成的五折和另一划分预测，不拟合新基模型。',
        '先比较三类模型总权重，再对至多3个较大新分支比较家族内比例。每项先用两折预选至多2组，然后完整核对。',
        '五折平均及另一划分均提高超过0.000001才保留；阶段之间沿用已确认的更好比例。'],
        document_name='第二十二轮验证说明.md')


def main():
    previous_engine_out,previous_shared_out=engine.OUT,shared.OUT
    try:
        run_search()
    finally:
        engine.OUT,shared.OUT=previous_engine_out,previous_shared_out


if __name__=='__main__':
    main()
