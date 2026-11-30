"""Frozen bill category distributions supplement207 numerical attention fields."""
from pathlib import Path
import sys,time,gc,subprocess,traceback
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score
from refine_v22_weights import Experiment
from conditional_baseline_v204 import Baseline204
from v18_support import read_json,save_json,digest,clone
from fast_goss_search_v139 import guard,hash_array,hash_ids
import embedding_tree_runtime_v159 as runtime
OUT=BASE/'outputs/v210_attention_category_search';DEC=BASE/'outputs/v210_attention_category';STATE=BASE/'outputs/continuous_search/attention210_state.json';PYTHON=Path('C:/Users/86158/anaconda3/envs/calculate/python.exe')

def status(**kw):
    v=read_json(STATE) if STATE.exists() else {};v.update(kw,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),uploaded_by_agent=False);save_json(STATE,v);c=read_json('outputs/continuous_search/current_run.json');c.update(current_round=210,phase=v['phase'],controller_state=STATE.relative_to(BASE).as_posix(),updated_at=v['updated_at'],online_best_round=204,highest_verified_online_auc=.909706823,target_public_auc=.91,scope='Frozen attention category distributions and numeric207fields; selected205core; first2 then fixed confirmation.',latest_completed_round=209);save_json('outputs/continuous_search/current_run.json',c)
    lines=['# 冲榜实时进度','',v['updated_at']+'（北京时间）','',f'第210轮：注意力偏好的账单类别分布；阶段：{v["phase"]}；划分：{v.get("tag","—")}。','使用冻结157注意力，计算六类可变账单字段的类别注意力权重及与普通频率的差异；加入207数值汇总、205核心字段和96神经坐标。','不重训旧注意力、教师和编码器，只补分类树。先两折，固定一个正向组合后再复查其余历史划分。线上最好204版0.909706823，目标线上0.91；205、207另存未上传，209专用模型两折无改善。','全部历史划分已多次使用，不是新的独立测试。不自动上传。']
    if 'best_mean_gain' in v:lines.append(f'两折初筛当前最佳变化：{v["best_mean_gain"]:+.9f}。')
    if 'error' in v:lines.append('错误：'+v['error'])
    (BASE/'训练实时进度.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print(v,flush=True)

def main():
    start=time.monotonic();OUT.mkdir(exist_ok=True);DEC.mkdir(exist_ok=True);status(phase='loading_cached_raw_features');ctx=Experiment();base=Baseline204(ctx);original=read_json('outputs/v174_search/predeclared_plan.json')['model'];old=read_json('v157_candidate_config.json')['models']['v157_attention_bag'];data=BASE/'outputs/v157_attention_arrays/train';data_manifest=read_json(data/'manifest.json');numeric=len(data_manifest['columns'])-len(data_manifest['categorical']);assert numeric==79
    fields=[];rawcols=original['neural_embedding_feature_signature']['raw_columns'];plan=dict(baseline=204,baseline_csv_sha256=digest(BASE/'outputs/submission_v204/submission_v204.csv'),parameters=original['parameters'],pooling=dict(encoder_frozen=True,no_training=True,source='157 learned attention',statistics=['category attention mass','category attention minus unweighted frequency']),fields='fold-specific157 category vocabularies; weighted category mass and difference from frequency; plus237 cached207numeric fields',weights=dict(add=[.005,.01,.025,.05,.1],replace_monthly=[.25,.5,1.]),selection='Freeze positive first2 mean winner then require positive five-fold mean and2027. Historically reused splits, not independent.',target_public_auc=.91,no_arbitrary_gain_threshold=True,no_automatic_upload=True,code={p:digest(BASE/p) for p in ['search_attention_category_v210.py','attention_category_worker_v210.py','search_selected_features_v205.py','conditional_baseline_v204.py','embedding_tree_runtime_v159.py']});guard(OUT/'plan.json',plan)
    from new_rounds_v46_support import load_pool
    from window_client_features_v102 import additions as windows
    from monthly_profile_features_v148 import additions as monthly
    from cross_fuel_monthly_v174 import additions as joint
    load_pool(ctx);ctx.X=ctx.X.join(windows(),validate='one_to_one').join(monthly(),validate='one_to_one').join(joint(),validate='one_to_one');core=ctx.X[rawcols].copy();ctx.X=None;gc.collect();preserved={p.relative_to(BASE).as_posix():digest(p) for p in list(BASE.glob('v*_candidate_config.json'))+list((BASE/'outputs').glob('submission_v*/submission_v*.csv'))};guard(OUT/'manifest.json',dict(plan=plan,core_matrix_sha256=hash_array(core.to_numpy()),preserved_files=preserved));cache={};models={};attention_contracts={}
    def prediction(tag):
        if tag not in cache:
            a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];source=BASE/old['folder'];checkpoint=source/f'{tag}.pt';folder=DEC/tag;folder.mkdir(exist_ok=True);cfg=dict(folder=str(folder.resolve()),tag=tag,mode='cv',data=str(data.resolve()),data_manifest_sha256=digest(data/'manifest.json'),source_checkpoint=str(checkpoint.resolve()),source_checkpoint_sha256=digest(checkpoint),train_indices=str((source/f'{tag}_train_indices.npy').resolve()),query_indices=str((source/f'{tag}_valid_indices.npy').resolve()))
            assert np.array_equal(a,np.load(cfg['train_indices'])) and np.array_equal(b,np.load(cfg['query_indices']));cp=OUT/f'{tag}_worker.json';guard(cp,cfg);status(phase='extracting_frozen_attention_category',tag=tag);subprocess.run([str(PYTHON),'-u','-X','utf8',str(BASE/'attention_category_worker_v210.py'),'--config',str(cp)],cwd=BASE,check=True,stdout=sys.stdout,stderr=sys.stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            meta=read_json(folder/'manifest.json');catfields=meta['fields'];numericmeta=read_json(BASE/'outputs/v207_attention_raw'/tag/'manifest.json');numericfields=read_json('outputs/v207_attention_raw_search/plan.json')['fields'];fields=numericfields+catfields;assert numericmeta['configuration']['source_checkpoint_sha256']==cfg['source_checkpoint_sha256'];assert meta['configuration']['worker_sha256']==plan['code']['attention_category_worker_v210.py'] and meta['configuration']['source_checkpoint_sha256']==cfg['source_checkpoint_sha256'] and meta['encoder_frozen'] and not meta['labels_read'];selection=read_json(BASE/'outputs/v205_selected_search'/f'{tag}_selection.json');assert selection['outer_train_ids_sha256']==hash_ids(ctx.index[a]) and selection['outer_query_ids_sha256']==hash_ids(ctx.index[b]);selected_columns=selection['retained'];values=np.empty((len(ctx.index),len(fields)),dtype='float32')
            for role,ix in [('train',a),('valid',b)]:
                path=folder/f'{role}.npy';assert digest(path)==meta['features'][role]['sha256'];v=np.load(path);npth=BASE/'outputs/v207_attention_raw'/tag/f'{role}.npy';assert digest(npth)==numericmeta['features'][role]['sha256'];nv=np.load(npth);assert v.shape==(len(ix),len(catfields)) and nv.shape==(len(ix),len(numericfields));values[ix]=np.concatenate([nv,v],axis=1)
            assert np.array_equal(np.sort(np.r_[a,b]),np.arange(len(ctx.index))) and np.isfinite(values).all();extra=pd.DataFrame(values,index=ctx.index,columns=fields);X=core[selected_columns].join(extra,validate='one_to_one');spec=clone(original);columns=selected_columns+fields;spec.update(folder='outputs/v210_attention_category_search/v210_attention_category_tree',fresh_folder='outputs/v210_attention_category_search/v210_attention_category_tree',columns=columns+runtime.LATENT,round_runner_sha256=digest(Path(__file__)));spec['neural_embedding_feature_signature']=runtime.signature(spec['parameters'],columns,spec['categorical']);spec['attention_category_signature']=dict(feature_manifest_sha256=digest(folder/'manifest.json'),raw_selection_sha256=digest(BASE/'outputs/v205_selected_search'/f'{tag}_selection.json'),source_checkpoint_sha256=cfg['source_checkpoint_sha256'],worker_sha256=plan['code']['attention_category_worker_v210.py'],fields=fields,numeric207_manifest_sha256=digest(BASE/'outputs/v207_attention_raw'/tag/'manifest.json'),train_only=True,labels_read=False);guard(OUT/f'{tag}_model.json',spec);models[tag]=spec;attention_contracts[tag]=digest(folder/'manifest.json');cache[tag]=runtime.fit_cv(ctx,X,spec,tag,dict(matrix_sha256=hash_array(X.to_numpy())),status);del X,extra,values;gc.collect()
        return cache[tag]
    rows=[dict(mode=m,weight=w,scores=[],gains=[]) for m,ws in plan['weights'].items() for w in ws]
    for f in [1,2]:
        tag=f'fold_{f}';p=prediction(tag);d=base.data(tag)
        for r in rows:
            auc=float(roc_auc_score(ctx.y.iloc[d['query']],base.mix(tag,p,r['mode'],r['weight'])));r['scores'].append(auc);r['gains'].append(auc-d['auc']);r['mean_gain']=float(np.mean(r['gains']))
        save_json(OUT/'screening.json',rows);status(phase='screen_fold_complete',tag=tag,best_mean_gain=max(r['mean_gain'] for r in rows))
    eligible=[r for r in rows if r['mean_gain']>0];selected=max(eligible,key=lambda r:r['mean_gain']) if eligible else None;guard(OUT/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']:
            p=prediction(tag);d=base.data(tag);auc=float(roc_auc_score(ctx.y.iloc[d['query']],base.mix(tag,p,selected['mode'],selected['weight'])));results.append(dict(tag=tag,auc=auc,baseline_auc=d['auc'],gain=auc-d['auc']));save_json(OUT/'confirmation.json',results);status(phase='confirmation_fold_complete',tag=tag)
    passed=bool(results and np.mean([r['gain'] for r in results[:5]])>0 and results[-1]['gain']>0);assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in plan['code'].items()) and all(digest(DEC/tag/'manifest.json')==h for tag,h in attention_contracts.items());save_json(OUT/'report.json',dict(selected=selected,best_attempt=max(rows,key=lambda r:r['mean_gain']),screening=rows,confirmation=results,models=models,attention_contracts=attention_contracts,validated_positive=passed,old_artifacts_unchanged=True,elapsed_seconds=round(time.monotonic()-start,1),no_submission_generated=True,independent_new_test=False));status(phase='completed',validated_positive=passed)

if __name__=='__main__':
    try:main()
    except Exception as e:status(phase='failed',error=repr(e));traceback.print_exc();raise
