"""New weighted readouts against online225; reuse all cached encoders and features."""
from pathlib import Path
from fractions import Fraction
import sys,time,subprocess,gc,argparse
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd,lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from refine_v22_weights import Experiment
from readout_baseline_v226 import ReadoutBaseline226
from exact_auc_comparison import auc_fraction
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids,hash_array
import embedding_tree_runtime_v159 as neural
POOL=[f'TabM244_mean_{j:03d}' for j in range(128)]+[f'TabM244_std_{j:03d}' for j in range(128)]
HEAD=[f'TabM244_head_{k:02d}_unit_{j:03d}' for k in range(8) for j in range(128)]
def pack(v):return dict(numerator=v.numerator,denominator=v.denominator,value=float(v))
def unpack(v):return Fraction(v['numerator'],v['denominator'])
def main(number):
    assert number==244;out=BASE/f'outputs/v{number}_frozen_readout';out.mkdir(exist_ok=True);start=time.monotonic()
    def status(phase,**kw):
        v=dict(current_round=number,phase=phase,updated_at=time.strftime('%Y-%m-%d %H:%M:%S'),**kw);save_json(BASE/f'outputs/continuous_search/frozen{number}_state.json',v);print(v,flush=True)
        text='# 训练实时进度\n\n'+v['updated_at']+'（北京时间）\n\n第244轮：复用243加权微调网络，检验新神经特征与分类树的组合。\n\n阶段：'+phase+'；划分：'+kw.get('tag','准备中')+'。\n'
        if 'iteration' in kw:text+=f"\n分类树当前轮数：{kw['iteration']}。\n"
        if 'gain' in kw:text+=f"\n该划分融合AUC变化：{kw['gain']:+.12f}。\n"
        text+='\n已完成的神经网络和教师不重复训练；仅在初筛正向后补齐剩余划分。线上最好仍为226版0.909970664。\n'
        (BASE/'训练实时进度.md').write_text(text,encoding='utf-8')

    params=read_json('outputs/v222_tabm_readout/plan.json')['parameters'].copy();params['num_leaves']=63;params['random_state']=42;plan=dict(baseline=226,baseline_public_auc_user_reported=.909970664,baseline_csv_sha256=digest(BASE/'outputs/submission_v226/submission_v226.csv'),direction='Same226 tree and strict204 weights; use fine-tuned243 TabM feature values, reuse existing neural fits',parameters=params,maximum_rounds=1200,early_stopping=100,no_neural_training=False,no_teacher_training=True,selection='Freeze the exact-positive first2 mean recipe, require both five-fold exact mean and2027 gain>0. Historical reused splits, not independent.',weights=dict(add=[.005,.01,.025,.05,.1],replace_global226=[.25,.5,1.],replace_cohort225=[.25,.5,1.]),code={p:digest(BASE/p) for p in ['search_weighted_readout_v244.py','prepare_weighted_features_v244.py','weighted_tabm_worker_v243.py','readout_baseline_v226.py','exact_auc_comparison.py','extract_weighted_tabm_features_v244.py']});guard(out/'plan.json',plan);guard(out/'preserved_files.json',{p.relative_to(BASE).as_posix():digest(p) for p in (BASE/'outputs').glob('submission_v*/submission_v*.csv')});ctx=Experiment();baseline=ReadoutBaseline226(ctx);cache={}
    def training_weights(tag,a,b):
        root=BASE/'outputs/v204_hard_weights'/tag;contract=read_json(root/'configuration.json');ids=ctx.index[a];y=ctx.y.iloc[a].to_numpy();assert contract['outer_train_ids_sha256']==hash_ids(ids) and contract['outer_query_ids_sha256']==hash_ids(ctx.index[b]) and contract['outer_train_labels_sha256']==hash_array(y);meta=read_json(root/'manifest.json');assert meta['no_outer_query_labels_used'] and digest(root/'training_weights.csv')==meta['weights_sha256'];frame=pd.read_csv(root/'training_weights.csv',float_precision='round_trip').set_index('client_id');assert frame.index.is_unique and len(frame)==len(a);frame=frame.loc[ids];assert np.array_equal(frame.target,y)
        for i,(ii,jj) in enumerate(StratifiedKFold(2,shuffle=True,random_state=204).split(a,y),1):
            c=read_json(root/f'teacher_{i}_configuration.json');assert c['train_ids_sha256']==hash_ids(ids[ii]) and c['query_ids_sha256']==hash_ids(ids[jj]) and c['train_labels_sha256']==hash_array(y[ii]);ref=meta['teachers'][i-1];assert digest(ref['model'])==ref['model_sha256'] and digest(ref['prediction'])==ref['prediction_sha256'];assert np.array_equal(frame.teacher_holdout_fold.to_numpy()[jj],np.full(len(jj),i))
        negative=y==0;w=np.ones(len(y));v=.5+1.5*frame.negative_percentile.to_numpy()[negative]**2;w[negative]=v/v.mean();assert np.allclose(w,frame.weight.to_numpy(),rtol=0,atol=1e-12) and abs(w[negative].mean()-1)<1e-12 and np.all(w[~negative]==1);return w,digest(root/'manifest.json')
    def observe(tag):
        def callback(env):
            if (env.iteration+1)%50==0:status('training_new_readout',tag=tag,iteration=env.iteration+1)
        callback.order=20
        return callback
    def prediction(tag):
        if tag in cache:return cache[tag]
        a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];folder=out/'student';folder.mkdir(exist_ok=True);path=folder/f'{tag}.csv';mp=folder/f'{tag}_metrics.json';modelpath=folder/f'{tag}.txt'
        if not mp.exists():
            from prepare_weighted_features_v244 import ensure
            status('preparing_new_weighted_backbone_features',tag=tag)
            ensure(ctx,tag)
            source=BASE/'outputs/v219_tabm'/tag;manifest=read_json(source/'input_manifest.json');assert manifest['training_ids_sha256']==hash_ids(ctx.index[a]) and manifest['query_ids_sha256']==hash_ids(ctx.index[b]);pool=BASE/'outputs/v244_weighted_features'/tag/'pool';pm=read_json(pool/'manifest.json');assert pm['source_probabilities_exactly_replayed'] and pm['source_model_unchanged'];head=BASE/'outputs/v244_weighted_features'/tag/'heads'
            if number==244:
                status('loading_existing_individual_heads',tag=tag);hm=read_json(head/'manifest.json');assert hm['source_model_unchanged'] and hm['source_probabilities_exactly_replayed'] and hm['pooled_features_cross_checked']
            frames=[]
            for role,ix in [('train',a),('valid',b)]:
                ref=manifest['files'][role+'_x'];assert digest(ref['path'])==ref['sha256'] and digest(pool/f'{role}.npy')==pm['features'][role]['sha256'];frame=pd.DataFrame(np.load(ref['path']),index=ctx.index[ix],columns=manifest['columns']);frame=frame.join(pd.DataFrame(np.load(pool/f'{role}.npy'),index=frame.index,columns=POOL),validate='one_to_one')
                if number==244:
                    assert digest(head/f'{role}.npy')==hm['features'][role]['sha256'];frame=frame.join(pd.DataFrame(np.load(head/f'{role}.npy'),index=frame.index,columns=HEAD),validate='one_to_one')
                frames.append(frame)
            xa,xb=frames;neural.categorical(xa,xb,manifest['categorical']);weights,weights_ref=training_weights(tag,a,b) if number==244 else (None,None);config=dict(plan_sha256=digest(out/'plan.json'),training_ids_sha256=hash_ids(ctx.index[a]),query_ids_sha256=hash_ids(ctx.index[b]),training_labels_sha256=hash_array(ctx.y.iloc[a].to_numpy()),input_manifest_sha256=digest(source/'input_manifest.json'),pooled_manifest_sha256=digest(pool/'manifest.json'),head_manifest_sha256=digest(head/'manifest.json') if number==244 else None,weights_manifest_sha256=weights_ref,weights_sha256=hash_array(weights) if weights is not None else None,train_matrix_sha256=hash_array(xa.to_numpy(dtype='float64')),query_matrix_sha256=hash_array(xb.to_numpy(dtype='float64')),columns=xa.columns.tolist());guard(folder/f'{tag}_configuration.json',config);status('training_new_tree',tag=tag,features=xa.shape[1],threads=2);tick=time.monotonic();model=lgb.LGBMClassifier(**params);model.fit(xa,ctx.y.iloc[a],sample_weight=weights,eval_set=[(xb,ctx.y.iloc[b])],eval_metric='auc',callbacks=[lgb.early_stopping(100,first_metric_only=True),lgb.log_evaluation(100),observe(tag)]);p=model.predict_proba(xb)[:,1];model.booster_.save_model(str(modelpath),num_iteration=model.best_iteration_);assert np.allclose(p,lgb.Booster(model_file=str(modelpath)).predict(xb),rtol=0,atol=1e-12);pd.DataFrame(dict(client_id=ctx.index[b],target=ctx.y.iloc[b].to_numpy(),prediction=p)).to_csv(path,index=False);save_json(mp,dict(auc=float(auc_fraction(ctx.y.iloc[b].to_numpy(),p)),best_iteration=int(model.best_iteration_),model_sha256=digest(modelpath),prediction_sha256=digest(path),saved_model_replay_passed=True,no_neural_training=False,elapsed_seconds=round(time.monotonic()-tick,2)));del xa,xb,frame,frames,model;gc.collect()
        m=read_json(mp);assert digest(path)==m['prediction_sha256'] and digest(modelpath)==m['model_sha256'];f=pd.read_csv(path,float_precision='round_trip').set_index('client_id');assert f.index.is_unique and len(f)==len(b);f=f.loc[ctx.index[b]];assert np.array_equal(f.target,ctx.y.iloc[b]);cache[tag]=f.prediction.to_numpy();return cache[tag]
    rows=[dict(mode=mode,weight=w,scores=[],gains=[],exact_gains=[]) for mode,weights in plan['weights'].items() for w in weights]
    for i in [1,2]:
        tag=f'fold_{i}';p=prediction(tag);d=baseline.data(tag);y=ctx.y.iloc[d['query']].to_numpy();old=auc_fraction(y,d['score'])
        for r in rows:
            value=auc_fraction(y,baseline.mix(tag,p,r['mode'],r['weight']));delta=value-old;r['scores'].append(float(value));r['gains'].append(float(delta));r['exact_gains'].append(pack(delta));mean=sum([unpack(v) for v in r['exact_gains']],Fraction(0))/len(r['gains']);r.update(mean_gain=float(mean),exact_mean_gain=pack(mean))
        save_json(out/'screening.json',rows);status('screen_fold_complete',tag=tag,best_mean_gain=max(r['mean_gain'] for r in rows))
    eligible=[r for r in rows if unpack(r['exact_mean_gain'])>0];selected=max(eligible,key=lambda r:unpack(r['exact_mean_gain'])) if eligible else None;guard(out/'fixed_selection.json',dict(selected=selected));results=[]
    if selected:
        for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']:
            p=prediction(tag);d=baseline.data(tag);y=ctx.y.iloc[d['query']].to_numpy();value=auc_fraction(y,baseline.mix(tag,p,selected['mode'],selected['weight']));delta=value-auc_fraction(y,d['score']);results.append(dict(tag=tag,auc=float(value),baseline_auc=d['auc'],gain=float(delta),exact_gain=pack(delta)));save_json(out/'confirmation.json',results);status('confirmation_fold_complete',tag=tag,gain=float(delta))
    passed=bool(results and sum([unpack(r['exact_gain']) for r in results[:5]],Fraction(0))>0 and unpack(results[-1]['exact_gain'])>0);preserved=read_json(out/'preserved_files.json');assert all(digest(BASE/p)==h for p,h in preserved.items()) and all(digest(BASE/p)==h for p,h in plan['code'].items());save_json(out/'report.json',dict(selected=selected,best_attempt=max(rows,key=lambda r:unpack(r['exact_mean_gain'])),screening=rows,confirmation=results,validated_positive=passed,no_neural_training=False,old_artifacts_unchanged=True,no_submission_generated=True,independent_new_test=False,elapsed_seconds=round(time.monotonic()-start,1)));status('completed',validated_positive=passed)
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--round',dest='number',type=int,choices=[244],required=True);args=parser.parse_args();main(args.number)
