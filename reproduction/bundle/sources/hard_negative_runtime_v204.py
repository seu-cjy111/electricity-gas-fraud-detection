"""Honest inner cross-fit raw teachers; fixed soft negative hardness weights."""
from pathlib import Path
import sys,time
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import embedding_tree_runtime_v159 as original
from v18_support import read_json,save_json,digest
from fast_goss_search_v139 import guard,hash_ids,hash_array
OUT=BASE/'outputs/v204_hard_weights'
TEACHER=dict(objective='binary',n_estimators=200,learning_rate=.05,num_leaves=31,min_child_samples=200,reg_lambda=10.,max_bin=127,colsample_bytree=.8,subsample=.8,subsample_freq=1,random_state=204,n_jobs=4,deterministic=True,force_col_wise=True,verbosity=-1)

def soft_weights(labels,percentile):
    labels=np.asarray(labels);negative=labels==0;w=np.ones(len(labels),dtype='float64');raw=.5+1.5*np.asarray(percentile)[negative]**2;assert np.isfinite(raw).all() and len(raw)>0;w[negative]=raw/raw.mean();assert np.all(w>0) and np.all(w[~negative]==1) and abs(w[negative].mean()-1)<1e-12;return w

def preflight():
    y=np.array([0,0,0,0,1,1]);q=np.array([.1,.3,.6,.9,np.nan,np.nan]);w=soft_weights(y,q);assert np.all(np.diff(w[:4])>0) and np.all(w[4:]==1) and abs(w[:4].sum()-4)<1e-12
    assert np.array_equal(soft_weights(y,np.array([.5,.5,.5,.5,np.nan,np.nan])),np.ones(6))
    print('204 weight tests passed: harder normal cases get more weight, positive/class masses preserved, tied scores leave weights uniform.',flush=True)

def training_weights(X,y,index,a,b,raw_columns,cats,tag,status):
    assert not np.intersect1d(a,b).size and 'target' not in X and not any(c.startswith('NN159_') for c in raw_columns)
    folder=OUT/tag;folder.mkdir(parents=True,exist_ok=True);labels=np.asarray(y)[a];ids=index[a]
    contract=dict(code_sha256=digest(Path(__file__)),raw_matrix_sha256=hash_array(X[raw_columns].to_numpy()),outer_train_ids_sha256=hash_ids(ids),outer_query_ids_sha256=hash_ids(index[b]),outer_train_labels_sha256=hash_array(labels),raw_columns=raw_columns,categorical=cats,teacher=TEACHER,inner_folds=2,inner_seed=204,formula='For each inner-query negative, percentile among its inner-query negatives; normalize .5+1.5*q^2 to negative mean1. Positives1.',no_supervised_neural_inputs_to_teacher=True,no_outer_query_labels_used=True)
    guard(folder/'configuration.json',contract);path=folder/'training_weights.csv';mp=folder/'manifest.json'
    if path.exists() and mp.exists():
        meta=read_json(mp);assert digest(path)==meta['weights_sha256'];saved=pd.read_csv(path,float_precision='round_trip').set_index('client_id');assert saved.index.is_unique and len(saved)==len(a) and np.array_equal(saved.loc[ids,'target'],labels)
        assert all(digest(Path(v['model']))==v['model_sha256'] and digest(Path(v['prediction']))==v['prediction_sha256'] for v in meta['teachers']);return saved.loc[ids,'weight'].to_numpy()
    oof=np.full(len(a),np.nan);percentile=np.full(len(a),np.nan);inner_id=np.zeros(len(a),dtype='int8');teachers=[]
    for number,(i,j) in enumerate(StratifiedKFold(n_splits=2,shuffle=True,random_state=204).split(a,labels),1):
        train=a[i];query=a[j];assert not np.intersect1d(train,query).size and not np.intersect1d(np.r_[train,query],b).size
        prefix=folder/f'teacher_{number}';model_path=Path(str(prefix)+'.txt');pred_path=Path(str(prefix)+'.csv');metric_path=Path(str(prefix)+'_metrics.json')
        guard(Path(str(prefix)+'_configuration.json'),dict(outer_contract=contract,train_ids_sha256=hash_ids(index[train]),query_ids_sha256=hash_ids(index[query]),train_labels_sha256=hash_array(np.asarray(y)[train])))
        if not(pred_path.exists() and metric_path.exists()):
            status(phase='training_inner_teacher',tag=tag,inner_fold=number);xa=X.iloc[train][raw_columns].copy();xb=X.iloc[query][raw_columns].copy();original.categorical(xa,xb,cats)
            model=original.lgb.LGBMClassifier(**TEACHER);model.fit(xa,np.asarray(y)[train]);p=model.predict_proba(xb)[:,1];model.booster_.save_model(str(model_path));assert np.allclose(p,original.lgb.Booster(model_file=str(model_path)).predict(xb),rtol=0,atol=1e-12)
            pd.DataFrame(dict(client_id=index[query],target=np.asarray(y)[query],prediction=p)).to_csv(pred_path,index=False);save_json(metric_path,dict(model_sha256=digest(model_path),prediction_sha256=digest(pred_path),auc=float(roc_auc_score(np.asarray(y)[query],p)),fixed_rounds=200,no_early_stopping_or_query_fit=True))
        m=read_json(metric_path);assert digest(model_path)==m['model_sha256'] and digest(pred_path)==m['prediction_sha256'];saved=pd.read_csv(pred_path,float_precision='round_trip').set_index('client_id');assert len(saved)==len(query) and saved.index.is_unique and np.array_equal(saved.loc[index[query],'target'],np.asarray(y)[query]);p=saved.loc[index[query],'prediction'].to_numpy();oof[j]=p;inner_id[j]=number
        normal=labels[j]==0;percentile[j[normal]]=pd.Series(p[normal]).rank(pct=True).to_numpy();teachers.append(dict(model=str(model_path.resolve()),model_sha256=m['model_sha256'],prediction=str(pred_path.resolve()),prediction_sha256=m['prediction_sha256']))
    assert np.isfinite(oof).all() and np.all(inner_id>0);w=soft_weights(labels,percentile);pd.DataFrame(dict(client_id=ids,target=labels,teacher_oof_probability=oof,negative_percentile=percentile,weight=w,teacher_holdout_fold=inner_id)).to_csv(path,index=False)
    meta=dict(weights_sha256=digest(path),teachers=teachers,normal_count=int((labels==0).sum()),fraud_count=int((labels==1).sum()),normal_mean_weight=float(w[labels==0].mean()),fraud_mean_weight=float(w[labels==1].mean()),normal_weight_quantiles=np.quantile(w[labels==0],[0,.1,.5,.9,1]).tolist(),no_outer_query_labels_used=True,inner_teachers_used_raw_covariates_only=True);save_json(mp,meta);print('204 weights '+tag+': '+str({k:v for k,v in meta.items() if k!='teachers'}),flush=True);return w

def fit_cv(ctx,X,spec,tag,manifest,status):
    sig=original.validate(spec);a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1];raw=sig['raw_columns'];source=BASE/sig['neural_specification']['folder'];assert np.array_equal(np.load(source/f'{tag}_train_indices.npy'),a) and np.array_equal(np.load(source/f'{tag}_valid_indices.npy'),b)
    weights=training_weights(X,ctx.y.to_numpy(),ctx.index,a,b,raw,spec['categorical'],tag,status);weights_manifest=digest(OUT/tag/'manifest.json');folder=BASE/spec['folder'];folder.mkdir(parents=True,exist_ok=True);path=folder/f'{tag}.csv';mp=folder/f'{tag}_metrics.json';model_path=folder/f'{tag}.txt'
    guard(folder/f'{tag}_configuration.json',dict(model=spec,matrix_sha256=manifest['matrix_sha256'],train_ids_sha256=hash_ids(ctx.index[a]),valid_ids_sha256=hash_ids(ctx.index[b]),training_labels_sha256=hash_array(ctx.y.iloc[a].to_numpy()),weights_manifest_sha256=weights_manifest))
    if not(path.exists() and mp.exists()):
        start=time.monotonic();status(phase='loading_cached_neural_representations',tag=tag);zp=BASE/'outputs/v159_representations'/tag;train=original.representations(source/f'{tag}.pt',a,zp,'train');valid=original.representations(source/f'{tag}.pt',b,zp,'valid')
        xa=original.joined(X.iloc[a].copy(),train);xb=original.joined(X.iloc[b].copy(),valid);original.categorical(xa,xb,spec['categorical']);status(phase='training_weighted_student',tag=tag)
        fitted=original.lgb.LGBMClassifier(**spec['parameters']);fitted.fit(xa,ctx.y.iloc[a],sample_weight=weights,eval_set=[(xb,ctx.y.iloc[b])],eval_metric='auc',callbacks=[original.lgb.early_stopping(100,first_metric_only=True),original.lgb.log_evaluation(150)])
        p=fitted.predict_proba(xb)[:,1];fitted.booster_.save_model(str(model_path),num_iteration=fitted.best_iteration_);assert np.allclose(p,original.lgb.Booster(model_file=str(model_path)).predict(xb),rtol=0,atol=1e-12)
        pd.DataFrame(dict(client_id=ctx.index[b],target=ctx.y.iloc[b].to_numpy(),prediction=p)).to_csv(path,index=False);save_json(mp,dict(auc=float(roc_auc_score(ctx.y.iloc[b],p)),best_iteration=int(fitted.best_iteration_),elapsed_seconds=round(time.monotonic()-start,2),model_sha256=digest(model_path),prediction_sha256=digest(path),weights_manifest_sha256=weights_manifest,neural_encoder_sha256=digest(source/f'{tag}.pt'),saved_model_replay_passed=True,no_neural_retraining=True))
    m=read_json(mp);assert digest(path)==m['prediction_sha256'] and digest(model_path)==m['model_sha256'] and m['weights_manifest_sha256']==weights_manifest;frame=pd.read_csv(path,float_precision='round_trip').set_index('client_id');assert frame.index.is_unique and len(frame)==len(b) and np.array_equal(frame.loc[ctx.index[b],'target'],ctx.y.iloc[b]);return frame.loc[ctx.index[b],'prediction'].to_numpy()

if __name__=='__main__':preflight()
