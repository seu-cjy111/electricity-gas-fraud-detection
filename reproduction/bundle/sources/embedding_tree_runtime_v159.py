"""Fold-specific supervised neural representations followed by a LightGBM readout."""
from pathlib import Path
import sys,json,time,subprocess
import numpy as np,pandas as pd
from v18_support import read_json,save_json,digest
from v10_search_common import data
from fast_goss_search_v139 import guard,hash_ids,hash_array
BASE=Path(__file__).resolve().parent;NN='v157_attention_bag';LATENT=[f'NN159_attention_{j:03d}' for j in range(96)]
PYTHON=Path('C:/Users/86158/anaconda3/envs/calculate/python.exe');lgb=data.v2.lgb

def signature(parameters,raw,categorical):
    source=read_json('v157_candidate_config.json')['models'][NN];meta=read_json('outputs/submission_v157/submission_metadata.json');entry=meta['models'][NN]
    assert digest(Path(entry['path']))==entry['sha256']
    from attention_bag_runtime_v157 import validate
    validate(source)
    return dict(version='neural_embedding_tree_v159',parameters=parameters,raw_columns=raw,categorical=categorical,latent_columns=LATENT,
        neural_specification=source,full_encoder=dict(path=entry['path'],sha256=entry['sha256'],metadata_sha256=digest(BASE/'outputs/submission_v157/submission_metadata.json')),
        cv_encoder_sha256={tag:digest(BASE/source['folder']/f'{tag}.pt') for tag in [f'fold_{i}' for i in range(1,6)]+['seed2027']},
        code={p:digest(BASE/p) for p in ['embedding_tree_runtime_v159.py','extract_attention_representation.py','attention_bag_worker_v157.py','attention_bag_runtime_v157.py']},
        rule='Each fold uses its own training-only neural encoder for both train and validation; never share one supervised feature cache across folds.',
        representation='96 pooled coordinates before the neural classification head; no neural retraining.')

def validate(spec):
    sig=spec['neural_embedding_feature_signature'];assert sig==signature(spec['parameters'],sig['raw_columns'],spec['categorical'])
    assert spec['kind']=='lightgbm' and spec['columns']==sig['raw_columns']+LATENT;return sig

def representations(prefix,indices,folder,role,split='train'):
    folder.mkdir(parents=True,exist_ok=True);ip=folder/f'{role}_indices.npy';out=folder/f'{role}.npy'
    if ip.exists():assert np.array_equal(np.load(ip,allow_pickle=False),indices)
    else:np.save(ip,indices,allow_pickle=False)
    if not(out.exists() and Path(str(out)+'.json').exists()):
        subprocess.run([str(PYTHON),'-u','-X','utf8',str(BASE/'extract_attention_representation.py'),'--checkpoint',str(prefix),
            '--data',str(BASE/f'outputs/v157_attention_arrays/{split}'),'--indices',str(ip),'--output',str(out),'--role',role],cwd=BASE,check=True,
            stdout=sys.stdout,stderr=sys.stderr,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    meta=read_json(Path(str(out)+'.json'));assert meta['configuration']['checkpoint_sha256']==digest(prefix) and meta['output_sha256']==digest(out)
    assert meta['configuration']['indices_sha256']==digest(ip) and meta['configuration']['extractor_sha256']==digest(BASE/'extract_attention_representation.py')
    result=np.load(out,allow_pickle=False);assert result.shape==(len(indices),96) and np.isfinite(result).all();return result

def joined(core,latent):return pd.concat([core,pd.DataFrame(latent,index=core.index,columns=LATENT)],axis=1)
def categorical(xa,xb,cats):
    for col in cats:
        levels=sorted(xa[col].dropna().unique().tolist());xa[col]=pd.Categorical(xa[col],categories=levels);xb[col]=pd.Categorical(xb[col],categories=levels)

def fit_cv(ctx,X,spec,tag,manifest,status):
    from sklearn.metrics import roc_auc_score
    sig=validate(spec);a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
    source=BASE/sig['neural_specification']['folder'];assert np.array_equal(np.load(source/f'{tag}_train_indices.npy',allow_pickle=False),a)
    assert np.array_equal(np.load(source/f'{tag}_valid_indices.npy',allow_pickle=False),b)
    folder=BASE/spec['folder'];folder.mkdir(parents=True,exist_ok=True);path=folder/f'{tag}.csv';mp=folder/f'{tag}_metrics.json';model_path=folder/f'{tag}.txt'
    guard(folder/f'{tag}_configuration.json',dict(model=spec,matrix_sha256=manifest['matrix_sha256'],train_ids_sha256=hash_ids(ctx.index[a]),valid_ids_sha256=hash_ids(ctx.index[b]),training_labels_sha256=hash_array(ctx.y.iloc[a].to_numpy())))
    if not(path.exists() and mp.exists()):
        start=time.time();status(phase='extracting_representations',tag=tag)
        zp=BASE/f'outputs/v159_representations/{tag}';prefix=source/f'{tag}.pt'
        train=representations(prefix,a,zp,'train');valid=representations(prefix,b,zp,'valid')
        xa=joined(X.iloc[a].copy(),train);xb=joined(X.iloc[b].copy(),valid);categorical(xa,xb,spec['categorical']);status(phase='training_tree',tag=tag)
        fitted=lgb.LGBMClassifier(**spec['parameters']);fitted.fit(xa,ctx.y.iloc[a],eval_set=[(xb,ctx.y.iloc[b])],eval_metric='auc',
            callbacks=[lgb.early_stopping(100,first_metric_only=True),lgb.log_evaluation(150)])
        p=fitted.predict_proba(xb)[:,1];fitted.booster_.save_model(str(model_path),num_iteration=fitted.best_iteration_)
        replay=lgb.Booster(model_file=str(model_path)).predict(xb);assert np.allclose(p,replay,rtol=0,atol=1e-12)
        pd.DataFrame(dict(client_id=ctx.index[b],target=ctx.y.iloc[b].to_numpy(),prediction=p)).to_csv(path,index=False)
        metrics=dict(auc=float(roc_auc_score(ctx.y.iloc[b],p)),best_iteration=int(fitted.best_iteration_),elapsed_seconds=round(time.time()-start,2),
            model_sha256=digest(model_path),prediction_sha256=digest(path),neural_encoder_sha256=digest(prefix),no_neural_retraining=True,saved_model_replay_passed=True)
        save_json(mp,metrics);print('Representation tree fit:',json.dumps(metrics),flush=True)
    metrics=read_json(mp);assert digest(path)==metrics['prediction_sha256'] and digest(model_path)==metrics['model_sha256']
    frame=pd.read_csv(path).set_index('client_id');assert frame.index.is_unique and len(frame)==len(b);frame=frame.loc[ctx.index[b]]
    assert np.array_equal(frame.target,ctx.y.iloc[b]);return frame.prediction.to_numpy()

def component(key,spec,rounds,weight,out,inputs,versions,y,train,test):
    sig=validate(spec);prefix=Path(sig['full_encoder']['path']);assert digest(prefix)==sig['full_encoder']['sha256']
    assert np.array_equal(np.load(BASE/'outputs/v157_attention_arrays/train/client_ids.npy',allow_pickle=False),train.index.to_numpy(dtype=str))
    assert np.array_equal(np.load(BASE/'outputs/v157_attention_arrays/test/client_ids.npy',allow_pickle=False),test.index.to_numpy(dtype=str))
    folder=out/f'{key}_features';train_z=representations(prefix,np.arange(len(train),dtype='int64'),folder,'train')
    test_z=representations(prefix,np.arange(len(test),dtype='int64'),folder,'test','test')
    xa=joined(train[sig['raw_columns']].copy(),train_z);xt=joined(test[sig['raw_columns']].copy(),test_z);categorical(xa,xt,spec['categorical'])
    path=out/f'{key}.txt';guard(out/f'{key}_configuration.json',dict(model=spec,rounds=rounds,inputs=inputs,versions=versions))
    if not path.exists():
        params=spec['parameters'].copy();params['n_estimators']=rounds;params.pop('early_stopping_rounds',None)
        fitted=lgb.LGBMClassifier(**params);fitted.fit(xa,y);fitted.booster_.save_model(str(path))
    model=lgb.Booster(model_file=str(path));assert model.current_iteration()==rounds and model.feature_name()==spec['columns']
    p=model.predict(xt);forecast=out/f'{key}_customer_forecasts.csv';pd.DataFrame(dict(client_id=test.index,prediction=p)).to_csv(forecast,index=False)
    entry=dict(kind='lightgbm',path=str(path.resolve()),sha256=digest(path),rounds=rounds,weight=weight,reuse_source=None,
        neural_embedding_feature_signature=sig,customer_forecasts=dict(path=str(forecast.resolve()),sha256=digest(forecast)),
        feature_metadata={r:dict(path=str((folder/f'{r}.npy.json').resolve()),sha256=digest(folder/f'{r}.npy.json')) for r in ['train','test']})
    return p,entry

def verify_component(spec,entry,prediction):
    sig=validate(spec);assert entry['neural_embedding_feature_signature']==sig and digest(Path(entry['path']))==entry['sha256']
    for info in entry['feature_metadata'].values():assert digest(Path(info['path']))==info['sha256']
    info=entry['customer_forecasts'];assert digest(Path(info['path']))==info['sha256']
    actual=pd.read_csv(info['path']).set_index('client_id').loc[prediction.index,'prediction'];assert np.allclose(actual,prediction.to_numpy(),rtol=0,atol=1e-12)
