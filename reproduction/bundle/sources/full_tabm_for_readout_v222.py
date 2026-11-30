"""Full frozen features; reuse219 full encoder if available, otherwise require positive222."""
from pathlib import Path
from types import SimpleNamespace
import sys,gc,importlib,subprocess
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from v18_support import read_json,digest
from fast_goss_search_v139 import guard,hash_array,hash_ids
import embedding_tree_runtime_v159 as neural
def ensure_encoder(out,status):
    old=BASE/'outputs/submission_v219/full_model'
    if (old/'metrics.json').exists():
        m=read_json(old/'metrics.json');assert digest(old/'full.pt')==m['model_sha256'] and digest(old/'customer_forecasts.csv')==m['prediction_sha256'];assert read_json(old/'training_contract.json')['cv_worker_sha256']==digest(BASE/'tabm_worker_v219.py');status('reusing_completed219_full_encoder');return old
    assert not(old/'training_contract.json').exists(),'219 full training already started; wait for it instead of duplicating.'
    reportpath=BASE/'outputs/v222_tabm_readout/report.json';assert read_json(reportpath)['validated_positive'] and read_json('outputs/v222_tabm_readout/independent_check.json')['validated_positive'];folder=out/'full_tabm';folder.mkdir(exist_ok=True);selectionpath=BASE/'outputs/submission_v205/full_selection.json';selection=read_json(selectionpath);assert selection['full_training_only'] and all(digest(t['path'])==t['sha256'] for t in selection['teachers']);raw=selection['retained'];original=read_json('outputs/v174_search/predeclared_plan.json')['model'];manifestpath=folder/'input_manifest.json'
    if not manifestpath.exists():
        status('preparing_full_encoder_inputs')
        from make_submission_v7 import full_features
        train,y=full_features('train');test,_=full_features('test');ti=train.index.to_numpy(dtype=str);vi=test.index.to_numpy(dtype=str);assert np.array_equal(ti,np.load(BASE/'outputs/v157_attention_arrays/train/client_ids.npy')) and np.array_equal(vi,np.load(BASE/'outputs/v157_attention_arrays/test/client_ids.npy')) and np.array_equal(y,np.load(BASE/'outputs/v157_attention_arrays/train/labels.npy'));ctx=SimpleNamespace(index=train.index.append(test.index),X=pd.concat([train,test]));ctx.load_features=lambda:ctx.X;del train,test;gc.collect()
        from new_rounds_v46_support import load_pool
        load_pool(ctx)
        for module in ['window_client_features_v102','monthly_profile_features_v148','cross_fuel_monthly_v174']:ctx.X=ctx.X.join(importlib.import_module(module).additions(),validate='one_to_one')
        core_sha=hash_array(ctx.X.loc[ti,original['neural_embedding_feature_signature']['raw_columns']].to_numpy());assert core_sha=='3bb9297284832e77c0a12de1b6a1c0f35f459a8963b507ff82532b8293a5427d';matrix=ctx.X[raw].copy();ctx.X=None;gc.collect();entry=read_json('outputs/submission_v166/submission_metadata.json')['models']['v159_neural_representation_lgb']['feature_metadata'];assert all(digest(m['path'])==m['sha256'] for m in entry.values());checkpoint=BASE/'outputs/submission_v157/v157_attention_bag/full.pt';assert digest(checkpoint)=='02b17697c2becbd8e6a8f9eafe6deab97a26de59729d0a44d7de9c1ef0a7c6e7';cache=Path(entry['train']['path']).parent;files={}
        for role,ids in [('train',ti),('test',vi)]:
            z=neural.representations(checkpoint,np.arange(len(ids),dtype='int64'),cache,role,role);frame=neural.joined(matrix.loc[ids].copy(),z);arrays=dict(x=frame.to_numpy(dtype='float64'),ids=ids)
            if role=='train':arrays['y']=np.asarray(y,dtype='int8')
            for name,arr in arrays.items():
                p=folder/f'{role}_{name}.npy'
                if p.exists():assert np.array_equal(np.load(p),arr,equal_nan=True) if arr.dtype.kind!='U' else np.array_equal(np.load(p),arr)
                else:np.save(p,arr,allow_pickle=False)
                files[f'{role}_{name}']=dict(path=str(p.resolve()),sha256=digest(p),shape=list(arr.shape))
            del frame,z,arrays;gc.collect()
        del matrix,y;gc.collect();guard(manifestpath,dict(columns=raw+neural.LATENT,categorical=original['categorical'],files=files,core_matrix_sha256=core_sha,training_ids_sha256=hash_ids(ti),query_ids_sha256=hash_ids(vi),old_encoder_sha256=digest(checkpoint),selection_sha256=digest(selectionpath),no_test_labels=True))
    plan=read_json('outputs/v219_tabm/plan.json');epochs=[read_json(BASE/f'outputs/v219_tabm/fold_{i}/metrics.json')['best_epoch'] for i in range(1,6)];config=dict(folder=str(folder.resolve()),tag='full',validation_round=222,epochs=int(np.median(epochs)),epochs_by_fold=epochs,report_sha256=digest(reportpath),selection_sha256=digest(selectionpath),input_manifest_sha256=digest(manifestpath),**plan['parameters']);guard(out/'source_encoder_configuration.json',config);status('training_full_tabm_for_validated222',epochs=config['epochs']);subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',str(BASE/'tabm_full_worker_v219.py'),'--config',str(out/'source_encoder_configuration.json')],cwd=BASE,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0));return folder
