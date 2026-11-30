"""Run original frozen275 models on reconstructed inputs. No fit/train calls."""
from pathlib import Path
import argparse
import gc
import hashlib
import json
import os
import sys
import time


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--groups',nargs='+',choices=['core','late','readouts','leaf'],default=['core','late','readouts','leaf'])
    a=ap.parse_args();w=a.work.resolve();here=Path(__file__).resolve().parent;old=Path(read(w/'bootstrap_manifest.json')['workspace'])
    sys.path=[str(w),str(here),str(old/'.packages')]+sys.path
    sys.dont_write_bytecode=True;os.chdir(w)
    def guard(event,args):
        if event!='open' or not args or isinstance(args[0],int):return
        try:p=Path(args[0]).resolve()
        except (TypeError,ValueError,OSError):return
        if p.is_relative_to(old/'outputs') and not p.is_relative_to(w):
            if p.suffix in ['.py','.pyc'] and p.is_relative_to(here):return
            raise RuntimeError('Historical feature/forecast read forbidden: '+str(p))
    sys.addaudithook(guard)
    import numpy as np
    import pandas as pd
    import lightgbm as lgb
    from scipy.special import expit
    from customer_store import CustomerStore
    pd.set_option('compute.use_numexpr',False)
    assets=w/'frozen_assets';manifest=read(assets/'manifest.json')
    def asset(path):
        p=Path(path)
        key=Path(*p.parts[p.parts.index('outputs'):]).as_posix() if p.is_absolute() else p.as_posix()
        ref=manifest['files'][key];p=w/ref['path']
        assert hashlib.sha256(p.read_bytes()).hexdigest()==ref['sha256'];return p
    metadata=read(asset('outputs/submission_v166/submission_metadata.json'))
    assert np.__version__=='2.3.5' and pd.__version__=='2.3.3'
    assert lgb.__version__==metadata['versions']['lightgbm']
    schema=read(asset('outputs/submission_v166/categorical_schema.json'))
    branches=read(asset('outputs/v275_strict_audit_20261126/branches.json'))
    bykey={b['branch']:b for b in branches};store=CustomerStore(w)
    ids=pd.read_csv(w/'test/client_test.csv',usecols=['client_id']).client_id.to_numpy()
    out=w/'frozen_predictions';out.mkdir(exist_ok=True);np.save(out/'client_ids.npy',ids.astype('U'))
    def update(key,stage):
        v=dict(phase='frozen_prediction',branch=key,stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'))
        (w/'raw_build_progress.json').write_text(json.dumps(v),encoding='utf-8');print(json.dumps(v),flush=True)
    def inputs(b,corrected=False):
        columns=b['columns'];plain=[c for c in columns if not c.startswith(('TabM222_','TabM224_','TabM244_'))]
        frame=store.materialize('test',plain,corrected_test=corrected)
        neural=[c for c in columns if c not in plain]
        if neural:
            kind='tabm244' if b['branch'] in ['v244_readout','v275_leaf_head_tree_input'] else 'tabm222'
            folder=w/'rebuilt_representations'/kind/('test_corrected' if corrected else 'test')
            pool=np.load(folder/'pool.npy',mmap_mode='r');heads=np.load(folder/'heads.npy',mmap_mode='r')
            values=np.concatenate([pool,heads],axis=1)[:,:len(neural)]
            frame=pd.concat([frame,pd.DataFrame(values,index=frame.index,columns=neural)],axis=1)
        assert set(frame)==set(columns);return frame[columns]
    def model_predict(b,frame,spec=None):
        kind=b['kind'];path=asset(b['model_path']);spec=spec or {}
        if kind=='lightgbm':
            model=lgb.Booster(model_file=str(path));cats=spec.get('categorical',b.get('categorical',[]))
            if model.pandas_categorical and not cats and b['branch'].endswith('_readout'):
                cats=[d['name'] for d in read(asset('outputs/submission_v222/full_tabm/preprocessing.json'))['categorical']]
            if model.pandas_categorical:
                assert len(cats)==len(model.pandas_categorical),(b['branch'],len(cats),len(model.pandas_categorical))
                for c,levels in zip(cats,model.pandas_categorical):frame[c]=pd.Categorical(frame[c],categories=levels)
            raw=spec.get('prediction_transform')=='sigmoid_of_raw_margin' or b['branch']=='pairwise_lgb_auc_v1'
            p=model.predict(frame,raw_score=raw,num_threads=4);return expit(p) if raw else p
        if kind=='catboost':
            import catboost
            assert catboost.__version__==metadata['versions']['catboost']
            model=catboost.CatBoostClassifier();model.load_model(str(path))
            for j in model.get_cat_feature_indices():
                c=frame.columns[j];frame[c]=frame[c].fillna(-999).astype('int64').astype(str)
            return model.predict_proba(frame,thread_count=4)[:,1]
        if kind=='xgboost':
            import xgboost as xgb
            assert xgb.__version__==metadata['versions']['xgboost']
            for c,levels in schema[b['branch']].items():
                # The original XGBoost path deliberately used string categories.
                # Numeric values against that string vocabulary become missing.
                values=frame[c].fillna(-999).astype('int64').astype(str) if levels and isinstance(levels[0],str) else frame[c]
                frame[c]=pd.Categorical(values,categories=levels)
            model=xgb.Booster();model.load_model(str(path));model.set_param({'nthread':4})
            return model.predict(xgb.DMatrix(frame,enable_categorical=True))
        raise ValueError((b['branch'],kind))
    def save(key,func):
        path=out/(key+'.npy')
        if path.exists():return
        update(key,'computing');p=np.asarray(func(),dtype='float64')
        assert p.shape==(58069,) and np.isfinite(p).all()
        np.save(path,p,allow_pickle=False);update(key,'complete');gc.collect()
    def bill_prediction(b):
        key=b['branch'];entry=metadata['models'][key]
        group={'v89_bill_maximum':'bill89','v98_bag_input':'neighbor98','v101_bag_input':'window101','v103_structural_bag':'window101','v122_extension_bag':'attention157','v144_warm_bag':'attention157'}[key]
        folder=w/'rebuilt_bill_inputs'/group/'test';m=read(folder/'manifest.json')
        raw=np.load(folder/'features.npy',mmap_mode='r');lookup=np.load(folder/'lookup.npy',mmap_mode='r')
        cid=np.empty(len(raw),dtype='int32');slot=np.empty(len(raw),dtype='int16')
        rows,slots=np.nonzero(lookup>=0);pos=lookup[rows,slots];cid[pos]=rows;slot[pos]=slots
        columns=b['columns'];take=[m['columns'].index(c) for c in columns]
        model=lgb.Booster(model_file=str(asset(b['model_path'])));parts=[]
        for start in range(0,len(raw),100000):
            frame=pd.DataFrame(raw[start:start+100000][:,take],columns=columns)
            if model.pandas_categorical:
                cats=entry.get('bill_categorical_features',metadata['config']['models'][key]['categorical'])
                for c,levels in zip(cats,model.pandas_categorical):frame[c]=pd.Categorical(frame[c],categories=levels)
            parts.append(model.predict(frame,raw_score=key!='v89_bill_maximum',num_threads=4))
        p=np.concatenate(parts)
        if key=='v89_bill_maximum':
            from bill_level_runtime_v89 import aggregate
            return aggregate(p,cid,slot,len(ids))['maximum']
        signature=next(entry[n] for n in entry if n.endswith('_signature'))
        if key=='v144_warm_bag':
            from refined_bag_objective_v129 import risk
        else:
            from structural_bag_objectives_v103 import risk
        return risk(p,cid,len(ids),entry['bag_base_margin'],signature['temperature'],signature.get('mode','coverage'),fuel=raw[:,m['columns'].index('fuel')].astype('int32'))
    if 'core' in a.groups:
        for b in branches:
            if b['role']!='positive_weight_core196_ancestor':continue
            key=b['branch'];spec=metadata['config']['models'][key]
            save(key,lambda b=b,spec=spec:bill_prediction(b) if b['rows_level']=='bill_then_customer_aggregation' else model_predict(b,inputs(b),spec))
        for key in ['v161_representation_leaves127','v148_monthly_lgb','v159_neural_representation_lgb','v142_balanced_leaves63']:
            b=bykey[key];save(key+'_corrected',lambda b=b,key=key:model_predict(b,inputs(b,True),metadata['config']['models'][key]))
    if 'late' in a.groups:
        for key,v,file in [('v175_conditional',175,'conditional_configuration.json'),('v180_conditional',180,'conditional_configuration.json')]+[(f'v{v}',v,'candidate_configuration.json') for v in [200,204,207,210,212]]:
            b=bykey[key];cfg=read(asset(f'outputs/submission_v{v}/{file}'))
            save(key,lambda b=b,cfg=cfg:model_predict(b,inputs(b),cfg['model']))
    if 'readouts' in a.groups:
        for v in [222,225,226,244]:
            b=bykey[f'v{v}_readout'];cfg=read(asset(f'outputs/submission_v{v}/candidate_configuration.json'))
            spec=cfg.get('model',{})
            save(b['branch'],lambda b=b,spec=spec:model_predict(b,inputs(b),spec))
            if v!=222:save(b['branch']+'_corrected',lambda b=b,spec=spec:model_predict(b,inputs(b,True),spec))
    if 'leaf' in a.groups:
        def leaf():
            import joblib
            from threadpoolctl import threadpool_limits
            b=bykey['v275_leaf_head_tree_input'];frame=inputs(b,True)
            tree=lgb.Booster(model_file=str(asset(b['model_path'])))
            cats=[d['name'] for d in read(asset('outputs/submission_v222/full_tabm/preprocessing.json'))['categorical']]
            for c,levels in zip(cats,tree.pandas_categorical):frame[c]=pd.Categorical(frame[c],categories=levels)
            leaf=tree.predict(frame,pred_leaf=True,num_threads=2).astype('int32')
            bundle=joblib.load(asset(bykey['v275_leaf_logistic']['model_path']))
            with threadpool_limits(limits=2):return bundle['classifier'].predict_proba(bundle['encoder'].transform(leaf))[:,1]
        save('v275_leaf',leaf)


if __name__=='__main__':main()
