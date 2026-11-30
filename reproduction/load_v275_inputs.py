"""Access every original275 input contract, using only rebuilt local blocks.

Run in the feature environment. IDs are indices, never model predictors.
The training supervised representations are for exact275 replay: they cannot
be reused for an independent benchmark split without training-fold encoders.
"""
from pathlib import Path
import json


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


def load_branch(work,branch,role='train',corrected_test=None):
    import numpy as np
    import pandas as pd
    from customer_store import CustomerStore
    w=Path(work);assert role in ['train','test']
    contracts=read(w/'frozen_assets/outputs/v275_strict_audit_20261126/branches.json')
    b=next(v for v in contracts if v['branch']==branch)
    ids=pd.read_csv(w/role/f'client_{role}.csv',usecols=['client_id']).client_id.to_numpy()
    labels=pd.read_csv(w/'train/client_train.csv',usecols=['client_id','target']).set_index('client_id')['target'] if role=='train' else None
    if b['rows_level']=='bill_then_customer_aggregation':
        group={'v89_bill_maximum':'bill89','v98_bag_input':'neighbor98','v101_bag_input':'window101','v103_structural_bag':'window101','v122_extension_bag':'attention157','v144_warm_bag':'attention157'}[branch]
        folder=w/'rebuilt_bill_inputs'/group/role;m=read(folder/'manifest.json')
        return dict(features=np.load(folder/'features.npy',mmap_mode='r'),selected_column_indices=[m['columns'].index(c) for c in b['columns']],
            columns=b['columns'],lookup=np.load(folder/'lookup.npy',mmap_mode='r'),client_ids=ids,y=labels,row_level='bill',label_level='customer')
    if branch=='v275_leaf_logistic':
        import joblib
        import lightgbm as lgb
        tree=next(v for v in contracts if v['branch']=='v275_leaf_head_tree_input')
        x,y=load_branch(w,tree['branch'],role,corrected_test=True)
        model=lgb.Booster(model_file=str(w/'frozen_assets/outputs/submission_v244/full_readout.txt'))
        cats=[d['name'] for d in read(w/'frozen_assets/outputs/submission_v222/full_tabm/preprocessing.json')['categorical']]
        for c,levels in zip(cats,model.pandas_categorical):x[c]=pd.Categorical(x[c],categories=levels)
        leaf=model.predict(x,pred_leaf=True,num_threads=2).astype('int32')
        bundle=joblib.load(w/'frozen_assets/outputs/submission_v275_exploratory/full_leaf_head.joblib')
        return bundle['encoder'].transform(leaf),y
    if corrected_test is None:corrected_test=branch in ['v275_leaf_head_tree_input']
    columns=b['columns'];plain=[c for c in columns if not c.startswith(('TabM222_','TabM224_','TabM244_'))]
    frame=CustomerStore(w).materialize(role,plain,corrected_test=corrected_test)
    neural=[c for c in columns if c not in plain]
    if neural:
        kind='tabm244' if branch in ['v244_readout','v275_leaf_head_tree_input'] else 'tabm222'
        variant=role+('_corrected' if role=='test' and corrected_test else '')
        folder=w/'rebuilt_representations'/kind/variant
        pool=np.load(folder/'pool.npy',mmap_mode='r');heads=np.load(folder/'heads.npy',mmap_mode='r')
        values=np.concatenate([pool,heads],axis=1)[:,:len(neural)]
        frame=pd.concat([frame,pd.DataFrame(values,index=frame.index,columns=neural)],axis=1)
        # These readout contracts were built from float32 source arrays.
        frame=frame.astype('float32')
    return frame[columns],labels.reindex(frame.index) if labels is not None else None
