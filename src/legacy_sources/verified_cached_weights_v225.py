"""Verify and reuse cached204 inner-OOF weights; never fit another teacher."""
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
from sklearn.model_selection import StratifiedKFold
from v18_support import read_json,digest
from fast_goss_search_v139 import hash_ids,hash_array
def load(tag,ids,labels,queryids):
    ids=pd.Index(ids);y=np.asarray(labels);root=BASE/'outputs/v204_hard_weights'/tag;c=read_json(root/'configuration.json');assert c['outer_train_ids_sha256']==hash_ids(ids) and c['outer_query_ids_sha256']==hash_ids(queryids) and c['outer_train_labels_sha256']==hash_array(y);m=read_json(root/'manifest.json');assert m['no_outer_query_labels_used'] and digest(root/'training_weights.csv')==m['weights_sha256'];frame=pd.read_csv(root/'training_weights.csv',float_precision='round_trip').set_index('client_id');assert frame.index.is_unique and len(frame)==len(ids);frame=frame.loc[ids];assert np.array_equal(frame.target,y)
    for i,(a,b) in enumerate(StratifiedKFold(2,shuffle=True,random_state=204).split(np.arange(len(y)),y),1):
        ref=m['teachers'][i-1];cfg=read_json(root/f'teacher_{i}_configuration.json');assert cfg['train_ids_sha256']==hash_ids(ids[a]) and cfg['query_ids_sha256']==hash_ids(ids[b]) and cfg['train_labels_sha256']==hash_array(y[a]);assert digest(ref['model'])==ref['model_sha256'] and digest(ref['prediction'])==ref['prediction_sha256'];assert np.all(frame.teacher_holdout_fold.to_numpy()[b]==i)
    negative=y==0;w=np.ones(len(y));raw=.5+1.5*frame.negative_percentile.to_numpy()[negative]**2;w[negative]=raw/raw.mean();assert np.allclose(w,frame.weight.to_numpy(),rtol=0,atol=1e-12);return w,digest(root/'manifest.json')
