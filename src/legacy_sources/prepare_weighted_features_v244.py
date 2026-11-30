"""Reuse completed243 neural fits; prepare missing splits only for the new tree experiment."""
from pathlib import Path
import sys,subprocess
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
from v18_support import read_json,digest
from fast_goss_search_v139 import guard,hash_ids
from verified_cached_weights_v225 import load

def ensure(ctx,tag):
    a,b=ctx.fresh if tag=='seed2027' else ctx.folds[int(tag[5:])-1]
    folder=BASE/'outputs/v243_weighted_tabm'/tag
    folder.mkdir(exist_ok=True)
    source=BASE/'outputs/v219_tabm'/tag
    m=read_json(source/'input_manifest.json')
    assert m['training_ids_sha256']==hash_ids(ctx.index[a]) and m['query_ids_sha256']==hash_ids(ctx.index[b])
    w,ref=load(tag,ctx.index[a],ctx.y.iloc[a].to_numpy(),ctx.index[b])
    path=folder/'training_weights.npy'
    if path.exists():assert np.array_equal(np.load(path),w)
    else:np.save(path,w,allow_pickle=False)
    sm=read_json(source/'metrics.json')
    assert digest(source/'best.pt')==sm['model_sha256']
    params=read_json('outputs/v243_weighted_tabm/plan.json')['parameters']
    config=dict(tag=tag,folder=str(folder.resolve()),source_folder=str(source.resolve()),source_model='best.pt',
        source_model_sha256=sm['model_sha256'],input_manifest_sha256=digest(source/'input_manifest.json'),
        preprocessing_sha256=digest(source/'preprocessing.json'),weights_sha256=digest(path),
        weights_manifest_sha256=ref,parameters=params)
    guard(folder/'training_configuration.json',config)
    if not(folder/'metrics.json').exists():
        subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',
            str(BASE/'weighted_tabm_worker_v243.py'),'--config',str(folder/'training_configuration.json')],
            cwd=BASE,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    receipt=read_json(folder/'metrics.json')
    assert digest(folder/'best.pt')==receipt['model_sha256']
    target=BASE/'outputs/v244_weighted_features'/tag
    if not(target/'heads/manifest.json').exists():
        subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',
            str(BASE/'extract_weighted_tabm_features_v244.py'),'--tag',tag],cwd=BASE,check=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    return target
