"""Reuse exact verified component forecasts, independent of ensemble weights."""
from pathlib import Path
import copy,json,hashlib
import numpy as np
import pandas as pd
from full_model_cache import find_model
from blend_methods_v12 import combine
BASE=Path(__file__).resolve().parent
_SOURCES={}
def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def source(path):
    path=Path(path).resolve()
    if str(path) in _SOURCES:return _SOURCES[str(path)]
    root=path.parent;verified=root/'verification.json'
    if not verified.exists():return None
    meta=read(path);checked=read(verified);manifest=read(root/'training_manifest.json')
    output=Path(meta['output']).resolve()
    if not output.is_relative_to(BASE.resolve()):return None
    assert sha(output)==meta['sha256']==checked['sha256']
    assert checked['component_blend_recomputed'] and checked['models_hash_checked'] and checked['rows']==58069
    frame=pd.read_csv(root/'component_predictions.csv',float_precision='round_trip').set_index('client_id')
    public=pd.read_csv(output,float_precision='round_trip');assert frame.index.is_unique and len(frame)==58069
    ordered=frame.loc[public.client_id,list(meta['weights'])]
    reconstructed=combine(ordered.to_numpy(),list(meta['weights'].values()),meta['blend_method'])
    assert np.allclose(reconstructed,public.target,rtol=0,atol=1e-12)
    schema=read(root/'categorical_schema.json')
    value=dict(meta=meta,manifest=manifest,frame=frame,schema=schema,component_sha256=sha(root/'component_predictions.csv'),metadata_sha256=sha(path),verification_sha256=sha(verified))
    _SOURCES[str(path)]=value
    return value


def reuse(spec,rounds,weight,out,inputs,versions,test_index):
    cached=find_model(spec,rounds,inputs,versions,exclude=out)
    if cached is None:return None
    recorded=source(cached['source_metadata'])
    if recorded is None:return None
    key=cached['source_model_key'];meta=recorded['meta'];manifest=recorded['manifest']
    if meta.get('config',{}).get('models',{}).get(key)!=spec:return None
    if manifest['inputs']!=inputs or manifest['versions']!=versions:return None
    entry=meta['models'][key]
    assert entry['rounds']==rounds and sha(entry['path'])==entry['sha256']==cached['sha256']
    frame=recorded['frame'];assert len(test_index)==len(frame) and test_index.is_unique
    prediction=frame.loc[test_index,key].to_numpy(dtype='float64')
    assert np.isfinite(prediction).all() and ((prediction>=0)&(prediction<=1)).all()
    entry=copy.deepcopy(entry);entry['weight']=weight
    entry['reuse_source']={**cached,'prediction_reused':True,'source_component_sha256':recorded['component_sha256'],'source_metadata_sha256':recorded['metadata_sha256'],'source_verification_sha256':recorded['verification_sha256']}
    return prediction,entry,copy.deepcopy(recorded['schema'].get(key,{}))
