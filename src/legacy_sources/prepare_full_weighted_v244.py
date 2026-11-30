"""Prepare full weighted244 network only after the separate exporter has passed validation gates."""
from pathlib import Path
import sys,subprocess
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/'.packages'))
import numpy as np
from v18_support import read_json,digest
from fast_goss_search_v139 import guard
from verified_cached_weights_v225 import load

def ensure(out):
    out=Path(out);source=BASE/'outputs/submission_v222/full_tabm';folder=out/'full_neural'
    folder.mkdir(parents=True,exist_ok=True)
    report=read_json('outputs/v244_frozen_readout/report.json')
    assert report['validated_positive']
    m=read_json(source/'input_manifest.json');metric=read_json(source/'metrics.json')
    assert metric['no_test_labels'] and digest(source/'full.pt')==metric['model_sha256']
    ids=np.load(m['files']['train_ids']['path']);y=np.load(m['files']['train_y']['path'])
    w,ref=load('full_train',ids,y,np.array([],dtype=str))
    path=folder/'training_weights.npy'
    if path.exists():assert np.array_equal(np.load(path),w)
    else:np.save(path,w,allow_pickle=False)
    config=dict(tag='full_train',folder=str(folder.resolve()),source_folder=str(source.resolve()),source_model='full.pt',
        source_model_sha256=metric['model_sha256'],input_manifest_sha256=digest(source/'input_manifest.json'),
        preprocessing_sha256=digest(source/'preprocessing.json'),weights_sha256=digest(path),weights_manifest_sha256=ref,
        parameters=read_json('outputs/v243_weighted_tabm/plan.json')['parameters'],
        source_training_contract_sha256=digest(source/'training_contract.json'))
    guard(folder/'training_configuration.json',config)
    if not(folder/'metrics.json').exists():
        subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',
            str(BASE/'weighted_tabm_full_worker_v244.py'),'--config',str(folder/'training_configuration.json')],
            cwd=BASE,check=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    metric=read_json(folder/'metrics.json');assert digest(folder/'best.pt')==metric['model_sha256']
    if not(out/'full_features/heads/manifest.json').exists():
        subprocess.run(['C:/Users/86158/anaconda3/envs/calculate/python.exe','-u','-X','utf8',
            str(BASE/'extract_full_weighted_v244.py'),'--tag','full_train'],cwd=BASE,check=True,
            creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
