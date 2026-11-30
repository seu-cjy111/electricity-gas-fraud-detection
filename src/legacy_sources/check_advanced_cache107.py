"""Old model cache compatibility and new advanced-signature isolation."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/'.packages'))
from v18_support import BASE,read_json,clone,save_json,digest
from full_model_cache import find_model
meta=read_json('outputs/submission_v104/submission_metadata.json');m=read_json('outputs/submission_v104/training_manifest.json')
rows=[]
for key in ['v88_lgb_persistent_usage','v104_structural_bag']:
    spec=meta['config']['models'][key];rounds=meta['models'][key]['rounds']
    found=find_model(spec,rounds,m['inputs'],m['versions'])
    assert found and digest(Path(found['path']))==meta['models'][key]['sha256']
    stale=clone(spec);stale['advanced_bag_signature']={'input_module':'bill_window_inputs_v104','dependency_code':{},'invalid':'must reject'}
    assert find_model(stale,rounds,m['inputs'],m['versions']) is None
    rows.append(dict(model=key,reuse_matches=True,new_signature_isolated=True))
latest=read_json('latest_submission.json');folder=BASE/Path(latest['file']).parent
if (folder/'submission_metadata.json').exists():
    current=read_json(folder/'submission_metadata.json');manifest=read_json(folder/'training_manifest.json')
    for key,spec in current['config']['models'].items():
        if current['config']['weights'][key]<=0 or not spec.get('advanced_bag_signature'):continue
        rounds=current['models'][key]['rounds'];assert find_model(spec,rounds,manifest['inputs'],manifest['versions'])
        for field in ['data','temperature','mode']:
            stale=clone(spec)
            if field=='data':stale['advanced_bag_signature']['train_manifest']['cache_sha256']='0'*64
            elif field=='temperature':stale['advanced_bag_signature']['temperature']=2.
            else:stale['advanced_bag_signature']['mode']='pairwise' if spec['advanced_bag_signature']['mode']!='pairwise' else 'coverage'
            assert find_model(stale,rounds,manifest['inputs'],manifest['versions']) is None
        rows.append(dict(model=key,new_positive_reuse=True,stale_data_temperature_mode_rejected=True))
save_json('outputs/continuous_search/advanced_cache107_preflight.json',dict(passed=True,checks=rows,cache_sha256=digest(BASE/'full_model_cache.py')))
print('Advanced cache identity and historical reuse checks passed.',flush=True)
