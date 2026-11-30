"""Versioned production dispatch for validated invoice seasonal context."""
from pathlib import Path
import json,hashlib,argparse
BASE=Path(__file__).resolve().parent;OUT=BASE/'outputs/seasonal152_integration'
NAMES=['make_submission_best.py','full_model_cache.py','verify_latest_submission.py','summarize_local_search.py']
def sha(b):return hashlib.sha256(b).hexdigest()
def once(s,a,b):
    assert s.count(a)==1,(a,s.count(a));return s.replace(a,b)

def build(old):
    new={};s=old[NAMES[0]].decode('utf-8-sig').replace('\r\n','\n')
    anchor='    manifest=dict(source_candidate=source,source_sha256=digest(BASE/source),config=config,rounds=rounds,'
    block="    if any(m.get('seasonal_bag_signature') for m in models.values()):\n        from seasonal_bag_runtime_v152 import validated as validate_seasonal\n        code.append('seasonal_bag_runtime_v152.py')\n        for spec in models.values():\n            if spec.get('seasonal_bag_signature'):\n                sig=validate_seasonal(spec)\n                code.extend([sig['input_module']+'.py']+list(sig['dependency_code']))\n"
    s=once(s,anchor,block+anchor)
    anchor="        if spec.get('warm_bag_signature'):\n            from warm_bag_runtime_v144 import component"
    block="        if spec.get('seasonal_bag_signature'):\n            from seasonal_bag_runtime_v152 import component\n            pred,entry=component(key,spec,rounds[key],weights[key],out,manifest['inputs'],versions,y,train.index,test.index)\n            assert len(pred)==len(test) and np.isfinite(pred).all() and ((pred>=0)&(pred<=1)).all()\n            predictions[key]=pred\n            metadata_models[key]=entry\n            schemas[key]={}\n            predictions.reset_index().to_csv(out/'component_predictions.csv',index=False)\n            print(f'{key}: seasonal invoice forecasts completed',flush=True)\n            continue\n"
    s=once(s,anchor,block+anchor);new[NAMES[0]]=s.encode('utf-8')
    s=old[NAMES[1]].decode('utf-8-sig').replace('\r\n','\n')
    anchor="    if spec.get('warm_bag_signature'):"
    block="    if spec.get('seasonal_bag_signature'):\n        sig=spec['seasonal_bag_signature']\n        feature_files.extend(['seasonal_bag_runtime_v152.py',sig['input_module']+'.py']+list(sig['dependency_code']))\n"
    s=once(s,anchor,block+anchor)
    start=s.index('if any(m.get(field)!=spec.get(field) for field in [');end=s.index(']):',start)
    assert 'seasonal_bag_signature' not in s[start:end]
    s=s[:end]+",'seasonal_bag_signature'"+s[end:];new[NAMES[1]]=s.encode('utf-8')
    s=old[NAMES[2]].decode('utf-8-sig').replace('\r\n','\n')
    anchor="        if cfg['models'][key].get('warm_bag_signature'):"
    block="        if cfg['models'][key].get('seasonal_bag_signature'):\n            from seasonal_bag_runtime_v152 import verify_component\n            verify_component(cfg['models'][key],model,components[key])\n            sig=cfg['models'][key]['seasonal_bag_signature']\n            for name in ['seasonal_bag_runtime_v152.py',sig['input_module']+'.py']+list(sig['dependency_code']):\n                assert manifest['code'][name]==hashlib.sha256((BASE/name).read_bytes()).hexdigest()\n"
    s=once(s,anchor,block+anchor);new[NAMES[2]]=s.encode('utf-8')
    s=old[NAMES[3]].decode('utf-8-sig').replace('\r\n','\n')
    start=s.index('    for number,label in [(95,');end=s.index(']:',start);s=s[:end]+",(152,'逐张账单季节对照')"+s[end:]
    s=once(s,'for number in '+str(list(range(95,149)))+':','for number in '+str(list(range(95,153)))+':');new[NAMES[3]]=s.encode('utf-8')
    for p,b in new.items():compile(b,p,'exec')
    return new

def main(apply):
    OUT.mkdir(parents=True,exist_ok=True);receipt=OUT/'applied.json'
    if receipt.exists():
        info=json.loads(receipt.read_text(encoding='utf-8'));assert all(sha((BASE/p).read_bytes())==h for p,h in info['after'].items());return
    old={p:(BASE/p).read_bytes() for p in NAMES};new=build(old);preview=OUT/'preview';preview.mkdir(exist_ok=True)
    for p,b in new.items():(preview/p).write_bytes(b)
    info=dict(before={p:sha(b) for p,b in old.items()},after={p:sha(b) for p,b in new.items()},implementation_sha256=sha(Path(__file__).read_bytes()))
    (OUT/'preview.json').write_text(json.dumps(info,indent=2),encoding='utf-8')
    if not apply:print('Seasonal invoice inference preview compiled; active sources unchanged.',flush=True);return
    assert json.loads((BASE/'outputs/v152_search/report.json').read_text(encoding='utf-8'))['promoted']
    assert json.loads((BASE/'outputs/continuous_search/seasonal152_preflight.json').read_text(encoding='utf-8'))['passed']
    before=OUT/'before';before.mkdir(exist_ok=True)
    for p,b in old.items():
        if (before/p).exists():assert (before/p).read_bytes()==b
        else:(before/p).write_bytes(b)
    for p,b in new.items():(BASE/p).write_bytes(b)
    receipt.write_text(json.dumps(info,indent=2),encoding='utf-8')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--apply',action='store_true');main(parser.parse_args().apply)
