"""Verify saved submission provenance and all prior result hashes without model training."""
import argparse
import hashlib
import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def read(path):
    return json.loads((BASE/path).read_text(encoding='utf-8'))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--round',type=int,required=True)
    args = parser.parse_args()
    assert args.round>=18
    number = args.round
    root = BASE/f'outputs/submission_v{number}'
    assert root.resolve().is_relative_to(BASE.resolve())
    meta = read(root/'submission_metadata.json')
    manifest = read(root/'training_manifest.json')
    verified = read(root/'verification.json')
    cfg = read(f'v{number}_candidate_config.json')
    runner = read(f'outputs/v{number}_search/runner_manifest.json')
    prior = read('outputs/pairwise_integration77/before_manifest.json')['preserved_results'].copy()
    for path, sha in runner['preserved_files'].items():
        if path in prior:
            assert prior[path]==sha
        prior[path] = sha
    assert all(digest(BASE/p)==sha for p,sha in prior.items())
    assert meta['config']==manifest['config']==cfg
    assert meta['source_candidate']==f'v{number}_candidate_config.json'
    assert manifest['source_sha256']==digest(BASE/meta['source_candidate'])
    assert all(digest(BASE/p)==sha for p,sha in manifest['code'].items())
    file = root/f'submission_v{number}.csv'
    assert digest(file)==meta['sha256']==verified['sha256']
    assert verified['rows']==58069 and verified['component_blend_recomputed']
    assert verified['all_test_clients_present'] and verified['models_hash_checked']
    assert not verified['uploaded_by_agent'] and meta['uploaded'] is False
    assert set(meta['models'])=={k for k,w in cfg['weights'].items() if w>0}
    reused = sum(bool(m['reuse_source']) for m in meta['models'].values())
    result = dict(file=file.relative_to(BASE).as_posix(),sha256=meta['sha256'],
        mean_auc=meta['source_cv_mean_auc'],fresh_auc=meta['source_alternative_split_auc'],
        old_results_verified=len(prior),old_results_unchanged=True,
        inference_code_unchanged=True,full_models=len(meta['models']),
        reused_full_models=reused,new_full_models=len(meta['models'])-reused,
        verification_sha256=digest(root/'verification.json'),uploaded_by_agent=False)
    (root/'history_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(result)


if __name__=='__main__':
    main()
