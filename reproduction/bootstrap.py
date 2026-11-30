"""Build a fresh isolated project from platform CSVs and pinned source/config assets.

No historical .pkl/.npy feature cache is copied. Raw files are immutable hard links
where supported (or copied), and all generated material goes into the fresh workdir.
"""
from pathlib import Path
import argparse
import hashlib
import json
import os
import shutil

HERE=Path(__file__).resolve().parent


def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workspace',type=Path,help='Development-only source workspace; omit for the portable bundle.')
    ap.add_argument('--bundle',type=Path,default=HERE/'bundle')
    ap.add_argument('--raw',type=Path,required=True)
    ap.add_argument('--work',type=Path,required=True)
    args=ap.parse_args();portable=args.workspace is None
    root=args.bundle.resolve() if portable else args.workspace.resolve();raw=args.raw.resolve();work=args.work.resolve()
    assert work!=root and work!=raw and not work.exists(),'Choose a new work directory.'
    assert shutil.disk_usage(work.parent).free>6*2**30,'Less than 6 GiB free; choose a drive with more free space.'
    if portable:
        bundle_manifest=json.loads((root/'bundle_manifest.json').read_text(encoding='utf-8'))
        assert all(sha(root/name)==ref['sha256'] for name,ref in bundle_manifest['files'].items()),'Frozen bundle checksum mismatch.'
    work.mkdir(parents=True)
    original=root/'sources' if portable else root/'outputs/v275_strict_audit_20261126/source_snapshot'
    sources=[]
    for p in original.glob('*.py'):
        shutil.copy2(p,work/p.name);sources.append(dict(name=p.name,sha256=sha(p)))
    shutil.copy2(HERE/'precision_compat.py',work/'precision_compat.py')
    config_root=root/'configs' if portable else root
    for name in ['v7_candidate_config.json','v22_candidate_config.json','v122_candidate_config.json','v157_candidate_config.json']:
        if (config_root/name).exists():shutil.copy2(config_root/name,work/name)
    vendor=work/'.torch_packages219';vendor.mkdir()
    vendor_source=root/'vendor' if portable else root/'.torch_packages219'
    for name in ['tabm.py','rtdl_num_embeddings.py']:
        shutil.copy2(vendor_source/name,vendor/name)
    if portable:
        shutil.copytree(root/'frozen_assets',work/'frozen_assets')
        contract=json.loads((root/'raw_input_contract.json').read_text(encoding='utf-8'))
    inputs=[]
    for role in ['train','test']:
        (work/role).mkdir()
        for kind in ['client','invoice']:
            src=raw/role/f'{kind}_{role}.csv';dst=work/role/src.name
            if portable:assert sha(src)==contract[f'{role}/{src.name}']['sha256'],'Original platform CSV hash differs: '+str(src)
            try:os.link(src,dst);method='read-only-by-worker hardlink'
            except OSError:shutil.copy2(src,dst);method='copy'
            assert sha(src)==sha(dst)
            inputs.append(dict(path=str(dst.relative_to(work)),sha256=sha(dst),origin=str(src),method=method))
    template=raw/'SampleSubmission.csv'
    if template.exists():shutil.copy2(template,work/template.name)
    else:
        import pandas as pd
        f=pd.read_csv(work/'test/client_test.csv',usecols=['client_id']);f['target']=0.
        f.to_csv(work/'SampleSubmission.csv',index=False)
    audit=work/'outputs/invoice_date_order_audit_full';audit.mkdir(parents=True)
    report_source=root/'date_audit_report.json' if portable else root/'outputs/invoice_date_order_audit_full/report.json'
    report=json.loads(report_source.read_text(encoding='utf-8'))
    for role in ['train','test']:
        f=work/role/f'invoice_{role}.csv'
        report[role]['input']=dict(size=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns)
    (audit/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    view=work/'outputs/v32_corrected_dates/input_view';view.mkdir(parents=True,exist_ok=True)
    shutil.copy2(HERE/'policy_template.py',view/'sitecustomize.py')
    provenance_root=bundle_manifest['historical_workspace'] if portable else str(root)
    manifest=dict(workspace=provenance_root,bundle=str(root) if portable else None,raw=str(raw),work=str(work),sources=sources,inputs=inputs,
        historical_feature_arrays_copied=False,frozen_asset_policy='Only model weights/preprocessing/configs, never old feature arrays or forecasts.',
        new_training_allowed=False)
    (work/'bootstrap_manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(dict(work=str(work),source_files=len(sources),raw_files=len(inputs),old_feature_cache_copied=False),ensure_ascii=False))


if __name__=='__main__':main()
