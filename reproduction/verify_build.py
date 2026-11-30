"""Portable verification from digests only; no historical feature/forecast values."""
from pathlib import Path
import argparse
import hashlib
import json


def digest(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as stream:
        for b in iter(lambda:stream.read(4*1024*1024),b''):h.update(b)
    return h.hexdigest()


def main():
    import numpy as np
    import pandas as pd
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--expected',type=Path,default=Path(__file__).resolve().parent/'bundle/expected_outputs.json');a=ap.parse_args()
    expected=json.loads(a.expected.read_text(encoding='utf-8'));checks=[]
    for name,sha in expected['files'].items():
        p=a.work/name;checks.append(dict(path=name,exact=p.exists() and digest(p)==sha))
    score=pd.read_csv(a.work/'rebuilt_submission/submission_v275_exploratory.csv',float_precision='round_trip').target
    rank_sha=hashlib.sha256(score.rank().to_numpy(dtype='float64').tobytes()).hexdigest()
    passed=all(x['exact'] for x in checks) and rank_sha==expected['final_customer_rank_sha256']
    report=dict(passed=passed,checked_files=len(checks),failed_files=[x['path'] for x in checks if not x['exact']],
        final_rank_exact=rank_sha==expected['final_customer_rank_sha256'],uses_only_expected_hashes=True,
        historical_feature_arrays_used=False,stored_forecast_values_used=False)
    (a.work/'portable_verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True);assert passed,'See portable_verification.json'


if __name__=='__main__':main()
