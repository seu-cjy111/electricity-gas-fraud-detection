"""从冻结的日期矩阵计算无标签客户生命周期比例；不改变原特征。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v41_lifecycle_features'
SCOPES=['ALL','ELEC','GAZ']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as file:
        for part in iter(lambda:file.read(4*1024*1024),b''):
            h.update(part)
    return h.hexdigest()


def from_corrected(data,mapping):
    assert data.index.is_unique and 'target' not in data
    frames=[]
    for scope in SCOPES:
        prefix=scope+'_v32_account_time_'
        first=data[mapping[prefix+'first_invoice_minus_creation_days']].astype('float64')
        last=data[mapping[prefix+'last_invoice_minus_creation_days']].astype('float64')
        mean=data[mapping[prefix+'mean_invoice_minus_creation_days']].astype('float64')
        count=data[mapping[prefix+'valid_date_bills']].astype('float64')
        span=last-first
        age=last.where(last>0)
        f=pd.DataFrame(index=data.index)
        f['first_delay_fraction']=first/age
        f['first_delay_per_observed_year']=first/(span.where(span>=0)+365.25)
        f['mean_observation_position']=(mean-first)/span.where(span>0)
        f['mean_account_age_fraction']=mean/age
        f['bills_per_account_year']=count/(last.where(last>=0)/365.25+1)
        f.columns=[scope+'_v41_lifecycle_'+c for c in f]
        frames.append(f)
    result=pd.concat(frames,axis=1)
    for field in ['first_delay_fraction','mean_observation_position','mean_account_age_fraction']:
        result['ALL_v41_lifecycle_elec_minus_gaz_'+field]=result['ELEC_v41_lifecycle_'+field]-result['GAZ_v41_lifecycle_'+field]
    result=result.replace([np.inf,-np.inf],np.nan).astype('float32')
    assert result.shape==(len(data),18) and not np.isinf(result.to_numpy()).any()
    return result


def additions():
    from corrected_date_features_v32 import additions as corrected
    # 上游会核验原始输入、原特征源码、日期解释及缓存内容，防止载入过期矩阵。
    source=corrected()
    original_manifest=BASE/'outputs/v32_corrected_dates/feature_manifest.json'
    original=json.loads(original_manifest.read_text(encoding='utf-8'))
    specification=dict(code_sha256=digest(__file__),upstream_manifest_sha256=digest(original_manifest),
        upstream_features_sha256=original['features_sha256'],versions=dict(pandas=pd.__version__,numpy=np.__version__),
        formulas=dict(first_delay_fraction='first/last where last>0',
            first_delay_per_observed_year='first/(last-first+365.25) where span>=0',
            mean_observation_position='(mean-first)/(last-first) where span>0',
            mean_account_age_fraction='mean/last where last>0',
            bills_per_account_year='count/(last/365.25+1) where last>=0'),
        excluded_redundancy='Observed coverage equals 1-first_delay_fraction, so it is not added separately.')
    OUT.mkdir(parents=True,exist_ok=True)
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification and saved['features_sha256']==digest(cache)
        return pd.read_pickle(cache)
    result=from_corrected(source,original['column_map'])
    assert result.shape==(193562,18) and result.index.equals(source.index)
    result.to_pickle(cache)
    guard.write_text(json.dumps(dict(specification=specification,features_sha256=digest(cache),shape=list(result.shape),
        columns=list(result.columns),note='No labels read. Missing or zero-length observation spans preserve missing ratios; account-year rate has one-year smoothing. Negative first delays are preserved, not classified as fraud.'),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Lifecycle feature matrix saved: '+str(result.shape),flush=True)
    return result


if __name__=='__main__':
    additions()
