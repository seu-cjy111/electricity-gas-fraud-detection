"""Original eight Isolation Forest transforms: inference only, never refit."""
from pathlib import Path
import gc
import hashlib
import json


def additions(work):
    import numpy as np
    import pandas as pd
    import joblib
    import sklearn
    assert sklearn.__version__=='1.7.2','Use the verified scikit-learn1.7.2 feature environment.'
    work=Path(work);out=work/'outputs/v28_anomaly_features';out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((work/'frozen_assets/manifest.json').read_text(encoding='utf-8'))
    cache=out/'features.pkl'
    if cache.exists():
        report=json.loads((out/'frozen_inference.json').read_text(encoding='utf-8'))
        assert hashlib.sha256(cache.read_bytes()).hexdigest()==report['sha256']
        return pd.read_pickle(cache)
    frame=pd.concat([pd.read_pickle(work/f'outputs/fresh_original_{s}.pkl') for s in ['train','test']])
    ntrain=135493;name='ELEC_v5_code_code_entropy'
    values=frame.loc[frame.index[:ntrain],name].to_numpy(copy=True)
    values[np.isfinite(values)]=-0.;frame.loc[frame.index[:ntrain],name]=values
    for path in ['v13_peer/peer_features.pkl','v17_search/peer_time_features.pkl','v20_peer_consumption/features.pkl','v21_reading_continuity/features.pkl']:
        frame=frame.join(pd.read_pickle(work/f'outputs/{path}'),validate='one_to_one')
    result=pd.DataFrame(index=frame.index);weights=[]
    for group in ['ALL','ELEC','GAZ','TEMPORAL']:
        observed=frame[f'{group}_invoice_count'].fillna(0).gt(0).to_numpy() if group in ['ELEC','GAZ'] else np.ones(len(frame),bool)
        ids=np.flatnonzero(observed)
        for sample in [256,1024]:
            key=f'outputs/v28_anomaly_features/{group}_sample{sample}.joblib';ref=manifest['files'][key];path=work/ref['path']
            assert hashlib.sha256(path.read_bytes()).hexdigest()==ref['sha256']
            fitted=joblib.load(path)
            x=frame.iloc[ids].reindex(columns=fitted['columns']).replace([np.inf,-np.inf],np.nan).astype('float64').fillna(fitted['median'])
            matrix=(np.sign(x.to_numpy())*np.log1p(np.abs(x.to_numpy()))).astype('float32');assert np.isfinite(matrix).all()
            target=f'{group}_v28_anomaly_sample{sample}';result[target]=np.nan
            result.loc[result.index[ids],target]=-fitted['model'].score_samples(matrix)
            result[target]=result[target].astype('float32')
            weights.append(key);del fitted,x,matrix;gc.collect()
        result[f'{group}_v28_anomaly_multiscale_difference']=result.iloc[:,-1]-result.iloc[:,-2]
    for sample in [256,1024]:
        result[f'ALL_v28_anomaly_elec_minus_gaz_sample{sample}']=result[f'ELEC_v28_anomaly_sample{sample}']-result[f'GAZ_v28_anomaly_sample{sample}']
    result=result.astype('float32');assert result.shape==(193562,14)
    result.to_pickle(cache)
    (out/'frozen_inference.json').write_text(json.dumps(dict(sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),weights=weights,no_training=True)),encoding='utf-8')
    return result
