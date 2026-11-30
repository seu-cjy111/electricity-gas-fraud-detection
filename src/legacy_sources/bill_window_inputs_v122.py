"""Add twenty frozen, label-free customer history fields to event-selected bill inputs."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bill_window_records_v122 import BASE,CATEGORICAL,digest,load as base_load

OUT=BASE/'outputs/v122_bill_inputs'
LIFE=['ALL_v41_lifecycle_first_delay_fraction','ALL_v41_lifecycle_first_delay_per_observed_year',
      'ALL_v41_lifecycle_mean_observation_position','ALL_v41_lifecycle_bills_per_account_year',
      'ELEC_v41_lifecycle_first_delay_fraction','ELEC_v41_lifecycle_bills_per_account_year',
      'GAZ_v41_lifecycle_first_delay_fraction','GAZ_v41_lifecycle_bills_per_account_year']
PERSIST=[f'ELEC_v88_persistent_usage_{s}' for s in ['recent365_log_change_min','log_change_std',
         'latest_log_change_min','log_change_max','last_half_drop_age_days','drop_baseline_log_mean']]
PERSIST += [f'GAZ_v88_persistent_usage_{s}' for s in ['recent365_log_change_min','log_change_std',
            'latest_log_change_min','last_half_drop_age_days']]


def client_context(life,persistent,clients):
    assert 'target' not in life and 'target' not in persistent and 'target' not in clients
    assert clients.index.is_unique and clients.index.name=='client_id'
    result=life[LIFE].join(persistent[PERSIST],validate='one_to_one').reindex(clients.index)
    created=pd.to_datetime(clients.creation_date,format='%d/%m/%Y',errors='coerce')
    result['creation_day']=created.dt.day
    result['creation_weekday']=created.dt.dayofweek
    result.columns=['ctx93_'+c for c in result]
    assert result.shape==(len(clients),20)
    return result.astype('float32')


def augment(base,context):
    assert 'target' not in context and 'target' not in base['features']
    assert context.index.equals(base['client_index']) and context.columns.is_unique
    assert not set(context.columns)&set(base['features'].columns)
    cid=base['cid']
    assert cid.min()>=0 and cid.max()<len(context)
    expanded=pd.DataFrame(context.to_numpy()[cid],columns=context.columns)
    result=dict(features=pd.concat([base['features'].reset_index(drop=True),expanded],axis=1),
                cid=cid,slot=base['slot'],client_index=base['client_index'])
    assert len(result['features'])==len(cid) and not np.isinf(result['features'].to_numpy()).any()
    return result


def load(split='train'):
    assert split in ['train','test']
    from lifecycle_features_v41 import additions as lifecycle
    from persistent_usage_features_v88 import additions as persistent
    base=base_load(split)
    life,changes=lifecycle(),persistent()
    clients=pd.read_csv(BASE/split/f'client_{split}.csv',usecols=['client_id','creation_date']).set_index('client_id')
    assert clients.index.equals(base['client_index'])
    specification=dict(code_sha256=digest(__file__),
        base_input_manifest=json.loads((BASE/f'outputs/v122_window_records/{split}_manifest.json').read_text(encoding='utf-8')),
        lifecycle_manifest=json.loads((BASE/'outputs/v41_lifecycle_features/feature_manifest.json').read_text(encoding='utf-8')),
        persistent_manifest=json.loads((BASE/'outputs/v88_persistent_usage_features/feature_manifest.json').read_text(encoding='utf-8')),
        client_sha256=digest(BASE/split/f'client_{split}.csv'),fields=LIFE+PERSIST+['creation_day','creation_weekday'],
        labels_read=False,sampling='32-per-fuel rows retaining the original104 selection with twenty same-meter transition/window fields, plus unchanged twenty v93 customer history fields',
        pandas=pd.__version__,numpy=np.__version__)
    OUT.mkdir(parents=True,exist_ok=True)
    cache,guard=OUT/f'{split}.pkl',OUT/f'{split}_manifest.json'
    if cache.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification and saved['cache_sha256']==digest(cache)
        return pd.read_pickle(cache)
    result=augment(base,client_context(life,changes,clients))
    assert result['features'].shape[1]==76
    temporary=cache.with_suffix('.pkl.part')
    pd.to_pickle(result,temporary)
    temporary.replace(cache)
    saved=dict(specification=specification,shape=list(result['features'].shape),clients=len(clients),
        columns=result['features'].columns.tolist(),cache_sha256=digest(cache))
    guard.write_text(json.dumps(saved,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Bill context inputs saved: {split} {saved["shape"]}',flush=True)
    return result


if __name__=='__main__':
    load()
