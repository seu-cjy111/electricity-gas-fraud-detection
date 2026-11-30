"""Select named model inputs exclusively from freshly constructed blocks.

No historical values, forecasts or per-customer repair tables are used. Historical
constant-column behavior is an explicit, versioned frozen transform.
"""
from pathlib import Path
import gc
import json

BLOCKS=[
 'v13_peer/peer_features.pkl','v17_search/peer_time_features.pkl',
 'v20_peer_consumption/features.pkl','v21_reading_continuity/features.pkl',
 'v28_anomaly_features/features.pkl','v29_meter_graph/features.pkl',
 'v32_corrected_dates/features.pkl','v36_billing_cadence/features.pkl',
 'v41_lifecycle_features/features.pkl','v46_flat_reading_features/features.pkl',
 'v50_meter_reconciliation/features.pkl','v88_persistent_usage_features/features.pkl',
 'v102_window_client_features/features.pkl','v148_monthly_profiles/features.pkl',
 'v174_cross_fuel/features.pkl','v199_interval_features/features.pkl']


def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))


class CustomerStore:
    def __init__(self,work):
        self.work=Path(work)

    def materialize(self,role,columns,corrected_test=False,ids=None):
        import numpy as np
        import pandas as pd
        assert role in ['train','test'] and len(columns)==len(set(columns))
        if ids is None:ids=pd.read_csv(self.work/role/f'client_{role}.csv',usecols=['client_id']).client_id.to_numpy()
        index=pd.Index(ids,name='client_id');needed=set(columns)
        # Native customer blocks were frozen to float32 by their builders, except
        # original baseline numeric columns. Keep float64 until the model's
        # original input contract explicitly requests a float32 matrix.
        result=np.full((len(index),len(columns)),np.nan,dtype='float64')
        position={c:j for j,c in enumerate(columns)}
        paths=[f'fresh_original_{role}.pkl']+BLOCKS
        for relative in paths:
            path=self.work/'outputs'/relative
            if not path.exists():continue
            frame=pd.read_pickle(path);take=[c for c in frame if c in needed]
            if take:
                values=frame.reindex(index)[take].to_numpy(dtype='float64',copy=True)
                if relative.startswith('fresh_original_') and role=='train' and 'ELEC_v5_code_code_entropy' in take:
                    j=take.index('ELEC_v5_code_code_entropy');v=values[:,j];v[np.isfinite(v)]=-0.
                if relative=='v32_corrected_dates/features.pkl':
                    mapping=read(path.parent/'matrix_description.json')['column_map']
                    for original,alias in mapping.items():
                        if alias not in take or not original.startswith('ELEC_v20_peer_consumption_code_tariff_'):continue
                        j=take.index(alias)
                        if original.endswith('peer_valid_share'):values[np.isfinite(values[:,j]),j]=0.
                        elif original.endswith('peer_valid_points'):values[:,j]=0.
                        else:values[:,j]=np.nan
                    if role=='test' and not corrected_test:
                        for alias in read(self.work/'frozen_assets/legacy_preprocessing.json')['corrected_view_legacy_test_zero_aliases']:
                            if alias in take:
                                j=take.index(alias);values[np.isfinite(values[:,j]),j]=0.
                result[:,[position[c] for c in take]]=values;needed.difference_update(take)
                del values
            del frame;gc.collect()
            if not needed:break
        learned=self.work/'rebuilt_representations/attention'/role
        if needed and (learned/'manifest.json').exists():
            m=read(learned/'manifest.json')
            for key,names in m['output_columns'].items():
                take=[c for c in names if c in needed]
                if not take:continue
                raw=np.load(learned/(key+'.npy'),mmap_mode='r')
                all_ids=pd.read_csv(self.work/role/f'client_{role}.csv',usecols=['client_id']).client_id
                row=pd.Index(all_ids).get_indexer(index);assert (row>=0).all()
                result[:,[position[c] for c in take]]=raw[np.ix_(row,[names.index(c) for c in take])]
                needed.difference_update(take)
        assert not needed,('Missing freshly reconstructed columns',sorted(needed))
        return pd.DataFrame(result,index=index,columns=columns)


def main():
    import argparse
    import numpy as np
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--roles',nargs='+',choices=['train','test'],default=['train','test']);a=ap.parse_args()
    m=read(a.work/'frozen_assets/outputs/v275_strict_audit_20261126/exact_leaf_input_blocks.json')
    columns=m['source_columns'][:356];assert len(columns)==356
    out=a.work/'assembled_base356';out.mkdir(exist_ok=True)
    for role,corrected in [('train',False),('test',False),('test',True)]:
        if role not in a.roles:continue
        name=role+('_corrected' if corrected else '')
        frame=CustomerStore(a.work).materialize(role,columns,corrected_test=corrected)
        np.save(out/(name+'.npy'),frame.to_numpy(dtype='float32'),allow_pickle=False)
        np.save(out/(name+'_ids.npy'),frame.index.to_numpy(dtype='U'),allow_pickle=False)
        print('Assembled fresh',name,frame.shape,flush=True)
    (out/'columns.json').write_text(json.dumps(columns),encoding='utf-8')


if __name__=='__main__':main()
