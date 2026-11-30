"""Verify bounded bill sampling, identity exclusion and customer aggregation."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from bill_level_features_v89 import BASE, from_records, digest
from bill_level_runtime_v89 import aggregate, customer_weights


def main():
    clients = pd.DataFrame(dict(client_id=['a','b'], region=[101,104], disrict=[60,63],
        client_catg=[11,11], creation_date=['01/01/2000','01/01/2010'])).set_index('client_id')
    rows = []
    for cid, kind, n in [('a','ELEC',33), ('a','GAZ',20), ('b','ELEC',3)]:
        for i in range(n):
            rows.append(dict(client_id=cid, counter_type=kind, counter_number='900',
                invoice_date=(pd.Timestamp('2011-01-01')+pd.Timedelta(days=i*120)).strftime('%Y-%m-%d'),
                months_number=4, tarif_type=11, counter_statue=0, counter_code=203,
                reading_remarque=6, counter_coefficient=1, old_index=i*100, new_index=i*100+100,
                consommation_level_1=100+i, consommation_level_2=0, consommation_level_3=0,
                consommation_level_4=0))
    raw = pd.DataFrame(rows)
    a = from_records(raw, clients)
    b = from_records(raw.sample(frac=1, random_state=4).reset_index(drop=True), clients)
    pd.testing.assert_frame_equal(a['features'], b['features'])
    assert np.array_equal(a['cid'], b['cid']) and np.array_equal(a['slot'], b['slot'])
    assert np.bincount(a['cid']).tolist() == [16,3]
    assert a['slot'][a['cid']==0].tolist() == list(range(16))
    assert not {'target','client_id','counter_number','cid','slot'}.intersection(a['features'].columns)
    for fuel in [0,1]:
        f = a['features'].loc[(a['cid']==0)&a['features'].fuel.eq(fuel)]
        assert f.observation_fraction.iloc[0] == 0 and f.observation_fraction.iloc[-1] == 1
    rel = a['features'].relative_log_monthly
    assert np.isfinite(rel).all()
    for bill_target, client_target in [(True,False),(False,True)]:
        try:
            from_records(raw.assign(target=1) if bill_target else raw,
                         clients.assign(target=1) if client_target else clients)
        except AssertionError:
            pass
        else:
            raise AssertionError('Labels entered the feature builder')
    grouped = aggregate(np.array([.1,.8,.3,.6,.4]), np.array([0,0,0,0,1]), np.array([0,1,2,3,0]), 2)
    assert np.allclose(grouped['mean'], [.45,.4])
    assert np.allclose(grouped['maximum'], [.8,.4])
    assert np.allclose(grouped['top3'], [(.8+.3+.6)/3,.4])
    weights = customer_weights(np.array([0,0,0,0,1]), 2)
    assert np.allclose(weights[:4].sum(), weights[4])
    receipt = dict(passed=True, features_sha256=digest(BASE/'bill_level_features_v89.py'),
        runtime_sha256=digest(BASE/'bill_level_runtime_v89.py'), check_sha256=digest(Path(__file__)),
        verified=['bounded_sampling_and_endpoints','row_order_invariance','customer_alignment',
                  'no_identifiers_or_labels_as_features','aggregation_with_short_histories','equal_customer_weights'],
        classifier_training=False)
    path = BASE/'outputs/continuous_search/bill_level89_preflight.json'
    path.write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
