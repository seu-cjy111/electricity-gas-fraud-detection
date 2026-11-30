"""Write complete input schemas and true labels, without duplicating all matrices."""
from pathlib import Path
import argparse
import csv
import json


def main():
    import pandas as pd
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);a=ap.parse_args();w=a.work
    b=json.loads((w/'frozen_assets/outputs/v275_strict_audit_20261126/branches.json').read_text(encoding='utf-8'))
    for item in b:
        original=Path(item['model_path']);parts=original.parts
        item['original_model_path_for_provenance']=item['model_path']
        item['model_path']='frozen_assets/'+Path(*parts[parts.index('outputs'):]).as_posix()
        if item['branch'].endswith('_readout') or item['branch']=='v275_leaf_head_tree_input':
            prep=json.loads((w/'frozen_assets/outputs/submission_v222/full_tabm/preprocessing.json').read_text(encoding='utf-8'))
            item['effective_categorical']=[v['name'] for v in prep['categorical']]
    out=w/'complete275_inputs';out.mkdir(exist_ok=True)
    pd.read_csv(w/'train/client_train.csv',usecols=['client_id','target']).to_csv(out/'y_train.csv',index=False)
    pd.read_csv(w/'test/client_test.csv',usecols=['client_id']).to_csv(out/'test_client_ids.csv',index=False)
    catalog=dict(version='275_exploratory',original_public_auc=0.910101268,train_clients=135493,test_clients=58069,
        branch_contracts=b,source_customer_blocks='outputs/',source_bill_blocks='rebuilt_bill_inputs/',
        source_neural_blocks='rebuilt_representations/',loader='load_v275_inputs.load_branch',
        all_inputs_from_original_csv_and_frozen_models=True,historical_feature_cache_used=False,
        note='57 stage/branch contracts include intermediate stages; these are not57 independent final classifiers. Labels are per customer. Test labels unavailable.',
        benchmark_warning='Supervised NN159 and TabM training representations use original full-training-label encoders. New held-out benchmarks must construct encoders within training folds; do not treat these coordinates as label-independent cleaned measurements.')
    (out/'input_catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,indent=2),encoding='utf-8')
    with (out/'branch_columns.csv').open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(['branch','position','input_name','row_level'])
        for item in b:
            for j,c in enumerate(item['columns']):writer.writerow([item['branch'],j,c,item['rows_level']])
    print('Complete275 input catalog written:',out.resolve())


if __name__=='__main__':main()
