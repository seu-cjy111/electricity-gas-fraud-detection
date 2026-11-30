"""Export all1636 v275 source-tree inputs and original true labels as two Excel files."""
from pathlib import Path
import argparse,sys,json,shutil
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE/'src'))
from xlsx_stream import export
from labels_xlsx import write_labels


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args();w=a.work.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    arrays=[np.load(w/p,mmap_mode='r') for p in ['assembled_base356/train.npy','rebuilt_representations/tabm244/train/pool.npy','rebuilt_representations/tabm244/train/heads.npy']]
    ids=np.load(w/'assembled_base356/train_ids.npy')
    truth=pd.read_csv(w/'train/client_train.csv').set_index('client_id').loc[ids,'target']
    assert len(ids)==135493 and truth.isin([0,1]).all() and int(truth.sum())==7566
    export(HERE/'templates/X_layout.xlsx',out/'X.xlsx',arrays,ids,out/'export_progress.json')
    write_labels(HERE/'templates/y_layout.xlsx',out/'y.xlsx',ids,truth)
    pd.DataFrame(dict(client_id=ids,target=truth.to_numpy(dtype='int8'))).to_csv(out/'y.csv',index=False,encoding='utf-8-sig')
    for source,target in [('feature_dictionary_1636.csv','feature_dictionary_1636.csv'),('feature_dictionary.csv','feature_dictionary_260.csv')]:shutil.copy2(HERE/'schema'/source,out/target)
    print('Complete:',out,flush=True)


if __name__=='__main__':main()
