"""Stream fresh raw bills into original v89/v98/v101/v122/attention input recipes."""
from pathlib import Path
import argparse
import gc
import hashlib
import importlib
import json
import os
import sys
import time


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--work',type=Path,required=True)
    ap.add_argument('--role',choices=['train','test'],required=True)
    ap.add_argument('--groups',nargs='+',choices=['bill89','neighbor98','window101','attention157'],default=['bill89','neighbor98','window101','attention157'])
    a=ap.parse_args();work=a.work.resolve();role=a.role
    boot=json.loads((work/'bootstrap_manifest.json').read_text(encoding='utf-8'))
    old=Path(boot['workspace']).resolve();here=Path(__file__).resolve().parent
    sys.path=[str(work),str(here),str(old/'.packages')]+[v for v in sys.path if Path(v or '.').resolve()!=old]
    os.chdir(work)
    import numpy as np
    import pandas as pd
    from stream_npy import NpyRows
    assert np.__version__=='2.3.5' and pd.__version__=='2.3.3'
    pd.set_option('compute.use_numexpr',False)

    def policy(event,args):
        if event=='open' and args and not isinstance(args[0],int):
            try:p=Path(args[0]).resolve()
            except (TypeError,ValueError,OSError):return
            if p.is_relative_to(old/'outputs') and not p.is_relative_to(work):
                # The streaming utility is code, not an input cache.
                if p.suffix in ['.py','.pyc'] and p.is_relative_to(here):return
                raise RuntimeError('Historical cache read blocked: '+str(p))
    sys.dont_write_bytecode=True
    sys.addaudithook(policy)

    def sha(p):
        h=hashlib.sha256()
        with Path(p).open('rb') as f:
            for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
        return h.hexdigest()

    import bill_level_features_v89 as base89
    import bill_neighbor_records_v98 as record98
    import bill_window_records_v101 as record101
    import bill_window_records_v122 as record122
    import bill_neighbor_inputs_v98 as input98
    import bill_window_inputs_v101 as input101
    import bill_window_inputs_v122 as input122
    import seasonal_bill_inputs_v152 as seasonal
    clients=pd.read_csv(work/role/f'client_{role}.csv',usecols=base89.CLIENT_COLS).set_index('client_id')
    all_lookup=pd.Series(np.arange(len(clients),dtype='int32'),index=clients.index)
    life=pd.read_pickle(work/'outputs/v41_lifecycle_features/features.pkl')
    persistent=pd.read_pickle(work/'outputs/v88_persistent_usage_features/features.pkl')
    context=input122.client_context(life,persistent,clients)
    del life,persistent;gc.collect()
    monthly=pd.read_pickle(work/'outputs/v148_monthly_profiles/features.pkl').reindex(clients.index)
    settings={
        'bill89':(base89,None,36,16),
        'neighbor98':(record98,input98,68,16),
        'window101':(record101,input101,76,16),
        'attention157':(record122,input122,88,64)}
    handles={};results={};out=work/'rebuilt_bill_inputs'
    for group in a.groups:
        folder=out/group/role;folder.mkdir(parents=True,exist_ok=True)
        if (folder/'manifest.json').exists():
            result=json.loads((folder/'manifest.json').read_text(encoding='utf-8'))
            assert all(sha(folder/name)==v['sha256'] for name,v in result['files'].items())
            results[group]=result;continue
        record,augmenter,width,slots=settings[group]
        handles[group]=dict(folder=folder,writer=NpyRows(folder/'features.npy',width),
            lookup=np.full((len(clients),slots),-1,dtype='int32'),columns=None,seen_clients=set())
    if not handles:
        print('All requested fresh bill input groups already verified.');return
    source=work/'outputs/v32_corrected_dates/input_view'/role/f'invoice_{role}.csv'
    raw_columns=base89.RAW
    source_hash=sha(source)
    carry=None;seen=set()

    def process(data):
        subset=clients.loc[data.client_id.drop_duplicates()]
        global_ids=all_lookup.loc[subset.index].to_numpy()
        for group,handle in handles.items():
            record,augmenter,width,slots=settings[group]
            batch=record.from_records(data,subset)
            batch['cid']=global_ids[batch['cid']].astype('int32')
            batch['client_index']=clients.index
            if augmenter is not None:batch=augmenter.augment(batch,context)
            if group=='attention157':batch=seasonal.augment(batch,monthly)
            frame=batch['features'];assert frame.shape[1]==width and 'target' not in frame
            if handle['columns'] is None:handle['columns']=frame.columns.tolist()
            else:assert frame.columns.tolist()==handle['columns']
            offset=handle['writer'].rows
            take=(batch['cid'],batch['slot'])
            assert (handle['lookup'][take]==-1).all()
            handle['lookup'][take]=np.arange(offset,offset+len(frame),dtype='int32')
            handle['writer'].append(frame.to_numpy(dtype='float32',copy=False))
            handle['seen_clients'].update(subset.index)
            del batch,frame;gc.collect()

    for n,chunk in enumerate(pd.read_csv(source,usecols=raw_columns,dtype={'counter_number':'string'},chunksize=200000),1):
        data=pd.concat([carry,chunk],ignore_index=True) if carry is not None else chunk
        blocks=data.loc[data.client_id.ne(data.client_id.shift()),'client_id'].tolist()
        assert len(blocks)==len(set(blocks)) and not seen.intersection(blocks)
        last=data.client_id.iloc[-1];done=data.loc[data.client_id.ne(last)];carry=data.loc[data.client_id.eq(last)].copy()
        if len(done):process(done);seen.update(done.client_id.unique())
        progress=dict(phase='fresh_bill_inputs',role=role,batch=n,clients=len(seen),groups=list(handles),time=time.strftime('%Y-%m-%d %H:%M:%S'))
        (work/'raw_build_progress.json').write_text(json.dumps(progress),encoding='utf-8')
        print(json.dumps(progress),flush=True)
        del chunk,data,done;gc.collect()
    if carry is not None and len(carry):process(carry);seen.update(carry.client_id.unique())
    assert seen==set(clients.index)
    for group,handle in handles.items():
        assert handle['seen_clients']==set(clients.index) and (handle['lookup']>=0).any(axis=1).all()
        folder=handle['folder'];handle['writer'].finish()
        np.save(folder/'lookup.npy',handle['lookup'],allow_pickle=False)
        np.save(folder/'client_ids.npy',clients.index.to_numpy(dtype='U'),allow_pickle=False)
        if role=='train':
            labels=pd.read_csv(work/'train/client_train.csv',usecols=['client_id','target']).set_index('client_id').loc[clients.index,'target'].to_numpy(dtype='float32')
            np.save(folder/'labels.npy',labels,allow_pickle=False)
        files={p.name:dict(sha256=sha(p),shape=list(np.load(p,mmap_mode='r').shape)) for p in folder.glob('*.npy')}
        result=dict(group=group,role=role,clients=len(clients),rows=handle['writer'].rows,
            columns=handle['columns'],categorical=base89.CATEGORICAL,files=files,
            source_invoice_sha256=source_hash,from_platform_records=True,old_feature_cache_read=False,no_training=True)
        (folder/'manifest.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        print(json.dumps(dict(group=group,role=role,shape=[result['rows'],len(result['columns'])],complete=True)),flush=True)


if __name__=='__main__':main()
