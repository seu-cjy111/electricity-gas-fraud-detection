"""Fresh raw-CSV construction worker. Historical outputs are blocked at file-open level."""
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
    ap.add_argument('--phase',choices=['corrected','customer','baseline'],required=True)
    args=ap.parse_args();work=args.work.resolve()
    bootstrap=json.loads((work/'bootstrap_manifest.json').read_text(encoding='utf-8'))
    original=Path(bootstrap['workspace']).resolve()
    sys.path=[str(work),str(original/'.packages')]+[v for v in sys.path if Path(v or '.').resolve()!=original]
    os.chdir(work)
    # The historical v32 helper launches a child Python. Explicit PYTHONPATH makes
    # that child load the read-audit policy and the pinned inference libraries.
    view=work/'outputs/v32_corrected_dates/input_view'
    os.environ['PYTHONPATH']=str(view)+os.pathsep+str(original/'.packages')
    os.environ['PYTHONIOENCODING']='utf-8'
    reads=[]

    def guard(event,values):
        if event!='open' or not values or isinstance(values[0],int):return
        try:p=Path(values[0]).resolve()
        except (TypeError,ValueError,OSError):return
        mode=values[1] if len(values)>1 else 'r'
        flags=values[2] if len(values)>2 and isinstance(values[2],int) else 0
        writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
        if writing and any(p.is_relative_to(work/s) for s in ['train','test']):
            raise RuntimeError('Raw platform inputs are immutable: '+str(p))
        if p.is_relative_to(original/'outputs') and not p.is_relative_to(work):
            if p.suffix in ['.py','.pyc'] and p.is_relative_to(Path(__file__).resolve().parent):return
            raise RuntimeError('Historical output read blocked in raw construction: '+str(p))
        if not writing and p.is_relative_to(work):
            if p.suffix in ['.pkl','.npy','.csv'] and str(p) not in reads:reads.append(str(p))
    sys.dont_write_bytecode=True
    sys.addaudithook(guard)
    import numpy as np
    import pandas as pd
    assert np.__version__=='2.3.5' and pd.__version__=='2.3.3','Use the pinned feature-construction environment.'
    # numexpr2.14.1 can silently emit all-zero large expressions (pandas#65408).
    # This is local to the rebuild process; historical environments are untouched.
    pd.set_option('compute.use_numexpr',False)
    import test_v5_cv as quality
    from precision_compat import install_v5
    install_v5(quality)

    def prepare_dirs():
        for module in list(sys.modules.values()):
            file=getattr(module,'__file__',None)
            if not file or Path(file).resolve().parent!=work:continue
            for name,value in vars(module).items():
                if name.upper().startswith(('OUT','CACHE')) and isinstance(value,Path) and not value.suffix:
                    assert value.resolve().is_relative_to(work)
                    value.mkdir(parents=True,exist_ok=True)

    state=work/'raw_build_progress.json'
    def progress(stage,**kw):
        d=dict(phase=args.phase,stage=stage,time=time.strftime('%Y-%m-%d %H:%M:%S'),**kw)
        state.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(d),flush=True)

    started=time.monotonic()
    if args.phase=='corrected':
        import corrected_date_features_v32 as corrected
        progress('rebuilding_date_view_and_748_features')
        frame=corrected.additions()
        assert frame.shape==(193562,748)
        del frame;gc.collect()
    else:
        # This stage constructs the original-date baseline and independent feature blocks.
        # Keep blocks on disk; do not concatenate a multi-gigabyte frame in memory.
        import make_submission_v7 as base
        import iterate_v6 as distributions
        prepare_dirs()
        progress('original_date_distribution_reference')
        del_frame=distributions.extra_features();del del_frame;gc.collect()
        for role in ['train','test']:
            progress('original_date_customer_features',role=role)
            frame,y=base.full_features(role)
            frame.to_pickle(work/f'outputs/fresh_original_{role}.pkl')
            assert len(frame)==(135493 if role=='train' else 58069)
            del frame,y;gc.collect()
        for name in ([] if args.phase=='baseline' else ['meter_peer_features_v13','peer_time_features_v17','peer_consumption_features_v20',
                     'reading_continuity_features_v21','anomaly_features_v28','meter_graph_features_v29',
                     'billing_cadence_features_v36','lifecycle_features_v41','flat_reading_features_v46',
                     'meter_reconciliation_features_v50','persistent_usage_features_v88',
                     'window_client_features_v102','monthly_profile_features_v148','cross_fuel_monthly_v174',
                     'interval_seasonal_features_v199']):
            module=importlib.import_module(name);prepare_dirs();progress('building_feature_block',module=name)
            if name=='anomaly_features_v28':
                from frozen_anomaly import additions
                frame=additions(work)
            else:frame=module.additions()
            progress('feature_block_complete',module=name,shape=list(frame.shape))
            del frame;gc.collect()
    progress('complete',seconds=round(time.monotonic()-started,2))
    report=dict(phase=args.phase,completed=True,read_paths=reads,historical_output_reads_allowed=False,
                numpy=np.__version__,pandas=pd.__version__,numexpr_acceleration=False,no_training=True)
    (work/f'raw_build_{args.phase}_receipt.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')


if __name__=='__main__':main()
