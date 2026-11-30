"""Read audit for this fresh v32 child process; no historical feature reads."""
from pathlib import Path
import atexit
import json
import os
import sys

WORK=Path(__file__).resolve().parents[3]
ORIGINAL=Path(json.loads((WORK/'bootstrap_manifest.json').read_text(encoding='utf-8'))['workspace']).resolve()
sys.path.insert(1,str(ORIGINAL/'.packages'))
READS=set()


def audit(event,args):
    if event!='open' or not args or isinstance(args[0],int):return
    try:p=Path(args[0]).resolve()
    except (TypeError,ValueError,OSError):return
    mode=args[1] if len(args)>1 else 'r'
    flags=args[2] if len(args)>2 and isinstance(args[2],int) else 0
    writing=(isinstance(mode,str) and any(c in mode for c in 'wax+')) or bool(flags&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC))
    if p.is_relative_to(ORIGINAL/'outputs') and not p.is_relative_to(WORK):
        raise RuntimeError('Historical output access denied during raw rebuild: '+str(p))
    if writing and any(p.is_relative_to(WORK/s) for s in ['train','test']):
        raise RuntimeError('Raw platform CSV is immutable: '+str(p))
    if not writing and p.is_relative_to(WORK) and p.suffix in ['.pkl','.npy','.csv']:
        READS.add(str(p))


sys.addaudithook(audit)
import pandas as pd
pd.set_option('compute.use_numexpr',False)
sys.path.insert(1,str(WORK))
import test_v5_cv as quality
from precision_compat import install_v5
install_v5(quality)


@atexit.register
def receipt():
    folder=WORK/'read_audits';folder.mkdir(exist_ok=True)
    (folder/(str(os.getpid())+'.json')).write_text(json.dumps(dict(pid=os.getpid(),reads=sorted(READS),historical_outputs_allowed=False),indent=2),encoding='utf-8')
