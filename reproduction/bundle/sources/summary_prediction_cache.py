"""Reuse immutable aligned prediction vectors within one summary invocation."""
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd


class PredictionCache:
    def __init__(self):
        self.values={}
        self.disk_reads=0

    def __call__(self,path,clients,y,ids):
        path=Path(path).resolve()
        stat=path.stat()
        row_digest=hashlib.sha256(np.asarray(ids,dtype='int64').tobytes()).digest()
        key=(path,stat.st_size,stat.st_mtime_ns,id(clients),id(clients.index),id(y),row_digest)
        if key not in self.values:
            saved=pd.read_csv(path).set_index('client_id')
            assert saved.index.is_unique and len(saved)==len(ids)
            saved=saved.loc[clients.index[ids]]
            assert np.array_equal(saved.target,y[ids])
            vector=saved.prediction.to_numpy(dtype='float64',copy=True)
            assert np.isfinite(vector).all() and ((vector>=0)&(vector<=1)).all()
            after=path.stat()
            assert (stat.st_size,stat.st_mtime_ns)==(after.st_size,after.st_mtime_ns),'Prediction file changed while reading'
            vector.flags.writeable=False
            self.values[key]=vector
            self.disk_reads+=1
        return self.values[key]
