"""Append numeric rows to a standard NPY file without a second full-size copy."""
from pathlib import Path
import numpy as np


class NpyRows:
    def __init__(self,path,columns,dtype='float32'):
        self.path=Path(path);self.temp=Path(str(path)+'.part');self.dtype=np.dtype(dtype)
        self.columns=columns;self.rows=0
        self.path.parent.mkdir(parents=True,exist_ok=True)
        assert not self.path.exists()
        self.stream=self.temp.open('wb+')
        self.header(0);self.offset=self.stream.tell()

    def header(self,rows):
        np.lib.format.write_array_header_2_0(self.stream,dict(descr=self.dtype.str,
            fortran_order=False,shape=(rows,self.columns)))

    def append(self,values):
        values=np.asarray(values,dtype=self.dtype,order='C')
        assert values.ndim==2 and values.shape[1]==self.columns
        self.stream.write(values.tobytes(order='C'));self.rows+=len(values)

    def finish(self):
        self.stream.seek(0);self.header(self.rows)
        assert self.stream.tell()==self.offset,'NPY header grew; do not corrupt array.'
        self.stream.close()
        assert self.temp.stat().st_size==self.offset+self.rows*self.columns*self.dtype.itemsize
        self.temp.replace(self.path)
        result=np.load(self.path,mmap_mode='r',allow_pickle=False)
        assert result.shape==(self.rows,self.columns) and result.dtype==self.dtype
        return self.path
