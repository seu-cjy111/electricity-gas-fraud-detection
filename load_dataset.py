"""Bounded-memory reader for the published X/y worksheets; no Excel engine needed."""
from pathlib import Path
import zipfile,xml.etree.ElementTree as ET,json,argparse

NS='{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'


def rows_xlsx(path,sheet):
    from sys import path as module_paths
    module_paths.insert(0,str(Path(__file__).resolve().parent/'src'))
    from xlsx_stream import sheet_path
    with zipfile.ZipFile(path) as z:
        strings=[]
        if 'xl/sharedStrings.xml' in z.namelist():
            root=ET.fromstring(z.read('xl/sharedStrings.xml'));strings=[''.join(v.itertext()) for v in root]
        with z.open(sheet_path(z,sheet)) as f:
            context=ET.iterparse(f,events=['start','end']);_,root=next(context)
            for event,row in context:
                if event!='end' or row.tag!=NS+'row':continue
                values=[]
                for cell in row:
                    if cell.tag!=NS+'c':continue
                    text=cell.find(NS+'v');kind=cell.get('t')
                    if kind=='inlineStr':value=''.join(cell.itertext())
                    elif text is None:value=None
                    elif kind=='s':value=strings[int(text.text)]
                    elif kind in ['str','e']:value=text.text
                    else:value=float(text.text)
                    values.append(value)
                yield values;row.clear();root.clear()


def iter_batches(data_dir,batch_size=512):
    import numpy as np
    folder=Path(data_dir);xrows=rows_xlsx(folder/'X.xlsx','X');yrows=rows_xlsx(folder/'y.xlsx','y')
    header=next(xrows);assert header[0]=='client_id' and len(header)==1637
    assert next(yrows)==['client_id','target']
    ids=[];values=[];labels=[]
    for x,y in zip(xrows,yrows,strict=True):
        assert x[0]==y[0] and len(x)==1637 and int(y[1]) in [0,1]
        ids.append(x[0]);values.append([np.nan if v is None else v for v in x[1:]]);labels.append(int(y[1]))
        if len(ids)==batch_size:
            yield ids,np.asarray(values,dtype='float32'),np.asarray(labels,dtype='int8'),header[1:]
            ids=[];values=[];labels=[]
    if ids:yield ids,np.asarray(values,dtype='float32'),np.asarray(labels,dtype='int8'),header[1:]


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--data',type=Path,default=Path('data'));a=ap.parse_args()
    ids,X,y,columns=next(iter_batches(a.data));print('First batch',X.shape,y.shape,ids[:3])
