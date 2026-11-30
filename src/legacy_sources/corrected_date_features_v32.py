# -*- coding: utf-8 -*-
"""在独立副本上交换歧义月日，重建原特征；原始文件和旧缓存不变。"""
from pathlib import Path
import ast
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from audit_invoice_date_order import alternative_date

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/v32_corrected_dates'
START=['make_submission_v7','meter_peer_features_v13','peer_time_features_v17',
       'peer_consumption_features_v20','reading_continuity_features_v21','account_time_features_v32','iterate_v6']


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(4*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def dependencies():
    found=set()
    pending=list(START)
    while pending:
        name=pending.pop()
        if name in found:
            continue
        path=BASE/(name+'.py')
        assert path.is_file()
        found.add(name)
        tree=ast.parse(path.read_text(encoding='utf-8-sig'))
        for node in ast.walk(tree):
            names=[]
            if isinstance(node,ast.Import):
                names=[x.name.split('.')[0] for x in node.names]
            elif isinstance(node,ast.ImportFrom) and node.module and not node.level:
                names=[node.module.split('.')[0]]
            pending += [n for n in names if (BASE/(n+'.py')).exists() and n not in found]
    return sorted(n+'.py' for n in found)


def write_invoice_view(split,view):
    original=BASE/split/f'invoice_{split}.csv'
    destination=view/split/f'invoice_{split}.csv'
    temporary=destination.with_suffix('.csv.part')
    rows=changed=0
    for number,part in enumerate(pd.read_csv(original,dtype=str,keep_default_na=False,chunksize=400000),1):
        dates=pd.to_datetime(part.invoice_date,format='%Y-%m-%d',errors='coerce')
        alternative,mask=alternative_date(dates)
        before=part.drop(columns='invoice_date').copy()
        part.loc[mask,'invoice_date']=alternative.loc[mask].dt.strftime('%Y-%m-%d')
        pd.testing.assert_frame_equal(before,part.drop(columns='invoice_date'))
        part.to_csv(temporary,index=False,mode='w' if number==1 else 'a',header=number==1,lineterminator='\n')
        rows+=len(part)
        changed+=int(mask.sum())
        print(f'独立日期副本 {split} 第{number}批，累计{rows:,}行',flush=True)
        del before,part
        gc.collect()
    assert rows==dict(train=4476749,test=1939730)[split]
    temporary.replace(destination)
    return dict(rows=rows,changed_date_rows=changed,sha256=digest(destination),non_date_values_unchanged=True)


def additions():
    OUT.mkdir(parents=True,exist_ok=True)
    source=dependencies()
    files=[f'{s}/{kind}_{s}.csv' for s in ['train','test'] for kind in ['client','invoice']]
    specification=dict(implementation_sha256=digest(__file__),builder_sha256=digest(BASE/'build_corrected_date_matrix_v32.py'),
        date_rule='For valid ISO dates with day<=12 and day!=month, exchange month and day; otherwise preserve the original value.',
        audit_sha256=digest(BASE/'outputs/invoice_date_order_audit_full/report.json'),
        date_function_sha256=digest(BASE/'audit_invoice_date_order.py'),
        feature_code={f:digest(BASE/f) for f in source},
        inputs={f:dict(size=(BASE/f).stat().st_size,mtime_ns=(BASE/f).stat().st_mtime_ns) for f in files},
        versions=dict(numpy=np.__version__,pandas=pd.__version__))
    cache,guard=OUT/'features.pkl',OUT/'feature_manifest.json'
    if cache.exists() and guard.exists():
        saved=json.loads(guard.read_text(encoding='utf-8'))
        assert saved['specification']==specification,'日期解释特征输入或实现发生变化，请使用新实验目录'
        assert digest(cache)==saved['features_sha256']
        return pd.read_pickle(cache)
    view=(OUT/'input_view').resolve()
    assert view.is_relative_to(OUT.resolve()) and OUT.resolve().is_relative_to((BASE/'outputs').resolve())
    view.mkdir(parents=True,exist_ok=True)
    for split in ['train','test']:
        (view/split).mkdir(exist_ok=True)
        original=BASE/split/f'client_{split}.csv'
        copied=view/split/f'client_{split}.csv'
        shutil.copy2(original,copied)
        assert digest(original)==digest(copied),'客户和标签必须逐字节保持不变'
    shutil.copy2(BASE/'SampleSubmission.csv',view/'SampleSubmission.csv')
    for name in source+['build_corrected_date_matrix_v32.py']:
        shutil.copy2(BASE/name,view/name)
        assert digest(BASE/name)==digest(view/name)
    checkpoint=OUT/'derived_inputs.json'
    if checkpoint.exists():
        prepared=json.loads(checkpoint.read_text(encoding='utf-8'))
        assert all(specification['feature_code'].get(f)==sha for f,sha in prepared['source_code'].items()),'已缓存的原特征实现不允许改变'
        audit=json.loads((BASE/'outputs/invoice_date_order_audit_full/report.json').read_text(encoding='utf-8'))
        for split in ['train','test']:
            assert audit[split]['input']==specification['inputs'][f'{split}/invoice_{split}.csv']
            assert digest(view/split/f'invoice_{split}.csv')==prepared['dataset'][split]['sha256']
        dataset=prepared['dataset']
        if prepared['source_code']!=specification['feature_code']:
            prepared['source_code']=specification['feature_code']
            checkpoint.write_text(json.dumps(prepared,ensure_ascii=False,indent=2),encoding='utf-8')
        print('复用已核验的独立日期副本，不重写其账单或缓存。',flush=True)
    else:
        dataset={s:write_invoice_view(s,view) for s in ['train','test']}
        checkpoint.write_text(json.dumps(dict(dataset=dataset,source_code=specification['feature_code']),ensure_ascii=False,indent=2),encoding='utf-8')
    print('原始文件保持不变，开始在隔离副本上重建全部日期相关特征。',flush=True)
    description=OUT/'matrix_description.json'
    complete=False
    if cache.exists() and description.exists():
        previous=json.loads(description.read_text(encoding='utf-8'))
        complete=(previous.get('builder_sha256')==specification['builder_sha256'] and previous.get('source_code')==specification['feature_code'])
    if not complete:
        flags=getattr(subprocess,'CREATE_NO_WINDOW',0)
        process=subprocess.Popen([sys.executable,'-u',str(view/'build_corrected_date_matrix_v32.py'),str(BASE),str(OUT)],
            cwd=view,creationflags=flags,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
        with (OUT/'feature_build.log').open('w',encoding='utf-8') as log:
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line,end='',flush=True)
        assert process.wait()==0,'隔离特征重建失败，详情见 outputs/v32_corrected_dates/feature_build.log'
    matrix=json.loads((OUT/'matrix_description.json').read_text(encoding='utf-8'))
    assert matrix['versions']==specification['versions']
    frame=pd.read_pickle(cache)
    assert frame.shape==(193562,748) and frame.index.is_unique and not np.isinf(frame.to_numpy()).any()
    manifest=dict(specification=specification,features_sha256=digest(cache),derived_inputs=dataset,
                  **matrix,note='只改变独立输入副本的invoice_date；数值、客户、标签和原始文件不变。日期规则由无标签一致性审计提出，是否有预测价值仍需AUC对照。')
    guard.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print('日期解释对照特征已保存并固定：'+str(frame.shape),flush=True)
    return frame


if __name__=='__main__':
    additions()
