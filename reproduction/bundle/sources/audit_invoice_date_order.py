# -*- coding: utf-8 -*-
"""比较原日期与交换歧义月日的假设；只做无标签审计，不修改原始文件。"""
from pathlib import Path
import hashlib
import json
import numpy as np
import pandas as pd

BASE=Path(__file__).resolve().parent
OUT=BASE/'outputs/invoice_date_order_audit'
KEYS=['client_id','counter_type','counter_number','counter_code','counter_coefficient','tarif_type']


def alternative_date(dates):
    ambiguous=dates.dt.day.le(12)&dates.dt.month.ne(dates.dt.day)
    alternate=pd.to_datetime(dict(year=dates.dt.year,month=dates.dt.day.where(ambiguous,dates.dt.month),
                                  day=dates.dt.month.where(ambiguous,dates.dt.day)),errors='coerce')
    return alternate,ambiguous


def describe(gap,expected):
    error=(gap-expected).abs()
    return dict(pairs=int(len(gap)),nonpositive_gap_share=float(gap.le(0).mean()),
                median_absolute_error_days=float(error.median()),mean_absolute_error_days=float(error.mean()),
                within30days_share=float(error.le(30).mean()),within60days_share=float(error.le(60).mean()),
                error_p90_days=float(error.quantile(.9)))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    columns=KEYS+['invoice_date','months_number','old_index','new_index']
    path=BASE/'train/invoice_train.csv'
    d=pd.read_csv(path,usecols=columns,dtype={'counter_number':'string'},nrows=500000)
    d['original']=pd.to_datetime(d.invoice_date,format='%Y-%m-%d',errors='coerce')
    d['alternative'],d['ambiguous']=alternative_date(d.original)
    d=d.loc[pd.to_numeric(d.counter_number,errors='coerce').gt(0)&d.new_index.gt(d.old_index)&d.old_index.ge(0)].copy()
    d=d.drop_duplicates(KEYS+['old_index','new_index','original','months_number'])
    d=d.sort_values(KEYS+['old_index','new_index','original'],kind='stable')
    g=d.groupby(KEYS,sort=False,dropna=False)
    prev_new=g.new_index.shift()
    original_previous=g.original.shift()
    alternative_previous=g.alternative.shift()
    exact=d.old_index.eq(prev_new)
    year_gap=d.original.dt.year-original_previous.dt.year
    valid=exact&d.months_number.between(1,24)&year_gap.between(0,3)&d.original.notna()&original_previous.notna()
    gaps=dict(original=(d.original-original_previous).dt.days,alternative=(d.alternative-alternative_previous).dt.days)
    expected=d.months_number*(365.25/12)
    results={}
    for label,mask in [('all',valid),('ELEC',valid&d.counter_type.eq('ELEC')),('GAZ',valid&d.counter_type.eq('GAZ'))]:
        results[label]={name:describe(gap.loc[mask],expected.loc[mask]) for name,gap in gaps.items()}
    continuity={}
    for name in ['original','alternative']:
        p=d.sort_values(KEYS+[name,'old_index','new_index'],kind='stable')
        h=p.groupby(KEYS,sort=False,dropna=False)
        gap=(p[name]-h[name].shift()).dt.days
        eligible=gap.between(1,1096)
        continuity[name]=dict(pairs=int(eligible.sum()),old_equals_previous_new_share=float(p.old_index.eq(h.new_index.shift()).loc[eligible].mean()))
    sample=d.loc[d.client_id.eq('train_Client_0'),['client_id','original','alternative','months_number','old_index','new_index']]
    sample.to_csv(OUT/'client0_reading_order.csv',index=False)
    report=dict(sample_rows=500000,positive_reading_rows=len(d),exact_reading_chain_pairs=int(valid.sum()),
                ambiguous_row_share=float(d.ambiguous.mean()),reading_order_gap_checks=results,
                date_order_reading_continuity=continuity,source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                input=dict(path=str(path),size=path.stat().st_size,mtime_ns=path.stat().st_mtime_ns),
                note='仅比较日期解释与表读数、账期的一致性；不读取标签，不修改原始日期。账期只作为审计参考，不能据此直接认定日期错误或欺诈。')
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    main()
