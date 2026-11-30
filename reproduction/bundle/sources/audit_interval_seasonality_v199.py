"""Feasibility only: do bill coverage patterns identify seasonal harmonics? No labels/fits."""
from pathlib import Path
import sys,json,time,hashlib
BASE=Path(__file__).resolve().parent;sys.path.insert(0,str(BASE/'.packages'))
import numpy as np,pandas as pd
OUT=BASE/'outputs/v199_interval_feasibility'

def design(end,period):
    n=len(end);x=np.zeros((n,5));x[:,0]=1
    for offset in range(24):
        mask=period>offset;theta=2*np.pi*((end[mask]-offset)%12)/12
        for h in [1,2]:x[mask,2*h-1]+=np.cos(h*theta)/period[mask];x[mask,2*h]+=np.sin(h*theta)/period[mask]
    return x

def main():
    OUT.mkdir(exist_ok=True);start=time.monotonic()
    # Under a known harmonic monthly usage law, interval means identify the law
    # only when the coverage design has sufficient rank. This is not real AUC.
    periods=np.tile(np.array([1,2,4,3,2,1,4]),12);ends=24000+np.cumsum(periods);a=design(ends,periods);beta=np.array([1,.6,0,0,.2]);recovered=np.linalg.lstsq(a,a@beta,rcond=None)[0];assert np.linalg.matrix_rank(a)==5 and np.allclose(recovered,beta,atol=1e-10)
    unidentifiable=design(np.arange(24)*12,np.full(24,12));assert np.linalg.matrix_rank(unidentifiable,tol=1e-8)==1
    path=BASE/'outputs/v32_corrected_dates/input_view/train/invoice_train.csv'
    p=pd.read_csv(path,usecols=['client_id','counter_type','invoice_date','months_number'],nrows=150000);p=p.loc[p.client_id.ne(p.client_id.iloc[-1])];ids=p.client_id.drop_duplicates().iloc[:1000];p=p.loc[p.client_id.isin(ids)].copy()
    d=pd.to_datetime(p.invoice_date,format='%Y-%m-%d',errors='coerce');n=pd.to_numeric(p.months_number,errors='coerce');valid=d.notna()&n.between(1,24)&n.mod(1).eq(0)&p.counter_type.isin(['ELEC','GAZ']);p=p.loc[valid].reset_index(drop=True);d=d.loc[valid];n=n.loc[valid]
    a=design((d.dt.year*12+d.dt.month-1).to_numpy(dtype='int64'),n.to_numpy(dtype='int64'));rows=[]
    for (client,fuel),ix in p.groupby(['client_id','counter_type'],sort=False).indices.items():
        z=a[ix];rows.append(dict(fuel=fuel,bills=len(ix),rank=int(np.linalg.matrix_rank(z,tol=1e-8))))
    result=dict(phase='feasibility_complete_only',real_model_trained=False,auc_not_measured=True,labels_used=False,not_random_population_sample=True,source=str(path.relative_to(BASE)),sample='First1000 completed client groups within first150000 corrected training invoices.',
        customers=len(ids),customer_fuel_pairs=len(rows),valid_bills=len(p),analytic_known_curve_recovery_passed=True,analytic_annual_bill_unidentifiable_passed=True,
        by_fuel={fuel:dict(pairs=sum(r['fuel']==fuel for r in rows),full_rank_pairs=sum(r['fuel']==fuel and r['rank']==5 for r in rows),at_least_three_directions=sum(r['fuel']==fuel and r['rank']>=3 for r in rows),median_bills=float(np.median([r['bills'] for r in rows if r['fuel']==fuel]))) for fuel in ['ELEC','GAZ']},
        code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=round(time.monotonic()-start,2),
        inference='Coverage patterns support a regularized interval seasonal model for some customers. Rank and synthetic recovery do not demonstrate real fraud predictive benefit. Unidentifiable customers need shrinkage/missing indicators.')
    (OUT/'report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8');print(json.dumps(result,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
