"""Check exact gradients, a PSD Hessian bound and stable customer pooling."""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.special import expit
from multiple_instance_objective_v90 import pool_terms,derivatives,loss,risk

BASE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    cid=np.array([0,0,0,1,1,2,2,2],dtype='int32')
    y=np.array([1.,0.,1.])
    base=np.log(2.)
    rng=np.random.default_rng(19)
    worst_gradient,worst_eigenvalue=0.,0.
    for _ in range(12):
        raw=rng.normal(size=len(cid))*2
        grad,hess=derivatives(raw,cid,y,base)
        eps=1e-5
        numerical=np.empty(len(raw))
        full_hessian=np.empty((len(raw),len(raw)))
        for i in range(len(raw)):
            plus,minus=raw.copy(),raw.copy()
            plus[i]+=eps
            minus[i]-=eps
            numerical[i]=(loss(plus,cid,y,base)-loss(minus,cid,y,base))/(2*eps)
            full_hessian[:,i]=(derivatives(plus,cid,y,base)[0]-derivatives(minus,cid,y,base)[0])/(2*eps)
        error=float(np.max(np.abs(grad-numerical)))
        eigenvalue=float(np.linalg.eigvalsh(np.diag(hess)-(full_hessian+full_hessian.T)/2).min())
        worst_gradient=max(worst_gradient,error)
        worst_eigenvalue=min(worst_eigenvalue,eigenvalue)
        assert error<2e-8 and eigenvalue>-2e-7
        _,p,attention=pool_terms(raw,cid,len(y),base)
        assert np.allclose(np.bincount(cid,weights=attention),1.)
        assert np.allclose(np.bincount(cid,weights=grad),(len(raw)/len(y))*(p-y))
        order=rng.permutation(len(raw))
        assert np.allclose(risk(raw[order],cid[order],len(y),base),p)
    single=np.array([-.7,1.2])
    g,h=derivatives(single,np.array([0,1]),np.array([0.,1.]),base)
    p=expit(single+base)
    assert np.allclose(g,p-[0.,1.]) and np.allclose(h,p*(1-p))
    extreme=np.array([1000.,999.,-1000.,-999.])
    g,h=derivatives(extreme,np.array([0,0,1,1]),np.array([0.,1.]),-3.)
    assert np.isfinite(g).all() and np.isfinite(h).all() and (h>0).all()
    constant=risk(np.zeros(8),cid,3,base)
    assert np.allclose(constant,expit(base))
    result=dict(passed=True,synthetic_only=True,classifier_training=False,
        objective_sha256=digest(BASE/'multiple_instance_objective_v90.py'),
        check_sha256=digest(Path(__file__)),maximum_gradient_error=worst_gradient,
        minimum_majorizer_minus_hessian_eigenvalue=worst_eigenvalue,
        single_bill_logistic_equivalence=True,stable_extreme_margins=True,customer_permutation_invariant=True)
    (BASE/'outputs/continuous_search/multiple_instance90_math_preflight.json').write_text(
        json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
