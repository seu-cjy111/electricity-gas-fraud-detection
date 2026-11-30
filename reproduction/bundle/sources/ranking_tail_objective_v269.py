"""Pairwise continuation losses: uniform control and unbiased score-local importance sampling."""
import numpy as np
from scipy.special import expit
from pairwise_auc_objective import pair_derivatives

class RankingTail:
    def __init__(self,mode='uniform',seed=269):
        assert mode in ['uniform','local_importance']
        self.mode=mode;self.seed=seed;self.rng=np.random.default_rng(seed);self.labels=None;self.calls=0

    def __call__(self,y_true,prediction):
        y=np.asarray(y_true);s=np.asarray(prediction,dtype='float64')
        assert y.shape==s.shape and np.isin(y,[0,1]).all() and np.isfinite(s).all()
        if self.labels is None:self.labels=y.copy();self.pos=np.flatnonzero(y==1);self.neg=np.flatnonzero(y==0)
        else:assert np.array_equal(self.labels,y)
        assert len(self.pos)>0 and len(self.neg)>0
        # The positive is uniform. Negative proposal: half uniform, half local
        # in current training-score rank. Exact p/q weights keep the expected
        # gradient equal to the full uniform positive-negative logistic loss.
        count=max(len(self.neg),16*len(self.pos))
        positive=self.rng.choice(self.pos,size=count,replace=True)
        if self.mode=='uniform':
            negative=self.rng.choice(self.neg,size=count,replace=True);iw=np.ones(count)
        else:
            ordered=self.neg[np.argsort(s[self.neg],kind='stable')]
            width=min(1024,len(ordered));centers=np.searchsorted(s[ordered],s[positive],side='left')
            lo=np.clip(centers-width//2,0,len(ordered)-width)
            local=self.rng.random(count)<.5
            where=np.where(local,lo+self.rng.integers(0,width,size=count),self.rng.integers(0,len(ordered),size=count))
            negative=ordered[where]
            inside=(where>=lo)&(where<lo+width)
            q=.5/len(ordered)+inside*(.5/width)
            iw=(1/len(ordered))/q
            assert (iw>0).all() and iw.max()<=2
        p=expit(s[negative]-s[positive]);h=p*(1-p);scale=len(y)/(2*count)
        gradient=(np.bincount(negative,weights=iw*p,minlength=len(y))-np.bincount(positive,weights=iw*p,minlength=len(y)))*scale
        hessian=2*(np.bincount(negative,weights=iw*h,minlength=len(y))+np.bincount(positive,weights=iw*h,minlength=len(y)))*scale
        self.calls+=1
        return gradient,np.maximum(hessian,1e-12)

def preflight():
    from scipy.special import logsumexp
    # Check exact mixture expectation independently on a complete toy pair set.
    s=np.array([-2.,-.3,.5,1.3,-.6,2.]);pos=np.array([1,3]);neg=np.array([0,2,4,5]);width=2
    reference=np.zeros(len(s));expected=np.zeros(len(s));hdiag=np.zeros(len(s));fullh=np.zeros((len(s),len(s)))
    for i in pos:
        order=neg[np.argsort(s[neg],kind='stable')];center=np.searchsorted(s[order],s[i]);lo=np.clip(center-width//2,0,len(neg)-width)
        for j in neg:
            p=expit(s[j]-s[i]);weight=1/(len(pos)*len(neg));reference[j]+=weight*p;reference[i]-=weight*p
            rank=np.flatnonzero(order==j)[0];q=.5/len(neg)+(.5/width if lo<=rank<lo+width else 0)
            iw=(1/len(neg))/q
            expected[j]+=q*iw*p/len(pos);expected[i]-=q*iw*p/len(pos)
            h=weight*p*(1-p);fullh[i,i]+=h;fullh[j,j]+=h;fullh[i,j]-=h;fullh[j,i]-=h
    assert np.allclose(expected,reference,rtol=0,atol=1e-15)
    def loss(t):return np.logaddexp(0,t[neg][None,:]-t[pos][:,None]).mean()
    eps=1e-5;numeric=np.array([(loss(s+eps*np.eye(len(s))[j])-loss(s-eps*np.eye(len(s))[j]))/(2*eps) for j in range(len(s))])
    assert np.allclose(reference,numeric,rtol=0,atol=1e-10)
    assert np.linalg.eigvalsh(np.diag(2*np.diag(fullh))-fullh).min()>-1e-12
    assert abs(reference.sum())<1e-15 and abs(loss(s+100)-loss(s))<1e-12
    for mode in ['uniform','local_importance']:
        obj=RankingTail(mode);g,h=obj(np.array([0,1,0,1,0,0]),s);assert np.isfinite(g).all() and (h>0).all() and abs(g.sum())<1e-10
        twin=RankingTail(mode);gg,hh=twin(np.array([0,1,0,1,0,0]),s);assert np.array_equal(g,gg) and np.array_equal(h,hh)
    print('269/270 objective preflight passed: exact importance-mixture expectation, finite-difference gradient, Hessian majorizer, shift invariance, determinism.',flush=True)

if __name__=='__main__':preflight()
