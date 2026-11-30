"""Hierarchical fuel pooling and sampled customer-ranking invoice objectives.

All derivatives apply to one label per customer; no invoice-level labels assumed.
Positive diagonal Hessians are full-Hessian Gershgorin majorizers.
"""
import numpy as np
from scipy.special import expit
from tempered_bag_objective_v95 import pool_terms as flat_pool


def fuel_terms(raw,client,fuel,nclients,base_margin,temperature=.5,outer_temperature=1.):
    raw=np.asarray(raw,dtype='float64');client=np.asarray(client);fuel=np.asarray(fuel,dtype='int32')
    assert raw.shape==client.shape==fuel.shape and np.isfinite(raw).all() and np.isin(fuel,[0,1]).all()
    assert temperature>0 and outer_temperature>0
    group=client*2+fuel
    counts=np.bincount(group,minlength=nclients*2)
    present=counts>0
    mx=np.full(nclients*2,-np.inf);np.maximum.at(mx,group,raw)
    numerator=np.exp((raw-mx[group])/temperature)
    denominator=np.bincount(group,weights=numerator,minlength=nclients*2)
    w=numerator/denominator[group]
    z=np.full(nclients*2,-np.inf)
    z[present]=mx[present]+temperature*np.log(denominator[present]/counts[present])
    z=z.reshape(nclients,2)
    top=z.max(axis=1)
    assert np.isfinite(top).all()
    outer=np.exp((z-top[:,None])/outer_temperature)
    q=outer/outer.sum(axis=1,keepdims=True)
    margin=top+outer_temperature*np.log(outer.sum(axis=1)/present.reshape(nclients,2).sum(axis=1))+base_margin
    v=q.reshape(-1)[group]*w
    return margin,expit(margin),v,w,q.reshape(-1)[group]


def fuel_derivatives(raw,client,fuel,labels,base_margin,temperature=.5,outer_temperature=1.):
    _,p,v,w,q=fuel_terms(raw,client,fuel,len(labels),base_margin,temperature,outer_temperature)
    scale=len(raw)/len(labels)
    a=p*(1-p);b=p-labels
    ai,bi=a[client],b[client]
    diag=ai*v*v+bi*(q*w*(1-w)/temperature+q*(1-q)*w*w/outer_temperature)
    within=np.abs(ai*q*q+bi*q*((1-q)/outer_temperature-1/temperature))*w*(1-w)
    across=np.abs(ai-bi/outer_temperature)*v*(1-q)
    return scale*bi*v,np.maximum(scale*(diag+within+across),1e-12)


def fuel_loss(raw,client,fuel,labels,base_margin,temperature=.5,outer_temperature=1.):
    z=fuel_terms(raw,client,fuel,len(labels),base_margin,temperature,outer_temperature)[0]
    return float(len(raw)/len(labels)*np.sum(np.logaddexp(0,z)-labels*z))


def pair_terms(raw,client,labels,base_margin,positive,negative,temperature=.5):
    z,_,w=flat_pool(raw,client,len(labels),base_margin,temperature)
    probability=expit(z[negative]-z[positive])
    curvature=probability*(1-probability)
    scale=len(raw)/(2*len(positive))
    g=scale*(np.bincount(negative,weights=probability,minlength=len(labels))-
             np.bincount(positive,weights=probability,minlength=len(labels)))
    d=scale*(np.bincount(negative,weights=curvature,minlength=len(labels))+
             np.bincount(positive,weights=curvature,minlength=len(labels)))
    gi,di=g[client],d[client]
    diag=di*w*w+(gi/temperature+np.abs(di-gi/temperature))*w*(1-w)+di*w
    return g[client]*w,np.maximum(diag,1e-12)


def pair_loss(raw,client,labels,base_margin,positive,negative,temperature=.5):
    z=flat_pool(raw,client,len(labels),base_margin,temperature)[0]
    return float(len(raw)/(2*len(positive))*np.logaddexp(0,z[negative]-z[positive]).sum())


class StructuralObjective:
    def __init__(self,client,labels,base_margin,temperature=.5,mode='fuel',fuel=None,seed=42):
        self.client=np.asarray(client);self.labels=np.asarray(labels,dtype='float64')
        self.base_margin=base_margin;self.temperature=temperature;self.mode=mode
        self.fuel=np.asarray(fuel) if fuel is not None else None
        self.rng=np.random.default_rng(seed);self._dataset=None;self.calls=0
        assert np.bincount(self.client,minlength=len(self.labels)).min()>0
        assert np.isin(self.labels,[0,1]).all()
        self.positive=np.flatnonzero(self.labels==1);self.negative=np.flatnonzero(self.labels==0)
        assert len(self.positive) and len(self.negative)
    def __call__(self,raw,dataset):
        if self._dataset is None:
            assert np.array_equal(dataset.get_label(),self.labels[self.client]) and dataset.get_weight() is None
            self._dataset=dataset
        else:assert dataset is self._dataset
        self.calls+=1
        if self.mode=='fuel':return fuel_derivatives(raw,self.client,self.fuel,self.labels,self.base_margin,self.temperature)
        assert self.mode=='pairwise'
        positive=np.concatenate([self.rng.choice(self.positive,len(self.negative)),np.repeat(self.positive,8)])
        negative=np.concatenate([self.negative,self.rng.choice(self.negative,len(self.positive)*8)])
        return pair_terms(raw,self.client,self.labels,self.base_margin,positive,negative,self.temperature)


def objective(client,labels,base_margin,temperature=.5,mode='fuel',fuel=None):
    if mode=='coverage':
        from tempered_bag_objective_v95 import objective as old
        return old(client,labels,base_margin,temperature)
    return StructuralObjective(client,labels,base_margin,temperature,mode,fuel)


def risk(raw,client,nclients,base_margin,temperature=.5,mode='fuel',fuel=None):
    if mode=='fuel':return fuel_terms(raw,client,fuel,nclients,base_margin,temperature)[1]
    return flat_pool(raw,client,nclients,base_margin,temperature)[1]
