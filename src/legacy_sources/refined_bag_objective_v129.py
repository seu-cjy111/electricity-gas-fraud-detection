"""Versioned sharper customer pooling; old temperature math remains exact."""
import numpy as np
from scipy.special import expit
import multiple_instance_objective_v90 as legacy


def pool_terms(raw,client,nclients,base_margin,temperature=1.,counts=None):
    assert temperature in [.25,.35,.5,1.,2.]
    if temperature==1.:
        return legacy.pool_terms(raw,client,nclients,base_margin,counts)
    raw=np.asarray(raw,dtype='float64')
    client=np.asarray(client)
    assert raw.ndim==1 and raw.shape==client.shape and np.isfinite(raw).all()
    assert client.dtype.kind in 'iu' and client.min()>=0 and client.max()<nclients
    assert np.isfinite(base_margin)
    counts=np.bincount(client,minlength=nclients) if counts is None else counts
    assert len(counts)==nclients and counts.min()>0
    maximum=np.full(nclients,-np.inf)
    np.maximum.at(maximum,client,raw)
    numerator=np.exp((raw-maximum[client])/temperature)
    denominator=np.bincount(client,weights=numerator,minlength=nclients)
    attention=numerator/denominator[client]
    margin=maximum+temperature*np.log(denominator/counts)+base_margin
    assert np.isfinite(margin).all() and np.isfinite(attention).all()
    return margin,expit(margin),attention


def derivatives(raw,client,labels,base_margin,temperature=1.,counts=None):
    if temperature==1.:
        return legacy.derivatives(raw,client,labels,base_margin,counts)
    labels=np.asarray(labels,dtype='float64')
    assert labels.ndim==1 and np.isin(labels,[0,1]).all()
    _,probability,attention=pool_terms(raw,client,len(labels),base_margin,temperature,counts)
    scale=len(raw)/len(labels)
    b=probability-labels
    a=probability*(1-probability)
    gradient=scale*b[client]*attention
    # H = a*w*w.T + (b/tau)*(diag(w)-w*w.T). Gershgorin majorization.
    coefficient=b/temperature+np.abs(a-b/temperature)
    diagonal=scale*(a[client]*attention**2+coefficient[client]*attention*(1-attention))
    majorizer=np.maximum(diagonal,1e-12)
    assert np.isfinite(gradient).all() and np.isfinite(majorizer).all()
    return gradient,majorizer


def loss(raw,client,labels,base_margin,temperature=1.):
    margin,_,_=pool_terms(raw,client,len(labels),base_margin,temperature)
    return float((len(raw)/len(labels))*np.sum(np.logaddexp(0,margin)-np.asarray(labels)*margin))


def _flat_risk(raw,client,nclients,base_margin,temperature=1.):
    return pool_terms(raw,client,nclients,base_margin,temperature)[1]


class TemperedObjective(legacy.CustomerBagObjective):
    def __init__(self,client,labels,base_margin,temperature):
        super().__init__(client,labels,base_margin)
        assert temperature in [.25,.35,.5,2.]
        self.temperature=temperature

    def __call__(self,raw,dataset):
        if self._dataset is None:
            assert np.array_equal(dataset.get_label(),self.labels[self.client])
            assert dataset.get_weight() is None
            self._dataset=dataset
        else:
            assert dataset is self._dataset
        self.calls+=1
        return derivatives(raw,self.client,self.labels,self.base_margin,self.temperature,self.counts)


def _flat_objective(client,labels,base_margin,temperature=1.):
    if temperature==1.:
        return legacy.CustomerBagObjective(client,labels,base_margin)
    return TemperedObjective(client,labels,base_margin,temperature)


def objective(client,labels,base_margin,temperature=.5,mode="coverage",fuel=None):
    assert mode=='coverage'
    return _flat_objective(client,labels,base_margin,temperature)


def risk(raw,client,nclients,base_margin,temperature=.5,mode="coverage",fuel=None):
    assert mode=='coverage'
    return _flat_risk(raw,client,nclients,base_margin,temperature)
