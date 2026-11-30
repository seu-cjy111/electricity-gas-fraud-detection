"""Customer-level logistic loss over a log-mean-exp pool of invoice margins.

No invoice is asserted to be fraudulent. Each customer's observed label applies
to one pooled score. The diagonal Hessian majorizes the full bag Hessian by
Gershgorin's row-sum bound; it is not the elementwise exact second derivative.
"""
import numpy as np
from scipy.special import expit

NAME='customer_logmeanexp_logistic_v90'


def pool_terms(raw,client,nclients,base_margin,counts=None):
    raw=np.asarray(raw,dtype='float64')
    client=np.asarray(client)
    assert raw.ndim==1 and raw.shape==client.shape and np.isfinite(raw).all()
    assert client.dtype.kind in 'iu' and client.min()>=0 and client.max()<nclients
    assert np.isfinite(base_margin)
    counts=np.bincount(client,minlength=nclients) if counts is None else counts
    assert len(counts)==nclients and counts.min()>0
    maximum=np.full(nclients,-np.inf)
    np.maximum.at(maximum,client,raw)
    numerator=np.exp(raw-maximum[client])
    denominator=np.bincount(client,weights=numerator,minlength=nclients)
    attention=numerator/denominator[client]
    margin=maximum+np.log(denominator/counts)+base_margin
    probability=expit(margin)
    assert np.isfinite(margin).all() and np.isfinite(attention).all()
    return margin,probability,attention


def derivatives(raw,client,labels,base_margin,counts=None):
    labels=np.asarray(labels,dtype='float64')
    assert labels.ndim==1 and np.isin(labels,[0,1]).all()
    margin,probability,attention=pool_terms(raw,client,len(labels),base_margin,counts)
    scale=len(raw)/len(labels)
    b=probability-labels
    a=probability*(1-probability)
    gradient=scale*b[client]*attention
    # For each bag H = a*w*w.T + b*(diag(w)-w*w.T).
    # D_ii = H_ii + sum_{j!=i}|H_ij| gives D-H positive semidefinite.
    coefficient=b+np.abs(a-b)
    diagonal=scale*(a[client]*attention**2+coefficient[client]*attention*(1-attention))
    majorizer=np.maximum(diagonal,1e-12)
    assert np.isfinite(gradient).all() and np.isfinite(majorizer).all() and (majorizer>0).all()
    return gradient,majorizer


def loss(raw,client,labels,base_margin):
    labels=np.asarray(labels,dtype='float64')
    margin,_,_=pool_terms(raw,client,len(labels),base_margin)
    return float((len(raw)/len(labels))*np.sum(np.logaddexp(0,margin)-labels*margin))


def risk(raw,client,nclients,base_margin):
    return pool_terms(raw,client,nclients,base_margin)[1]


class CustomerBagObjective:
    def __init__(self,client,labels,base_margin):
        self.client=np.asarray(client).copy()
        self.labels=np.asarray(labels,dtype='float64').copy()
        self.counts=np.bincount(self.client,minlength=len(self.labels))
        assert self.counts.min()>0 and np.isin(self.labels,[0,1]).all()
        assert len(np.unique(self.labels))==2
        self.base_margin=float(base_margin)
        self.client.flags.writeable=False
        self.labels.flags.writeable=False
        self._dataset=None
        self.calls=0

    def __call__(self,raw,dataset):
        if self._dataset is None:
            assert np.array_equal(dataset.get_label(),self.labels[self.client])
            assert dataset.get_weight() is None, 'Customer balancing is already included in this objective'
            self._dataset=dataset
        else:
            assert dataset is self._dataset
        self.calls+=1
        return derivatives(raw,self.client,self.labels,self.base_margin,self.counts)
