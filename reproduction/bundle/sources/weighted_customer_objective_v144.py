"""Positive-class weighting of the proven customer-bag loss and Hessian bound."""
import numpy as np
from refined_bag_objective_v129 import objective as unweighted,pool_terms


class WeightedCustomerObjective:
    def __init__(self,client,labels,base_margin,temperature,positive_weight):
        assert 0<positive_weight<=4
        self.inner=unweighted(client,labels,base_margin,temperature,'coverage')
        self.row_weights=np.where(np.asarray(labels)[client]==1,float(positive_weight),1.)

    def __call__(self,raw,dataset):
        gradient,diagonal=self.inner(raw,dataset)
        return gradient*self.row_weights,diagonal*self.row_weights


def loss(raw,client,labels,base_margin,temperature,positive_weight):
    margin,_,_=pool_terms(raw,client,len(labels),base_margin,temperature)
    weights=np.where(np.asarray(labels)==1,positive_weight,1.)
    return float((len(raw)/len(labels))*np.sum(weights*(np.logaddexp(0,margin)-np.asarray(labels)*margin)))
