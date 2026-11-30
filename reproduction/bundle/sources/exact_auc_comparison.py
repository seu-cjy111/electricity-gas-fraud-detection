"""Unweighted binary ROC-AUC comparison without floating cancellation gates."""
from fractions import Fraction
import numpy as np
from scipy.stats import rankdata

def auc_fraction(labels,scores):
    y=np.asarray(labels);p=np.asarray(scores,dtype='float64');assert y.ndim==p.ndim==1 and len(y)==len(p) and np.isin(y,[0,1]).all() and np.isfinite(p).all();positive=y==1;n=int(positive.sum());z=len(y)-n;assert n>0 and z>0;r=rankdata(p,method='average');twice_rank_sum=2*float(r[positive].sum());assert twice_rank_sum.is_integer() and twice_rank_sum<2**53;wins2=int(twice_rank_sum)-n*(n+1);assert 0<=wins2<=2*n*z;return Fraction(wins2,2*n*z)

def mean_gain(labels_by_split,candidate_scores,baseline_scores):
    assert len(labels_by_split)==len(candidate_scores)==len(baseline_scores)>0;deltas=[auc_fraction(y,c)-auc_fraction(y,b) for y,c,b in zip(labels_by_split,candidate_scores,baseline_scores)];return sum(deltas,Fraction(0))/len(deltas),deltas

def preflight():
    y=[0,1,0,1];perfect=[.1,.9,.2,.8];reverse=[.9,.1,.8,.2];assert auc_fraction(y,perfect)==1 and auc_fraction(y,reverse)==0 and auc_fraction([0,1],[.5,.5])==Fraction(1,2);m,d=mean_gain([y,y],[perfect,reverse],[reverse,perfect]);assert m==0 and d==[Fraction(1),Fraction(-1)];assert sum([Fraction(-243,38711618),Fraction(243,38711618)],Fraction(0))/2==0;print('Exact ROC-AUC checks passed: perfect/reverse ranking, ties, and exactly cancelling split gains.',flush=True)

if __name__=='__main__':preflight()
