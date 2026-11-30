# -*- coding: utf-8 -*-
"""四种人工指定的模型输出融合方法；不使用标签。"""
import numpy as np
import pandas as pd


def combine(probabilities, weights, method='probability'):
    p = np.asarray(probabilities, dtype='float64')
    w = np.asarray(weights, dtype='float64')
    assert p.ndim == 2 and p.shape[1] == len(w)
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
    assert (w >= 0).all() and abs(float(w.sum())-1) < 1e-12
    if method == 'probability':
        result = sum(w[i]*p[:, i] for i in range(len(w)))
    elif method == 'rank':
        ranks = pd.DataFrame(p).rank(method='average', pct=True).to_numpy()
        result = sum(w[i]*ranks[:, i] for i in range(len(w)))
    elif method == 'geometric':
        result = np.exp(np.log(np.clip(p, 1e-12, 1)) @ w)
    elif method == 'logit':
        bounded = np.clip(p, 1e-7, 1-1e-7)
        value = np.log(bounded/(1-bounded)) @ w
        result = 1/(1+np.exp(-value))
    else:
        raise ValueError(method)
    return np.clip(result, 0, 1)
