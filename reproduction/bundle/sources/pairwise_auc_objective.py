"""Sampled pairwise logistic derivatives for a bounded LightGBM experiment.

Only the labels supplied to the training objective are used. This is an
experimental surrogate for ranking, not a guarantee of improved validation AUC.
"""
import numpy as np
from scipy.special import expit

NAME = 'sampled_pairwise_auc_logistic_v1'


def pair_derivatives(scores, positive, negative, scale):
    """Return exact sampled gradients and a positive diagonal Hessian majorizer."""
    scores = np.asarray(scores, dtype='float64')
    positive, negative = np.asarray(positive), np.asarray(negative)
    assert positive.ndim == negative.ndim == 1 and len(positive) == len(negative)
    assert len(positive) > 0 and scale > 0 and np.isfinite(scores).all()
    probability = expit(scores[negative] - scores[positive])
    curvature = probability * (1 - probability)
    n = len(scores)
    gradient = (np.bincount(negative, weights=probability, minlength=n) -
        np.bincount(positive, weights=probability, minlength=n)) * scale
    diagonal = (np.bincount(negative, weights=curvature, minlength=n) +
        np.bincount(positive, weights=curvature, minlength=n)) * scale
    # Each pair contributes h[[1,-1],[-1,1]]. Twice its diagonal is a
    # positive-semidefinite upper bound, suitable for the diagonal interface.
    majorizer = np.maximum(2 * diagonal, 1e-12)
    assert gradient.shape == majorizer.shape == scores.shape
    assert np.isfinite(gradient).all() and np.isfinite(majorizer).all()
    return gradient, majorizer


class SampledPairwiseObjective:
    def __init__(self, seed=42, pairs_per_positive=8):
        assert isinstance(pairs_per_positive, int) and pairs_per_positive >= 1
        self.seed = seed
        self.pairs_per_positive = pairs_per_positive
        self.rng = np.random.default_rng(seed)
        self._labels = None
        self.calls = 0

    def __call__(self, y_true, raw_prediction):
        labels = np.asarray(y_true, dtype='float64')
        prediction = np.asarray(raw_prediction, dtype='float64')
        assert labels.ndim == 1 and labels.shape == prediction.shape
        assert np.isin(labels, [0, 1]).all()
        if self._labels is None:
            self._labels = labels.copy()
            self.positive = np.flatnonzero(labels == 1)
            self.negative = np.flatnonzero(labels == 0)
            assert len(self.positive) and len(self.negative), 'Both training classes are required'
        else:
            assert np.array_equal(labels, self._labels), 'An objective instance belongs to one training set'
        # Cover every negative at least once, then every positive at least
        # pairs_per_positive times. Both draws sample uniformly from the
        # opposite class; their expected normalized pair loss is the same.
        positive = np.concatenate([
            self.rng.choice(self.positive, size=len(self.negative), replace=True),
            np.repeat(self.positive, self.pairs_per_positive)])
        negative = np.concatenate([
            self.negative,
            self.rng.choice(self.negative, size=len(self.positive)*self.pairs_per_positive, replace=True)])
        scale = len(labels) / (2 * len(positive))
        gradient, hessian = pair_derivatives(prediction, positive, negative, scale)
        self.calls += 1
        return gradient, hessian


def risk_from_margin(raw_prediction):
    """A fixed monotone transform into the score range required by CSV checks."""
    raw = np.asarray(raw_prediction, dtype='float64')
    assert np.isfinite(raw).all()
    return expit(raw)
