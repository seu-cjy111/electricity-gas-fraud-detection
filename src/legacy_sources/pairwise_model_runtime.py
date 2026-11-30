"""Validate and dispatch the frozen sampled-pairwise LightGBM specification."""
import hashlib
from pathlib import Path
from pairwise_auc_objective import NAME, SampledPairwiseObjective, risk_from_margin

BASE = Path(__file__).resolve().parent


def validated_signature(spec):
    params = spec['parameters']
    signature = spec.get('pairwise_objective_signature')
    if params.get('objective')!=NAME:
        assert signature is None, 'Pairwise signature requires the pairwise objective'
        return None
    assert spec['kind']=='lightgbm'
    expected = dict(name=NAME,
        code_sha256=hashlib.sha256((BASE/'pairwise_auc_objective.py').read_bytes()).hexdigest(),
        seed=int(params.get('random_state', 42)), pairs_per_positive=8,
        prediction_transform='sigmoid_of_raw_margin', diagonal_curvature_majorizer=2)
    assert signature==expected, 'Pairwise objective source or interpretation differs from validation'
    assert params.get('scale_pos_weight') in (None, 1)
    assert not params.get('is_unbalance', False) and not params.get('class_weight')
    return signature


def training_parameters(spec, parameters):
    result = parameters.copy()
    signature = validated_signature(spec)
    if signature is not None:
        assert result['objective']==NAME
        result['objective'] = SampledPairwiseObjective(seed=signature['seed'],
            pairs_per_positive=signature['pairs_per_positive'])
    return result


def predict_pairwise(estimator, features, spec):
    assert validated_signature(spec) is not None
    return risk_from_margin(estimator.predict(features, raw_score=True))
