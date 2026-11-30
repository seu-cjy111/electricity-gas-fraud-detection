"""Invoice-score aggregation and equal customer influence for the isolated probe."""
import numpy as np


def aggregate(prediction, client, slot, nclients):
    prediction = np.asarray(prediction, dtype='float64')
    client, slot = np.asarray(client), np.asarray(slot)
    assert prediction.shape == client.shape == slot.shape
    assert np.isfinite(prediction).all() and ((prediction >= 0) & (prediction <= 1)).all()
    assert client.min() >= 0 and client.max() < nclients
    assert slot.min() >= 0 and slot.max() < 16
    assert len(np.unique(client*16+slot)) == len(prediction)
    counts = np.bincount(client, minlength=nclients)
    assert counts.min() > 0
    matrix = np.zeros((nclients, 16), dtype='float64')
    matrix[client, slot] = prediction
    return dict(mean=matrix.sum(axis=1)/counts, maximum=matrix.max(axis=1),
                top3=np.partition(matrix, -3, axis=1)[:, -3:].sum(axis=1)/np.minimum(counts, 3))


def customer_weights(client, nclients):
    client = np.asarray(client)
    counts = np.bincount(client, minlength=nclients)
    assert counts.min() > 0
    weight = (len(client)/nclients)/counts[client]
    assert np.isfinite(weight).all() and (weight > 0).all()
    assert np.allclose(np.bincount(client, weights=weight, minlength=nclients), len(client)/nclients)
    return weight
