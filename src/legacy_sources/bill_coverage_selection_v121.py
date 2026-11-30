"""Keep every original selected bill, then cover the remaining chronology."""
import numpy as np


def extend(p, keep, budget):
    assert budget in [24, 32]
    result = keep.copy()
    remaining = p.loc[~keep, ['cid', 'fuel']]
    if len(remaining):
        group = remaining.groupby(['cid', 'fuel'], sort=False)
        size = group.cid.transform('size')
        position = group.cumcount()
        extra = budget - 16
        extent = (size - 1).clip(lower=1)
        nearest = np.rint(np.rint(position * (extra - 1) / extent) * extent / (extra - 1))
        result.loc[remaining.index] = size.le(extra) | position.eq(nearest)
    assert result.loc[keep].all()
    actual = p.loc[result].groupby(['cid', 'fuel'], sort=False).size()
    expected = p.groupby(['cid', 'fuel'], sort=False).size().clip(upper=budget)
    assert actual.equals(expected)
    return result
