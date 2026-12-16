import numpy as np
import pytest

from pypuf.io import random_inputs
from pypuf.metrics import nominal_reference, reliability_at_point
from pypuf.simulation import ArbiterPUF


@pytest.mark.parametrize("votes", [0, -1, 2, 4])
def test_nominal_reference_requires_positive_odd_votes(votes):
    puf = ArbiterPUF(n=64, seed=1, noisiness=0.05)
    with pytest.raises(ValueError, match="positive odd integer"):
        nominal_reference(puf, N=10, seed=2, votes=votes)


def test_nominal_reference_shape():
    puf = ArbiterPUF(n=64, seed=1, noisiness=0.05)
    reference = nominal_reference(puf, N=13, seed=7, votes=11)
    assert reference.responses.shape == (13, 1, 11)
    assert reference.challenges.shape == (13, 64)


@pytest.mark.parametrize("noisiness,expected_exact", [(0.0, True), (0.05, False)])
def test_nominal_reliability_at_nominal(noisiness, expected_exact):
    puf = ArbiterPUF(n=64, seed=1, noisiness=noisiness)
    reference = nominal_reference(puf, N=2000, seed=2, votes=11)
    value = float(reliability_at_point(puf, reference)[0])
    if expected_exact:
        assert value == 1.0
    else:
        assert value < 1.0


def test_eleven_votes_improve_nominal_reliability_on_average():
    values_1 = []
    values_11 = []
    for seed in range(5):
        puf = ArbiterPUF(n=64, seed=seed, noisiness=0.05)
        one = nominal_reference(puf, N=1000, seed=100 + seed, votes=1)
        eleven = nominal_reference(puf, N=1000, seed=100 + seed, votes=11)
        values_1.append(float(reliability_at_point(puf, one)[0]))
        values_11.append(float(reliability_at_point(puf, eleven)[0]))
    assert np.mean(values_11) >= np.mean(values_1)
