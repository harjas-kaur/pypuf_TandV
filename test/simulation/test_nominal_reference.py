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


def test_nominal_reference_independent_of_same_seed_test_instance():
    grr_same_seed = []
    grr_indep = []
    N = 50000
    for seed in range(4):
        puf_ref = ArbiterPUF(n=64, seed=seed, noisiness=0.05)
        state_before = puf_ref.random.bit_generator.state
        ref = nominal_reference(puf_ref, N=N, seed=100 + seed, votes=11)
        assert puf_ref.random.bit_generator.state == state_before

        # Same-seed test instance must NOT reproduce the reference's first noisy read
        puf_test = ArbiterPUF(n=64, seed=seed, noisiness=0.05)
        grr_same_seed.append(float(reliability_at_point(puf_test, ref)[0]))

        # Independent noise stream on the same weights (shift noise PRNG only)
        puf_indep = ArbiterPUF(n=64, seed=seed, noisiness=0.05)
        puf_indep.random = np.random.default_rng(5000 + seed)
        grr_indep.append(float(reliability_at_point(puf_indep, ref)[0]))

    mean_same = float(np.mean(grr_same_seed))
    mean_indep = float(np.mean(grr_indep))
    p_est = mean_indep
    se = float(np.sqrt(p_est * (1.0 - p_est) / (N * 4)))
    assert mean_same < 0.995
    assert abs(mean_same - mean_indep) <= 3.0 * se + 1e-4


def test_majority_vote_uses_profile_sigma_eff():
    from pypuf.simulation.base import LTFArray
    from pypuf.simulation.delay import SimulationMajorityLTFArray
    from pypuf.simulation.tech_profile import load_tech_profile

    prof = load_tech_profile("ptm_45nm_hp")
    w = LTFArray.normal_weights(n=16, k=1, seed=11)
    maj = SimulationMajorityLTFArray(
        weight_array=w,
        transform="id",
        combiner="xor",
        vote_count=5,
        sigma_noise=0.5,
        seed=7,
        profile=prof,
        temperature=120.0,
        vdd=0.85,
    )
    challenges = random_inputs(n=16, N=64, seed=22)
    sub = maj.transform(challenges, maj.k)
    got = maj.majority_vote(sub)

    path_scales = maj._environment_path_scales()
    s_mean = float(path_scales[2].mean())
    sigma_eff = 0.5 * s_mean
    ref_rng = np.random.default_rng(7)
    evaled = LTFArray.ltf_eval(maj, sub, _path_scales=path_scales) + ref_rng.normal(loc=0, scale=sigma_eff, size=(len(sub), 1))
    noise = ref_rng.normal(scale=sigma_eff, size=(5, 64, 1))
    expected = np.sign(np.sum(np.sign(np.broadcast_to(evaled, (5, 64, 1)) + noise), axis=0))
    np.testing.assert_array_equal(got, expected)
