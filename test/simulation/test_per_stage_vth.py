from dataclasses import replace
import numpy as np
import pytest

from pypuf.io import random_inputs
from pypuf.simulation.bistable import BistableRingPUF, XORBistableRingPUF
from pypuf.simulation.delay import (
    ArbiterPUF,
    FeedForwardArbiterPUF,
    XORArbiterPUF,
    XORFeedForwardArbiterPUF,
)
from pypuf.simulation.tech_profile import TechProfile, load_tech_profile


def _make_vth_profile(vth_sigma: float = 0.025) -> TechProfile:
    """Create a synthetic 65nm-like TechProfile with configurable Pelgrom vth_sigma."""
    return TechProfile(
        name="test_65nm_vth",
        source="synthetic",
        architecture="bulk_lp",
        T_nom_C=25.0,
        V_nom=1.1,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.75,
        vdd_max=1.45,
        V_th0=0.40,
        k_T=0.0012,
        m=1.2,
        alpha=1.6,
        vth_sigma=vth_sigma,
    )


def test_vectorized_scaling_factor_nominal_is_exact_one() -> None:
    prof = _make_vth_profile(vth_sigma=0.025)
    rng = np.random.default_rng(42)
    vth_delta = rng.normal(0.0, 0.025, size=(4, 64))

    s_nom = prof.scaling_factor(prof.T_nom_C, prof.V_nom, vth_delta=vth_delta)
    assert isinstance(s_nom, np.ndarray)
    assert s_nom.shape == (4, 64)
    np.testing.assert_allclose(s_nom, 1.0, rtol=1e-15, atol=1e-15)


def test_scaling_factor_rejects_subthreshold_vth_delta() -> None:
    prof = _make_vth_profile(vth_sigma=0.05)
    # At T_min_C=0.0, v_th = 0.40 - 0.0012*(0 - 25) = 0.43V.
    # At vdd_min=0.75, delta=0.35 pushes v_th_t = 0.78 >= 0.75 -> ValueError
    bad_delta = np.zeros((1, 8))
    bad_delta[0, 3] = 0.35
    with pytest.raises(ValueError, match="exceed V_th"):
        prof.scaling_factor(prof.T_min_C, prof.vdd_min, vth_delta=bad_delta)

    # Also check V_nom <= V_th0 + delta (using vdd_max so eff_v > v_th_t passes)
    bad_nom_delta = np.zeros((1, 8))
    bad_nom_delta[0, 0] = prof.V_nom - prof.V_th0 + 0.01
    with pytest.raises(ValueError, match="Nominal VDD"):
        prof.scaling_factor(prof.T_nom_C, prof.vdd_max, vth_delta=bad_nom_delta)


def test_super_threshold_safety_at_worst_corner_with_large_vth_sigma() -> None:
    # Large vth_sigma=0.05 on a tight-headroom node should still stay super-threshold
    tight_prof = TechProfile(
        name="test_16nm_tight",
        source="synthetic",
        architecture="finfet",
        T_nom_C=25.0,
        V_nom=0.80,
        T_min_C=0.0,
        T_max_C=125.0,
        vdd_min=0.56,
        vdd_max=1.04,
        V_th0=0.263,
        k_T=0.0010,
        m=1.1,
        alpha=1.3,
        vth_sigma=0.05,
    )
    headroom = tight_prof.vth_headroom(min_overdrive=0.02)
    assert headroom > 0.0

    puf = XORArbiterPUF(n=64, k=4, seed=7, noisiness=0.0, profile=tight_prof)
    assert puf._vth_delta is not None
    assert puf._vth_delta.shape == (4, 64)
    assert np.all(np.abs(puf._vth_delta) <= min(3.0 * 0.05, headroom) + 1e-15)

    # Must evaluate cleanly at worst-case corner (T_min_C, vdd_min)
    challenges = random_inputs(N=100, n=64, seed=11)
    res = puf.r_eval(1, challenges, temperature=tight_prof.T_min_C, vdd=tight_prof.vdd_min)
    assert res.shape == (100, 1, 1)


def test_vth_clip_respects_profile_floor_and_reports_clipped_fraction() -> None:
    profile = replace(
        load_tech_profile("ptm_16nm_hp", allow_unusable=True),
        vth_sigma=0.25,
    )
    with pytest.warns(
        UserWarning,
        match=r"TechProfile 'ptm_16nm_hp'.*\d+\.\d+% of devices \(\d+/\d+\) will sit on a clip",
    ):
        puf = XORArbiterPUF(n=64, k=4, seed=7, noisiness=0.0, profile=profile)

    assert puf._vth_delta is not None
    min_stage_vth = max(0.1, 0.3 * profile.V_th0)
    assert np.all(profile.V_th0 + puf._vth_delta >= min_stage_vth - 1e-15)
    max_temperature_vth = max(profile.v_th(profile.T_min_C), profile.v_th(profile.T_max_C))
    assert max_temperature_vth + np.max(puf._vth_delta) <= profile.fit_window_v[0] - 0.15 + 1e-15


def test_static_vth_delta_across_r_eval_sweeps_and_chain_slicing() -> None:
    prof = _make_vth_profile(vth_sigma=0.025)
    puf = XORArbiterPUF(n=32, k=3, seed=5, noisiness=0.0, profile=prof)
    assert puf._vth_delta is not None
    vth_snapshot = puf._vth_delta.copy()

    challenges = random_inputs(N=200, n=32, seed=99)
    _ = puf.r_eval(2, challenges, temperature=120.0, vdd=0.80)
    _ = puf.r_eval(2, challenges, temperature=0.0, vdd=1.40)

    # _vth_delta must never be mutated or re-drawn across r_eval sweeps
    np.testing.assert_array_equal(puf._vth_delta, vth_snapshot)

    # XORArbiterPUF.chain(idx) must slice the exact row of _vth_delta
    chain_1 = puf.chain(1)
    assert chain_1._vth_delta is not None
    np.testing.assert_array_equal(chain_1._vth_delta, vth_snapshot[1:2, :])


@pytest.mark.parametrize(
    "make_puf",
    [
        lambda prof: ArbiterPUF(n=64, seed=1, noisiness=0.0, profile=prof),
        lambda prof: FeedForwardArbiterPUF(n=64, ff=[(2, 5), (4, 7)], seed=1, noisiness=0.0, profile=prof),
        lambda prof: XORFeedForwardArbiterPUF(n=64, k=3, ff=[(2, 5), (4, 7)], seed=1, noisiness=0.0, profile=prof),
    ],
    ids=["ArbiterPUF", "FeedForwardArbiterPUF", "XORFeedForwardArbiterPUF"],
)
def test_deterministic_grr_vshape_with_per_stage_vth_mismatch(make_puf) -> None:
    prof = _make_vth_profile(vth_sigma=0.030)
    puf = make_puf(prof)
    challenges = random_inputs(N=2000, n=64, seed=123)

    r_nom = puf.eval(challenges)

    def grr_at(temp: float, vdd: float) -> float:
        r_env = puf.r_eval(1, challenges, temperature=temp, vdd=vdd)[:, :, 0]
        return float(np.mean(r_env == r_nom[:, None]))

    # Nominal point must have GRR == 1.0
    assert grr_at(prof.T_nom_C, prof.V_nom) == pytest.approx(1.0)

    # Temperature sweep at nominal Vdd: drops on both sides of T_nom_C
    assert grr_at(prof.T_min_C, prof.V_nom) < 1.0
    assert grr_at(prof.T_max_C, prof.V_nom) < 1.0

    # Voltage sweep at nominal T: drops on both sides of V_nom
    assert grr_at(prof.T_nom_C, prof.vdd_min) < 1.0
    assert grr_at(prof.T_nom_C, prof.vdd_max) < 1.0


def test_bistable_pufs_support_per_stage_vth_mismatch() -> None:
    prof = _make_vth_profile(vth_sigma=0.025)
    rng = np.random.default_rng(17)
    w_single = rng.normal(0.0, 1.0, size=(33,))
    w_xor = rng.normal(0.0, 1.0, size=(2, 33))

    br = BistableRingPUF(n=32, weights=w_single, profile=prof)
    xbr = XORBistableRingPUF(n=32, k=2, weights=w_xor, profile=prof)
    assert br._vth_delta is not None and br._vth_delta.shape == (1, 32)
    assert xbr._vth_delta is not None and xbr._vth_delta.shape == (2, 32)

    challenges = random_inputs(N=500, n=32, seed=21)
    r_nom = xbr.eval(challenges)
    r_hot_low = xbr.r_eval(1, challenges, temperature=prof.T_max_C, vdd=prof.vdd_min)[:, 0, 0]
    assert np.mean(r_hot_low == r_nom) < 1.0


def test_backward_compatibility_vanilla_and_zero_vth_sigma() -> None:
    challenges = random_inputs(N=500, n=64, seed=42)

    # Vanilla mode (profile=None)
    puf_vanilla = ArbiterPUF(n=64, seed=2, noisiness=0.0)
    assert puf_vanilla._vth_delta is None
    assert puf_vanilla.eval(challenges).shape == (500,)

    # Zero vth_sigma on alpha_power_vth profile leaves _vth_delta as None
    prof_zero = _make_vth_profile(vth_sigma=0.0)
    puf_zero = FeedForwardArbiterPUF(n=64, ff=[(2, 5)], seed=3, noisiness=0.0, profile=prof_zero)
    assert puf_zero._vth_delta is None
    r_nom = puf_zero.eval(challenges)
    r_off = puf_zero.r_eval(1, challenges, temperature=120.0, vdd=0.80)[:, 0, 0]
    np.testing.assert_array_equal(r_nom, r_off)
