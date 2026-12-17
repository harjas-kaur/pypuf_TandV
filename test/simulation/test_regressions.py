from dataclasses import replace

import numpy as np
import pytest

from pypuf.simulation import InterposePUF, XORArbiterPUF
from pypuf.simulation.tech_profile import TechProfile, load_tech_profile


def _profile(vth_sigma: float = 0.0) -> TechProfile:
    return TechProfile(
        name="regression",
        source="test",
        architecture="test",
        T_nom_C=25.0,
        V_nom=1.2,
        T_min_C=0.0,
        T_max_C=100.0,
        vdd_min=0.8,
        vdd_max=1.4,
        V_th0=0.3,
        k_T=0.0005,
        m=1.5,
        alpha=1.2,
        vth_sigma=vth_sigma,
    )


def test_one_axis_overrides_keep_the_other_coordinate_nominal_and_restore_nested_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    puf = XORArbiterPUF(
        n=8,
        k=2,
        seed=3,
        profile=_profile(),
    )
    initial = (puf.profile, puf.temperature, puf.vdd, puf.m, puf.alpha)
    profile = puf.profile
    assert profile is not None
    assert puf.temperature == profile.T_nom_C
    assert puf.vdd == profile.V_nom

    with pytest.raises(RuntimeError, match="restore nested state"):
        with puf._temporary_env(temperature=40.0):
            assert puf.temperature == 40.0
            assert puf.vdd == profile.V_nom
            with puf._temporary_env(vdd=1.1):
                assert puf.temperature == 40.0
                assert puf.vdd == 1.1
                raise RuntimeError("restore nested state")

    assert (puf.profile, puf.temperature, puf.vdd, puf.m, puf.alpha) == initial

    observed = []

    def observe_environment(challenges: np.ndarray) -> np.ndarray:
        observed.append((puf.temperature, puf.vdd))
        return np.ones((len(challenges), 1), dtype=np.int8)

    monkeypatch.setattr(puf, "eval", observe_environment)
    puf.r_eval(1, np.ones((2, 8), dtype=np.int8), temperature=40.0)
    assert observed == [(40.0, profile.V_nom)]

    with pytest.raises(RuntimeError):
        def fail_evaluation(challenges: np.ndarray) -> np.ndarray:
            raise RuntimeError("exercise restoration")

        monkeypatch.setattr(puf, "eval", fail_evaluation)
        puf.r_eval(1, np.ones((2, 8), dtype=np.int8), vdd=1.1)
    assert (puf.profile, puf.temperature, puf.vdd, puf.m, puf.alpha) == initial


@pytest.mark.parametrize("position", [0, 8])
def test_B5_interpose_accepts_endpoint_positions(position: int) -> None:
    puf = InterposePUF(n=8, k_down=2, seed=7, interpose_pos=position)
    challenges = np.ones((3, 8), dtype=np.int8)
    assert puf.eval(challenges).shape == (3,)


@pytest.mark.parametrize("position", [-1, 9])
def test_B5_interpose_rejects_out_of_range_positions(position: int) -> None:
    with pytest.raises(ValueError, match=r"0 <= interpose_pos <= n"):
        InterposePUF(n=8, k_down=2, seed=7, interpose_pos=position)


def test_B6_xor_arbiter_chain_rejects_negative_index() -> None:
    puf = XORArbiterPUF(n=8, k=2, seed=7)
    with pytest.raises(IndexError, match=r"0 <= idx < k"):
        puf.chain(-1)


@pytest.mark.parametrize("delta", [np.array([[np.nan]]), np.array([[np.inf]])])
def test_B8_scaling_rejects_nonfinite_vth_delta(delta: np.ndarray) -> None:
    profile = _profile()
    with pytest.raises(ValueError, match="vth_delta must contain only finite values"):
        profile.scaling_factor(profile.T_nom_C, profile.V_nom, vth_delta=delta)


def test_B8_scaling_rejects_nonpositive_stage_threshold() -> None:
    profile = replace(
        load_tech_profile("ptm_16nm_hp", allow_unusable=True),
        vth_sigma=0.25,
    )
    with pytest.warns(UserWarning, match="will sit on a clip"):
        puf = XORArbiterPUF(n=64, k=4, seed=19, profile=profile)
    assert puf._vth_delta_a is not None and puf._vth_delta_b is not None
    assert np.all(profile.V_th0 + puf._vth_delta_a >= max(0.1, 0.3 * profile.V_th0))
    assert np.all(profile.V_th0 + puf._vth_delta_b >= max(0.1, 0.3 * profile.V_th0))

    delta = np.array([[-profile.V_th0]])
    with pytest.raises(ValueError, match=r"V_th0 \+ vth_delta must be at least"):
        profile.scaling_factor(profile.T_nom_C, profile.V_nom, vth_delta=delta)


def test_scaling_validates_operating_point_without_factor_gates() -> None:
    profile = _profile()
    with pytest.raises(ValueError, match="must be finite"):
        profile.scaling_factor(np.nan, np.inf)


@pytest.mark.xfail(strict=True, reason="Stage 2: B2")
def test_B2_profile_r_eval_matches_profile_constructed_instance() -> None:
    profile = _profile(vth_sigma=0.12)
    challenges = np.random.default_rng(42).choice((-1, 1), size=(2000, 64)).astype(np.int8)
    vanilla = XORArbiterPUF(n=64, k=4, seed=19, noisiness=0.0)
    profiled = XORArbiterPUF(n=64, k=4, seed=19, noisiness=0.0, profile=profile)

    # Off-nominal corner: at the nominal point S == 1 for every stage, so the two instances would agree
    # trivially. The difference only shows once the per-stage mismatch scales differently.
    corner = dict(temperature=100.0, vdd=0.85)
    overridden = vanilla.r_eval(1, challenges, profile=profile, **corner)
    constructed = profiled.r_eval(1, challenges, **corner)
    np.testing.assert_array_equal(overridden, constructed)
