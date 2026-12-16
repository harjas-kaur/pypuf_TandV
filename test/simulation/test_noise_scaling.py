import numpy as np
import pytest

from pypuf.simulation.base import NoisyLTFArray
from pypuf.simulation.tech_profile import load_tech_profile


class ScaleCapture:
    def __init__(self, wrapped):
        self.wrapped = wrapped
        self.scales = []

    def normal(self, *, loc, scale, size):
        self.scales.append(float(scale))
        return self.wrapped.normal(loc=loc, scale=scale, size=size)


def _direct_noisy(profile, temperature=None, vdd=None, sigma=0.1):
    puf = NoisyLTFArray(
        weight_array=np.zeros((1, 64)),
        combiner="xor",
        sigma_noise=sigma,
        seed=123,
        profile=profile,
        temperature=temperature,
        vdd=vdd,
    )
    puf.random = ScaleCapture(puf.random)
    sub_challenges = np.ones((2, 1, 64), dtype=np.int8)
    puf.ltf_eval(sub_challenges)
    return puf, float(puf.random.scales[-1])


@pytest.mark.parametrize("name", ["ptm_65nm_lp", "ptm_7nm_finfet_hp"])
def test_nominal_effective_sigma_equals_user_value(name: str) -> None:
    profile = load_tech_profile(name)
    puf, sigma_eff = _direct_noisy(
        profile,
        temperature=profile.T_nom_C,
        vdd=profile.V_nom,
        sigma=0.2,
    )

    assert sigma_eff == pytest.approx(0.2)
    assert puf.sigma_noise == 0.2


@pytest.mark.parametrize(
    ("name", "temperature", "vdd", "mismatch"),
    [
        ("ptm_65nm_lp", 140.0, 1.1, False),
        ("ptm_65nm_lp", 25.0, 0.9, True),
    ],
)
def test_effective_sigma_is_user_value_times_mean_delay_scale(
    name: str,
    temperature: float,
    vdd: float,
    mismatch: bool,
) -> None:
    profile = load_tech_profile(name)
    if mismatch:
        profile = profile.__class__(**{**profile.to_dict(), "vth_sigma": 0.01})
    puf, sigma_eff = _direct_noisy(profile, temperature, vdd, sigma=0.1)
    scaling = puf._environment_scaling_factor()
    mean_scale = float(scaling.mean()) if isinstance(scaling, np.ndarray) else float(scaling)

    assert sigma_eff == 0.1 * mean_scale


def test_vanilla_keeps_static_noise() -> None:
    _, sigma_eff = _direct_noisy(None, sigma=0.25)
    assert sigma_eff == 0.25


def test_noise_and_delay_scale_together_for_zero_bias_without_vth_mismatch() -> None:
    profile = load_tech_profile("ptm_65nm_lp")
    profile = profile.__class__(**{**profile.to_dict(), "vth_sigma": 0.0})
    weights = np.random.default_rng(42).normal(size=(1, 16))
    challenges = np.random.default_rng(43).choice((-1, 1), size=(256, 1, 16))

    def evaluate(temperature: float, vdd: float) -> tuple[np.ndarray, float]:
        puf = NoisyLTFArray(
            weight_array=weights.copy(),
            bias=0.0,
            transform="id",
            combiner="xor",
            sigma_noise=0.15,
            seed=99,
            profile=profile,
            temperature=temperature,
            vdd=vdd,
        )
        values = puf.ltf_eval(challenges)
        scaling = puf._environment_scaling_factor()
        mean_scale = float(scaling.mean()) if isinstance(scaling, np.ndarray) else float(scaling)
        return values, mean_scale

    nominal, _ = evaluate(profile.T_nom_C, profile.V_nom)
    changed, changed_scale = evaluate(100.0, 0.9)

    np.testing.assert_allclose(changed / changed_scale, nominal, rtol=1e-14, atol=1e-14)
