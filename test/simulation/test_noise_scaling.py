from dataclasses import replace

import numpy as np
import pytest

from pypuf.io import random_inputs
from pypuf.metrics import reliability
from pypuf.simulation import ArbiterPUF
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
    return float(puf.random.scales[-1])


def test_nominal_effective_sigma_uses_node_scale() -> None:
    prof = load_tech_profile("ptm_65nm_lp")
    assert prof.noise_scale_nom == pytest.approx(1.0)
    assert _direct_noisy(
        prof,
        temperature=prof.T_nom_C,
        vdd=prof.V_nom,
        sigma=0.2,
    ) == pytest.approx(0.2)


def test_nominal_coordinates_keep_nominal_node_scale() -> None:
    prof = load_tech_profile("ptm_7nm_finfet_hp")
    assert _direct_noisy(
        prof,
        temperature=prof.T_nom_C,
        vdd=prof.V_nom,
        sigma=0.2,
    ) == pytest.approx(0.2 * prof.noise_scale_nom)


def test_temperature_and_voltage_factor_isolation() -> None:
    prof = replace(load_tech_profile("ptm_65nm_lp"), vth_sigma=0.0)

    temperature_only = _direct_noisy(
        prof,
        temperature=140.0,
        vdd=prof.V_nom,
        sigma=0.1,
    )
    voltage_only = _direct_noisy(
        prof,
        temperature=prof.T_nom_C,
        vdd=prof.vdd_min,
        sigma=0.1,
    )

    eff_t = 140.0
    expected_temperature_only = (
        0.1
        * prof.noise_scale_nom
        * prof.scaling_factor(eff_t, prof.V_nom)
        * np.sqrt((eff_t + 273.15) / (prof.T_nom_C + 273.15))
        * np.sqrt(
            (prof.V_nom * (prof.V_nom - prof.V_th0))
            / (prof.V_nom * (prof.V_nom - prof.v_th(eff_t)))
        )
    )
    assert temperature_only == pytest.approx(expected_temperature_only)

    eff_v = prof.vdd_min
    expected_voltage_only = (
        0.1
        * prof.noise_scale_nom
        * prof.scaling_factor(prof.T_nom_C, eff_v)
        * np.sqrt(1.0)
        * np.sqrt(
            (prof.V_nom * (prof.V_nom - prof.V_th0))
            / (eff_v * (eff_v - prof.v_th(prof.T_nom_C)))
        )
    )
    assert voltage_only == pytest.approx(expected_voltage_only)


def test_nominal_node_lrr_ordering_at_matched_noisiness() -> None:
    lrr = {}
    for name in ("ptm_180nm_bulk", "ptm_65nm_lp", "ptm_7nm_finfet_hp"):
        prof = load_tech_profile(name)
        puf = ArbiterPUF(
            n=64,
            seed=17,
            noisiness=0.08,
            profile=prof,
            temperature=prof.T_nom_C,
            vdd=prof.V_nom,
        )
        lrr[name] = float(reliability(puf, seed=502, N=250, r=7).mean())

    assert lrr["ptm_180nm_bulk"] > lrr["ptm_65nm_lp"]
    assert lrr["ptm_65nm_lp"] > lrr["ptm_7nm_finfet_hp"]


@pytest.mark.parametrize("name", ["ptm_65nm_lp", "ptm_7nm_finfet_hp"])
def test_hot_and_low_voltage_lrr_degrade_from_nominal(name: str) -> None:
    prof = load_tech_profile(name)

    def nominal_lrr(temp, vdd):
        puf = ArbiterPUF(
            n=64,
            seed=21,
            noisiness=0.12,
            profile=prof,
            temperature=temp,
            vdd=vdd,
        )
        return float(reliability(puf, seed=503, N=250, r=7).mean())

    nominal = nominal_lrr(prof.T_nom_C, prof.V_nom)
    hot = nominal_lrr(140.0, prof.V_nom)
    low = nominal_lrr(prof.T_nom_C, prof.vdd_min)

    assert hot < nominal
    assert low < nominal


def test_r_eval_restores_environment_and_noise_scale() -> None:
    prof = load_tech_profile("ptm_65nm_lp")
    puf = ArbiterPUF(n=16, seed=9, noisiness=0.05)
    challenges = random_inputs(n=16, N=20, seed=504)

    nominal = puf.r_eval(r=2, challenges=challenges)
    overridden = puf.r_eval(
        r=2,
        challenges=challenges,
        profile=prof,
        temperature=140.0,
        vdd=prof.vdd_min,
    )

    assert nominal.shape == (20, 1, 2)
    assert overridden.shape == (20, 1, 2)
    assert puf.profile is None
    assert puf.temperature is None
    assert puf.vdd is None


def test_vanilla_keeps_static_noise() -> None:
    assert _direct_noisy(None, sigma=0.25) == pytest.approx(0.25)
