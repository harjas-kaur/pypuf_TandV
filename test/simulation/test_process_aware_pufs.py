from dataclasses import replace
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple
import warnings

import numpy as np
import pytest

from pypuf.io import ChallengeResponseSet, random_inputs
from pypuf.metrics import reliability_at_point
from pypuf.simulation import (
    ArbiterPUF,
    BistableRingPUF,
    FeedForwardArbiterPUF,
    InterposePUF,
    LTFArray,
    LightweightSecurePUF,
    PermutationPUF,
    RandomTransformationPUF,
    Simulation,
    XORArbiterPUF,
    XORBistableRingPUF,
    XORFeedForwardArbiterPUF,
)
from pypuf.simulation.tech_profile import (
    TECH_PROFILES_DIR,
    TechProfile,
    list_tech_profiles,
    load_tech_profile,
)
from pypuf.simulation.temp_voltage import PhysicalFactors


ALL_PTM_PROFILES = [
    "ptm_180nm_bulk",
    "ptm_130nm_bulk",
    "ptm_90nm_bulk",
    "ptm_65nm_lp",
    "ptm_45nm_bulk",
    "ptm_45nm_mgk",
    "ptm_45nm_hp",
    "ptm_45nm_lp",
    "ptm_32nm_bulk",
    "ptm_32nm_mgk",
    "ptm_32nm_hp",
    "ptm_32nm_lp",
    "ptm_22nm_bulk",
    "ptm_22nm_mgk",
    "ptm_22nm_hp",
    "ptm_22nm_lp",
    "ptm_16nm_hp",
    "ptm_16nm_lp",
    "ptm_20nm_finfet_hp",
    "ptm_16nm_finfet_hp",
    "ptm_14nm_finfet_hp",
    "ptm_10nm_finfet_hp",
    "ptm_7nm_finfet_hp",
    "ptm_10nm_finfet_lstp",
    "ptm_7nm_finfet_lstp",
]
ALL_BUNDLED_PROFILES = list(ALL_PTM_PROFILES)


def _analytical_eq2(
    prof: TechProfile,
    temperature: float,
    vdd: float,
) -> float:
    t_term = ((temperature + 273.15) / (prof.T_nom_C + 273.15)) ** prof.m
    v_th_eff = prof.V_th0 - prof.k_T * (temperature - prof.T_nom_C)
    v_term = (vdd / prof.V_nom) * (((prof.V_nom - prof.V_th0) / (vdd - v_th_eff)) ** prof.alpha)
    return float(t_term * v_term)


def _load_profile_quiet(name_or_path: Any) -> TechProfile:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        profile = load_tech_profile(name_or_path, allow_unusable=True)
    rmse = profile.fit_rmse_window_pct if profile.fit_rmse_window_pct is not None else profile.rmse_pct
    if rmse > 5.0:
        assert len(caught) == 1
        assert str(caught[0].message).startswith(f"TechProfile '{profile.name}' has fit RMSE=")
    else:
        assert not caught
    return profile


def _build_all_puf_specs() -> List[Tuple[str, Callable[..., Simulation], bool]]:
    """Return (label, factory(**env_kwargs), supports_val) for all 8 PUFs + LTFArray."""
    ltf_weights = LTFArray.normal_weights(n=16, k=2, seed=7)
    ltf_bias = np.array([0.5, -0.5])

    return [
        ("ArbiterPUF", lambda **kw: ArbiterPUF(n=16, seed=7, noisiness=0.0, **kw), True),
        ("XORArbiterPUF", lambda **kw: XORArbiterPUF(n=16, k=2, seed=7, noisiness=0.0, **kw), True),
        (
            "FeedForwardArbiterPUF",
            lambda **kw: FeedForwardArbiterPUF(n=16, ff=[(4, 10)], seed=7, noisiness=0.0, **kw),
            True,
        ),
        (
            "XORFeedForwardArbiterPUF",
            lambda **kw: XORFeedForwardArbiterPUF(n=16, k=2, ff=[(4, 10)], seed=7, noisiness=0.0, **kw),
            True,
        ),
        (
            "LightweightSecurePUF",
            lambda **kw: LightweightSecurePUF(n=16, k=2, seed=7, noisiness=0.0, **kw),
            True,
        ),
        (
            "RandomTransformationPUF",
            lambda **kw: RandomTransformationPUF(n=16, k=2, seed=7, noisiness=0.0, **kw),
            True,
        ),
        ("PermutationPUF", lambda **kw: PermutationPUF(n=16, k=2, seed=7, noisiness=0.0, **kw), True),
        (
            "InterposePUF",
            lambda **kw: InterposePUF(n=16, k_down=2, k_up=1, seed=7, noisiness=0.0, **kw),
            False,
        ),
        (
            "LTFArray",
            lambda **kw: LTFArray(
                weight_array=ltf_weights,
                transform="id",
                bias=ltf_bias,
                **kw,
            ),
            True,
        ),
    ]


ALL_PUF_SPECS = _build_all_puf_specs()
BISTABLE_SPECS = [(BistableRingPUF, 1), (XORBistableRingPUF, 4)]


def _build_bistable(cls: Any, k: int, n: int, weights: np.ndarray, **kwargs: Any) -> Simulation:
    if k == 1:
        return cls(n=n, weights=weights, **kwargs)
    return cls(n=n, k=k, weights=weights, **kwargs)


def _collect_env_targets(sim: Simulation) -> List[Simulation]:
    targets: List[Simulation] = [sim]
    if hasattr(sim, "simulations"):
        for child in sim.simulations:
            targets.extend(_collect_env_targets(child))
    if hasattr(sim, "up"):
        targets.extend(_collect_env_targets(sim.up))
    if hasattr(sim, "down"):
        targets.extend(_collect_env_targets(sim.down))
    return targets


def _snapshot_env_state(sim: Simulation) -> List[Dict[str, Any]]:
    return [
        {
            "profile": getattr(target, "profile", None),
            "temperature": getattr(target, "temperature", None),
            "vdd": getattr(target, "vdd", None),
            "m": getattr(target, "m", None),
            "alpha": getattr(target, "alpha", None),
        }
        for target in _collect_env_targets(sim)
    ]


# ---------------------------------------------------------------------------
# 1. All Bundled Process-Node Profiles
# ---------------------------------------------------------------------------


def test_bundled_ptm_files_match_expected_inventory() -> None:
    individual_ptm_files = {path.stem for path in TECH_PROFILES_DIR.glob("ptm_*.json")}
    assert individual_ptm_files == set(ALL_PTM_PROFILES)
    available = set(list_tech_profiles())
    assert set(ALL_BUNDLED_PROFILES).issubset(available)


@pytest.mark.parametrize("profile_name", ALL_BUNDLED_PROFILES)
def test_all_bundled_profiles_load_and_match_eq2(profile_name: str, tmp_path: Path) -> None:
    prof = _load_profile_quiet(profile_name)
    assert prof.name == profile_name
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        assert prof.scaling_factor(prof.T_nom_C, prof.V_nom) == pytest.approx(1.0)

    # Also verify standalone JSON file loading roundtrips cleanly
    if profile_name == "ptm_65nm_lp":
        json_path = prof.to_json(tmp_path / f"{profile_name}.json")
        assert _load_profile_quiet(json_path) == prof

    if prof.fit_window_v is not None:
        lo, hi = prof.fit_window_v
        corners = [
            (prof.T_min_C, lo),
            (prof.T_min_C, hi),
            (prof.T_max_C, lo),
            (prof.T_max_C, hi),
            (prof.T_nom_C, lo),
            (prof.T_max_C, prof.V_nom),
        ]
    else:
        corners = [
            (prof.T_min_C, prof.vdd_min),
            (prof.T_min_C, prof.vdd_max),
            (prof.T_max_C, prof.vdd_min),
            (prof.T_max_C, prof.vdd_max),
            (prof.T_nom_C, prof.vdd_min),
            (prof.T_max_C, prof.V_nom),
        ]
    for temp, vdd in corners:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            assert prof.scaling_factor(temp, vdd) == pytest.approx(_analytical_eq2(prof, temp, vdd))
            assert prof.scaling_factor(temp, prof.V_nom) == pytest.approx(
                _analytical_eq2(prof, temp, prof.V_nom)
            )
            assert prof.scaling_factor(prof.T_nom_C, vdd) == pytest.approx(
                _analytical_eq2(prof, prof.T_nom_C, vdd)
            )


@pytest.mark.parametrize("profile_name", ALL_BUNDLED_PROFILES)
def test_all_bundled_profiles_reject_out_of_range_tv(profile_name: str) -> None:
    prof = _load_profile_quiet(profile_name)
    with pytest.raises(ValueError):
        prof.scaling_factor(prof.T_min_C - 1.0, prof.V_nom)
    with pytest.raises(ValueError):
        prof.scaling_factor(prof.T_max_C + 1.0, prof.V_nom)
    if prof.fit_window_v is not None:
        lo, hi = prof.fit_window_v
        with pytest.raises(ValueError):
            prof.scaling_factor(prof.T_nom_C, lo - 0.05 * prof.V_nom - 1e-6)
        with pytest.raises(ValueError):
            prof.scaling_factor(prof.T_nom_C, hi + 0.10 * prof.V_nom + 1e-6)
        with pytest.warns(UserWarning, match="outside the fit window"):
            prof.scaling_factor(prof.T_nom_C, lo - 0.02 * prof.V_nom)
        with pytest.warns(UserWarning, match="outside the fit window"):
            prof.scaling_factor(prof.T_nom_C, hi + 0.05 * prof.V_nom)
    else:
        with pytest.raises(ValueError):
            prof.scaling_factor(prof.T_nom_C, prof.vdd_min - 0.05)
        with pytest.raises(ValueError):
            prof.scaling_factor(prof.T_nom_C, prof.vdd_max + 0.05)


def test_profile_validation_rejects_unknown_nonfinite_and_subthreshold() -> None:
    with pytest.raises(FileNotFoundError):
        load_tech_profile("nonexistent_ptm_node_xyz")
    with pytest.raises(FileNotFoundError):
        load_tech_profile(Path("/tmp/definitely_missing_tech_profile_12345.json"))

    prof = _load_profile_quiet("ptm_65nm_lp")
    for bad_t in (float("nan"), float("inf"), float("-inf"), -273.15, -300.0):
        with pytest.raises(ValueError):
            prof.validate_operating_point(bad_t, prof.V_nom)
    for bad_v in (float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            prof.validate_operating_point(prof.T_nom_C, bad_v)

    subth_prof = TechProfile(
        name="synthetic_subth",
        source="synthetic",
        architecture="bulk",
        T_nom_C=25.0,
        V_nom=1.0,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.2,
        vdd_max=1.3,
        V_th0=0.45,
        k_T=0.001,
        m=1.5,
        alpha=1.4,
    )
    with pytest.raises(ValueError):
        subth_prof.scaling_factor(25.0, 0.45)
    with pytest.raises(ValueError):
        subth_prof.scaling_factor(25.0, 0.30)


# ---------------------------------------------------------------------------
# 2. Omitted T/V Nominal Defaulting
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("profile_name", ["ptm_65nm_lp", "ptm_16nm_hp"])
def test_omitted_tv_defaults_to_profile_nominal_across_core_apis(profile_name: str) -> None:
    prof = _load_profile_quiet(profile_name)
    if profile_name == "ptm_16nm_hp":
        prof = replace(prof, vth_sigma=0.0)
    challenges = random_inputs(n=16, N=32, seed=101)
    weights = LTFArray.normal_weights(n=16, k=2, seed=11)
    bias = np.array([0.4, -0.3])

    # PhysicalFactors with omitted T/V must default to profile nominal (crucial for 16nm V_nom=0.7)
    pf = PhysicalFactors(profile=prof)
    assert pf.temperature == prof.T_nom_C
    assert pf.vdd == prof.V_nom
    assert pf.process() == pytest.approx(1.0)

    for factory in (
        lambda **kw: ArbiterPUF(n=16, seed=11, noisiness=0.0, **kw),
        lambda **kw: XORArbiterPUF(n=16, k=2, seed=11, noisiness=0.0, **kw),
        lambda **kw: LTFArray(weight_array=weights, transform="id", bias=bias, **kw),
    ):
        # Both omitted -> (T_nom_C, V_nom), scaling==1.0
        puf_nom = factory(profile=prof)
        puf_van = factory()
        assert puf_nom.temperature == prof.T_nom_C
        assert puf_nom.vdd == prof.V_nom
        assert np.allclose(puf_nom.val(challenges), puf_van.val(challenges))

        # Only temperature given -> vdd defaults to prof.V_nom, both factors True
        off_t = 100.0
        puf_t_only = factory(profile=prof, temperature=off_t)
        puf_t_exp = factory(profile=prof, temperature=off_t, vdd=prof.V_nom)
        assert puf_t_only.temperature == off_t
        assert puf_t_only.vdd == prof.V_nom
        assert np.allclose(puf_t_only.val(challenges), puf_t_exp.val(challenges))

        # Only vdd given -> temperature defaults to prof.T_nom_C, both factors True
        off_v = prof.vdd_min
        puf_v_only = factory(profile=prof, vdd=off_v)
        puf_v_exp = factory(profile=prof, temperature=prof.T_nom_C, vdd=off_v)
        assert puf_v_only.temperature == prof.T_nom_C
        assert puf_v_only.vdd == off_v
        assert np.allclose(puf_v_only.val(challenges), puf_v_exp.val(challenges))


def test_omitted_tv_without_profile_uses_default_node() -> None:
    challenges = random_inputs(n=16, N=32, seed=202)
    weights = LTFArray.normal_weights(n=16, k=2, seed=12)
    bias = np.array([0.4, -0.3])

    for factory in (
        lambda **kw: ArbiterPUF(n=16, seed=12, noisiness=0.0, **kw),
        lambda **kw: XORArbiterPUF(n=16, k=2, seed=12, noisiness=0.0, **kw),
        lambda **kw: LTFArray(weight_array=weights, transform="id", bias=bias, **kw),
    ):
        puf_t = factory(temperature=85.0)
        puf_t_exp = factory(profile="ptm_45nm_hp", temperature=85.0)
        assert puf_t.profile.name == "ptm_45nm_hp"
        assert puf_t.temperature == 85.0
        assert puf_t.vdd == puf_t.profile.V_nom
        np.testing.assert_array_equal(puf_t.val(challenges), puf_t_exp.val(challenges))

        puf_v = factory(vdd=0.8)
        puf_v_exp = factory(profile="ptm_45nm_hp", vdd=0.8)
        assert puf_v.profile.name == "ptm_45nm_hp"
        assert puf_v.temperature == puf_v.profile.T_nom_C
        assert puf_v.vdd == 0.8
        np.testing.assert_array_equal(puf_v.val(challenges), puf_v_exp.val(challenges))


def test_default_node_subset_matches_explicit_profile_bit_for_bit() -> None:
    challenges = random_inputs(n=32, N=64, seed=203)
    implicit = ArbiterPUF(
        n=32,
        seed=204,
        noisiness=0.03,
        temperature=60.0,
        vdd=0.9,
    )
    explicit = ArbiterPUF(
        n=32,
        seed=204,
        noisiness=0.03,
        profile="ptm_45nm_hp",
        temperature=60.0,
        vdd=0.9,
    )
    assert implicit.profile.name == "ptm_45nm_hp"
    np.testing.assert_array_equal(implicit.val(challenges), explicit.val(challenges))
    np.testing.assert_array_equal(implicit.eval(challenges), explicit.eval(challenges))
    np.testing.assert_array_equal(
        implicit.r_eval(3, challenges),
        explicit.r_eval(3, challenges),
    )


def test_nominal_profile_scaling_is_identity_with_per_weight_vth_offsets() -> None:
    prof = _load_profile_quiet("ptm_45nm_hp")
    assert prof.vth_sigma > 0
    challenges = random_inputs(n=32, N=64, seed=205)
    vanilla = ArbiterPUF(n=32, seed=206, noisiness=0.0)
    nominal = ArbiterPUF(
        n=32,
        seed=206,
        noisiness=0.0,
        profile=prof,
        temperature=prof.T_nom_C,
        vdd=prof.V_nom,
    )
    assert nominal._vth_delta is not None
    np.testing.assert_array_equal(nominal.val(challenges), vanilla.val(challenges))
    np.testing.assert_array_equal(nominal.eval(challenges), vanilla.eval(challenges))


def test_uniform_environment_scaling_preserves_unbiased_noiseless_responses() -> None:
    prof = replace(_load_profile_quiet("ptm_45nm_hp"), vth_sigma=0.0)
    weights = LTFArray.normal_weights(n=32, k=1, seed=207)
    vanilla = LTFArray(weight_array=weights.copy(), transform="id", bias=0.0)
    environmental = LTFArray(
        weight_array=weights.copy(),
        transform="id",
        bias=0.0,
        profile=prof,
    )
    challenges = random_inputs(n=32, N=64, seed=208)
    expected = vanilla.eval(challenges)
    for temperature, vdd in ((0.0, 0.8), (60.0, 0.9), (140.0, 1.2)):
        with environmental._temporary_env(temperature=temperature, vdd=vdd):
            np.testing.assert_array_equal(environmental.eval(challenges), expected)


def test_profile_parameters_are_optional_overrides() -> None:
    prof = _load_profile_quiet("ptm_45nm_hp")
    defaulted = LTFArray(
        weight_array=LTFArray.normal_weights(n=16, k=2, seed=18),
        transform="id",
        profile=prof,
        m=None,
        alpha=None,
    )
    overridden = LTFArray(
        weight_array=LTFArray.normal_weights(n=16, k=2, seed=18),
        transform="id",
        profile=prof,
        m=prof.m + 0.25,
        alpha=prof.alpha + 0.25,
    )
    assert defaulted.m == prof.m
    assert defaulted.alpha == prof.alpha
    assert overridden.m == prof.m + 0.25
    assert overridden.alpha == prof.alpha + 0.25


def test_temporary_profile_override_uses_new_profile_nominal_point() -> None:
    puf = ArbiterPUF(
        n=16,
        seed=19,
        noisiness=0.0,
        profile="ptm_45nm_hp",
        temperature=80.0,
        vdd=0.9,
    )
    with puf._temporary_env(profile="ptm_65nm_lp"):
        assert puf.profile.name == "ptm_65nm_lp"
        assert puf.temperature == puf.profile.T_nom_C
        assert puf.vdd == puf.profile.V_nom
        assert puf.m == puf.profile.m
        assert puf.alpha == puf.profile.alpha
    assert puf.profile.name == "ptm_45nm_hp"
    assert puf.temperature == 80.0
    assert puf.vdd == 0.9


# ---------------------------------------------------------------------------
# 3. Vanilla Mode Preservation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,factory,supports_val", ALL_PUF_SPECS, ids=[s[0] for s in ALL_PUF_SPECS])
def test_vanilla_mode_preserves_original_pypuf_behavior(
    name: str,
    factory: Callable[..., Simulation],
    supports_val: bool,
) -> None:
    challenges = random_inputs(n=16, N=64, seed=303)
    puf_vanilla = factory()
    for target in _collect_env_targets(puf_vanilla):
        assert target.profile is None
        assert target.temperature is None
        assert target.vdd is None

    eval_vanilla = puf_vanilla.eval(challenges)
    assert set(np.unique(eval_vanilla)).issubset({-1, 1})


def test_vanilla_ltfarray_matches_exact_unscaled_dot_product_plus_bias() -> None:
    rng = np.random.default_rng(99)
    weights = rng.normal(size=(3, 16))
    bias = np.array([0.25, -0.75, 1.1])
    challenges = random_inputs(n=16, N=40, seed=304)

    ltf = LTFArray(weight_array=weights, transform="id", bias=bias)
    expected = np.prod(challenges @ weights.T + bias, axis=1)
    assert np.allclose(ltf.val(challenges), expected)


# ---------------------------------------------------------------------------
# 4. All 8 PUF Classes + LTFArray + Simulation.r_eval + FeedForward Scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("name,factory,supports_val", ALL_PUF_SPECS, ids=[s[0] for s in ALL_PUF_SPECS])
def test_all_pufs_process_aware_eval_and_r_eval_override_restoration(
    name: str,
    factory: Callable[..., Simulation],
    supports_val: bool,
) -> None:
    challenges = random_inputs(n=16, N=30, seed=404)

    puf = factory(profile="ptm_65nm_lp", temperature=100.0, vdd=0.89)
    for target in _collect_env_targets(puf):
        assert target.temperature == 100.0
        assert target.vdd == 0.89
        assert target.profile is not None
        assert target.profile.name == "ptm_65nm_lp"

    responses = puf.eval(challenges)
    assert responses.shape == (30,)
    assert set(np.unique(responses)).issubset({-1, 1})

    before_state = _snapshot_env_state(puf)
    # Verify r_eval output at a different (T, Vdd) on the same chip matches a fresh instance at that (T, Vdd)
    r_same_chip = puf.r_eval(
        r=3,
        challenges=challenges,
        temperature=125.0,
        vdd=0.89,
    )
    assert r_same_chip.shape == (30, 1, 3)
    assert set(np.unique(r_same_chip)).issubset({-1, 1})
    assert _snapshot_env_state(puf) == before_state

    puf_direct_override = factory(profile="ptm_65nm_lp", temperature=125.0, vdd=0.89)
    expected_override_eval = puf_direct_override.eval(challenges)
    for rep in range(3):
        assert np.array_equal(r_same_chip[:, 0, rep], expected_override_eval)

    # Verify r_eval with a different profile temporarily overrides and restores state cleanly
    r_responses = puf.r_eval(
        r=3,
        challenges=challenges,
        profile="ptm_45nm_hp",
        temperature=125.0,
        vdd=0.8,
    )
    assert r_responses.shape == (30, 1, 3)
    assert set(np.unique(r_responses)).issubset({-1, 1})
    assert _snapshot_env_state(puf) == before_state

    # Verify restoration even when r_eval raises ValueError for an invalid operating point
    with pytest.raises(ValueError):
        puf.r_eval(
            r=2,
            challenges=challenges,
            profile="ptm_45nm_hp",
            temperature=200.0,
            vdd=0.8,
        )
    assert _snapshot_env_state(puf) == before_state

    # Verify r_eval overriding a vanilla instance restores back to vanilla afterwards
    puf_vanilla = factory()
    vanilla_before = _snapshot_env_state(puf_vanilla)
    r_vanilla_override = puf_vanilla.r_eval(
        r=2,
        challenges=challenges,
        profile="ptm_45nm_hp",
        temperature=125.0,
        vdd=0.8,
    )
    assert r_vanilla_override.shape == (30, 1, 2)
    assert set(np.unique(r_vanilla_override)).issubset({-1, 1})
    assert _snapshot_env_state(puf_vanilla) == vanilla_before


def test_xor_arbiter_chain_preserves_process_profile_and_scaling() -> None:
    prof = _load_profile_quiet("ptm_65nm_lp")
    xor_puf = XORArbiterPUF(
        n=16,
        k=3,
        seed=55,
        noisiness=0.0,
        profile=prof,
        temperature=110.0,
        vdd=0.89,
    )
    challenges = random_inputs(n=16, N=24, seed=505)
    for idx in range(3):
        chain_sim = xor_puf.chain(idx)
        assert chain_sim.profile == prof
        assert math.isclose(chain_sim.m, prof.m)
        assert math.isclose(chain_sim.alpha, prof.alpha)
        assert chain_sim.temperature == 110.0
        assert chain_sim.vdd == 0.89

    prod_chains = np.prod([xor_puf.chain(i).eval(challenges) for i in range(3)], axis=0)
    assert np.array_equal(xor_puf.eval(challenges), prod_chains)


def test_feedforward_arbiter_puf_propagates_profile_scaling_via_val_and_noisy_eval() -> None:
    prof = _load_profile_quiet("ptm_65nm_lp")
    challenges = random_inputs(n=16, N=40, seed=606)
    off_t, off_v = 125.0, 0.89
    expected_scale = prof.scaling_factor(off_t, off_v)
    assert expected_scale > 1.2

    # 1. Exact scaling check via val() when vth_sigma=0.0
    from dataclasses import replace as _dc_replace
    prof_no_vth = _dc_replace(prof, vth_sigma=0.0)
    ff_nom = FeedForwardArbiterPUF(n=16, ff=[(4, 10)], seed=17, noisiness=0.0, profile=prof_no_vth)
    ff_off = FeedForwardArbiterPUF(
        n=16,
        ff=[(4, 10)],
        seed=17,
        noisiness=0.0,
        profile=prof_no_vth,
        temperature=off_t,
        vdd=off_v,
    )
    val_nom = ff_nom.val(challenges)
    val_off = ff_off.val(challenges)
    # Scaling factor > 0 preserves sign at the arbiter point, so val scales exactly by S(T, V)
    assert np.allclose(val_off, val_nom * expected_scale)

    # 2. Degenerated ff=[] matches LTFArray with the same profile & weights
    ff_degen = FeedForwardArbiterPUF(
        n=16,
        ff=[],
        seed=17,
        noisiness=0.0,
        profile=prof_no_vth,
        temperature=off_t,
        vdd=off_v,
    )
    ltf_equiv = LTFArray(
        weight_array=LTFArray.normal_weights(
            n=16,
            k=1,
            seed=LTFArray.seed("FeedForwardArbiterPUF 17 weights"),
        ),
        transform=XORArbiterPUF.transform_atf,
        profile=prof_no_vth,
        temperature=off_t,
        vdd=off_v,
    )
    assert np.allclose(ff_degen.val(challenges), ltf_equiv.val(challenges))

    # 3. Noisy eval() check: cold/high-VDD and hot/low-VDD should exercise the
    # partial PUF profile scaling and thermal-noise scaling in opposite directions.
    noisy_challenges = random_inputs(n=16, N=300, seed=607)
    ff_noisy_low_s = FeedForwardArbiterPUF(
        n=16, ff=[(4, 10)], seed=17, noisiness=0.25, profile=prof, temperature=0.0, vdd=1.32
    )
    ff_noisy_high_s = FeedForwardArbiterPUF(
        n=16, ff=[(4, 10)], seed=17, noisiness=0.25, profile=prof, temperature=140.0, vdd=0.89
    )
    r_low = ff_noisy_low_s.r_eval(r=9, challenges=noisy_challenges)
    r_high = ff_noisy_high_s.r_eval(r=9, challenges=noisy_challenges)
    agreement_low = np.mean(np.abs(np.mean(r_low, axis=-1)))
    agreement_high = np.mean(np.abs(np.mean(r_high, axis=-1)))
    assert agreement_high < agreement_low


# ---------------------------------------------------------------------------
# 5. Deterministic GRR V-Shape Verification
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "puf_factory",
    [
        lambda **kw: ArbiterPUF(n=64, seed=2, noisiness=0.0, **kw),
        lambda **kw: XORArbiterPUF(n=64, k=4, seed=1, noisiness=0.0, **kw),
    ],
    ids=["ArbiterPUF_n64_seed2", "XORArbiterPUF_n64_k4_seed1"],
)
def test_deterministic_grr_vshape_peaks_at_nominal_and_drops_on_both_sides(
    puf_factory: Callable[..., Simulation],
) -> None:
    prof = _load_profile_quiet("ptm_65nm_lp")
    challenges = random_inputs(n=64, N=5000, seed=42)

    puf_nom = puf_factory(profile=prof, temperature=prof.T_nom_C, vdd=prof.V_nom)
    ref_crps = ChallengeResponseSet(challenges, puf_nom.eval(challenges))

    def grr_at(temp: float, vdd: float) -> float:
        puf_pt = puf_factory(profile=prof, temperature=temp, vdd=vdd)
        return float(reliability_at_point(puf_pt, ref_crps)[0])

    grr_nom = grr_at(prof.T_nom_C, prof.V_nom)
    assert grr_nom == 1.0

    # Temperature sweep at V_nom: cold (0°C) < nominal (25°C) > hot (140°C)
    grr_cold = grr_at(0.0, prof.V_nom)
    grr_hot = grr_at(140.0, prof.V_nom)
    assert 0.5 < grr_cold < 1.0
    assert 0.5 < grr_hot < 1.0

    # Voltage sweep at T_nom_C within the calibrated fit window.
    grr_low_v = grr_at(prof.T_nom_C, 0.89)
    grr_high_v = grr_at(prof.T_nom_C, 1.32)
    assert 0.5 < grr_low_v < 1.0
    assert 0.5 < grr_high_v < 1.0


# ---------------------------------------------------------------------------
# 6. Process-Aware BistableRingPUF & XORBistableRingPUF
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("cls,k", BISTABLE_SPECS)
def test_bistable_vanilla_and_process_aware_modes(cls: Any, k: int) -> None:
    n = 16
    rng = np.random.default_rng(777)
    raw_weights = rng.normal(size=(n + 1,) if k == 1 else (k, n + 1))
    challenges = random_inputs(n=n, N=128, seed=778)

    # Vanilla mode: no profile and no coordinates -> ideal scaling factor 1.0
    puf_vanilla = _build_bistable(cls, k, n, raw_weights)
    assert puf_vanilla.temperature is None
    assert puf_vanilla.vdd is None

    # Process-aware mode with only temperature given -> vdd defaults to V_nom
    prof = _load_profile_quiet("ptm_65nm_lp")
    kwargs = dict(profile=prof, temperature=120.0)
    puf_proc = _build_bistable(cls, k, n, raw_weights, **kwargs)
    assert puf_proc.temperature == pytest.approx(120.0)
    assert puf_proc.vdd == pytest.approx(prof.V_nom)

    # Verify val() matches manual Eq. (2) scaling on weights[:, :-1] with unscaled bias
    s_factor = prof.scaling_factor(
        120.0, prof.V_nom, vth_delta=puf_proc._vth_delta
    )
    w_2d = raw_weights.reshape((1, -1)) if k == 1 else raw_weights
    expected_ltf = np.einsum("ji,ni->nj", w_2d[:, :-1] * s_factor, challenges) + w_2d[:, -1]
    expected_val = np.prod(expected_ltf, axis=1)
    assert np.allclose(puf_proc.val(challenges), expected_val)

    # Verify eval() returns {-1, +1}
    resp = puf_proc.eval(challenges)
    assert set(np.unique(resp)).issubset({-1, 1})

    # Verify r_eval() temporary override and state restoration
    r_out = puf_vanilla.r_eval(r=2, challenges=challenges, profile=prof, vdd=0.89)
    assert r_out.shape == (len(challenges), 1, 2)
    assert np.array_equal(r_out[:, 0, 0], r_out[:, 0, 1])
    assert puf_vanilla.profile is None


@pytest.mark.parametrize("cls,k", BISTABLE_SPECS)
def test_bistable_grr_vshape_with_nonzero_bias(cls: Any, k: int) -> None:
    prof = _load_profile_quiet("ptm_65nm_lp")
    n = 64
    rng = np.random.default_rng(1234)
    raw_weights = rng.normal(size=(n + 1,) if k == 1 else (k, n + 1))
    challenges = random_inputs(n=n, N=5000, seed=42)

    kwargs_nom = dict(profile=prof, temperature=prof.T_nom_C, vdd=prof.V_nom)
    puf = _build_bistable(cls, k, n, raw_weights, **kwargs_nom)
    ref_crps = ChallengeResponseSet(challenges, puf.eval(challenges))

    def grr_at(temp: float, vdd: float) -> float:
        with puf._temporary_env(temperature=temp, vdd=vdd):
            return float(reliability_at_point(puf, ref_crps)[0])

    assert grr_at(prof.T_nom_C, prof.V_nom) == 1.0
    assert 0.5 < grr_at(0.0, prof.V_nom) < 1.0
    assert 0.5 < grr_at(140.0, prof.V_nom) < 1.0
    assert 0.5 < grr_at(prof.T_nom_C, 0.89) < 1.0
    assert 0.5 < grr_at(prof.T_nom_C, 1.32) < 1.0
