from dataclasses import replace
from pathlib import Path
import warnings

import pytest

from pypuf.simulation.tech_profile import (
    DEFAULT_PROFILE,
    TechProfile,
    list_tech_profiles,
    load_tech_profile,
)


def test_alpha_power_vth_nominal_and_temperature_inversion() -> None:
    profile = TechProfile(
        name="test_65nm",
        source="synthetic",
        architecture="bulk_lp",
        T_nom_C=25.0,
        V_nom=1.1,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.55,
        vdd_max=1.45,
        V_th0=0.40,
        k_T=0.0012,
        m=1.2,
        alpha=1.6,
    )
    assert profile.scaling_factor(25.0, 1.1) == pytest.approx(1.0)

    # At high Vdd, mobility degradation dominates -> hotter is slower
    s_hot_high_v = profile.scaling_factor(125.0, 1.4)
    s_cold_high_v = profile.scaling_factor(0.0, 1.4)
    assert s_hot_high_v > s_cold_high_v

    # Near Vth (low Vdd), Vth(T) drop dominates -> hotter is faster (temperature inversion)
    s_hot_low_v = profile.scaling_factor(125.0, 0.56)
    s_cold_low_v = profile.scaling_factor(0.0, 0.56)
    assert s_hot_low_v < s_cold_low_v


def test_alpha_power_vth_rejects_subthreshold_vdd() -> None:
    profile = TechProfile(
        name="test_subth",
        source="synthetic",
        architecture="bulk_lp",
        T_nom_C=25.0,
        V_nom=1.1,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.3,
        vdd_max=1.4,
        V_th0=0.45,
        k_T=0.001,
        m=1.2,
        alpha=1.4,
    )
    with pytest.raises(ValueError, match="exceed V_th"):
        profile.validate_operating_point(temperature=25.0, vdd=0.40)


def test_fit_window_warns_on_small_excursion_and_rejects_large_excursion() -> None:
    profile = replace(
        load_tech_profile("ptm_65nm_lp"),
        fit_window_v=[0.88, 1.32],
    )
    with pytest.warns(UserWarning, match="outside the fit window"):
        profile.scaling_factor(profile.T_nom_C, 0.86)
    with pytest.raises(ValueError, match=r"profile 'ptm_65nm_lp'.*fit window \[0.880, 1.320\]V"):
        profile.scaling_factor(profile.T_nom_C, 0.82)
    with pytest.raises(ValueError, match=r"profile 'ptm_65nm_lp'.*fit window \[0.880, 1.320\]V"):
        profile.scaling_factor(profile.T_nom_C, 1.44)


def test_vth_clip_limits_are_profile_driven() -> None:
    profile = TechProfile(
        name="clip_constants",
        source="synthetic",
        architecture="bulk",
        T_nom_C=25.0,
        V_nom=1.0,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.9,
        vdd_max=1.2,
        V_th0=0.4,
        k_T=0.001,
        m=1.0,
        alpha=1.3,
        vth_sigma=0.02,
    )
    assert replace(profile, vth_clip_sigma=1.0).vth_delta_clip_bound() == pytest.approx(0.02)
    assert replace(profile, vth_floor_abs_V=0.35).vth_delta_clip_bound() == pytest.approx(0.05)
    assert replace(profile, vth_floor_frac=0.9).vth_delta_clip_bound() == pytest.approx(0.04)

    large_sigma = replace(profile, vth_sigma=0.1)
    assert replace(large_sigma, overdrive_margin_V=0.3).vth_delta_clip_bound() == pytest.approx(0.175)


def test_fit_window_tolerances_are_profile_driven() -> None:
    profile = replace(
        load_tech_profile("ptm_45nm_hp"),
        window_tol_below_frac=0.1,
        window_tol_above_frac=0.2,
    )
    with pytest.warns(UserWarning, match="outside the fit window"):
        profile.validate_operating_point(profile.T_nom_C, 0.72)
    with pytest.warns(UserWarning, match="outside the fit window"):
        profile.validate_operating_point(profile.T_nom_C, 1.35)


def test_tech_profile_json_roundtrip(tmp_path: Path) -> None:
    profile = TechProfile(
        name="roundtrip_node",
        source="65nm_bulk.pm",
        architecture="bulk_lp",
        T_nom_C=25.0,
        V_nom=1.1,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.77,
        vdd_max=1.43,
        V_th0=0.42,
        k_T=0.0011,
        m=1.35,
        alpha=1.45,
        rmse_pct=1.2,
        max_rel_err_pct=2.8,
    )
    out = profile.to_json(tmp_path / "roundtrip_node.json")
    loaded = load_tech_profile(out)
    assert loaded == profile


def test_kT_sigma_json_roundtrip_and_negative_rejection(tmp_path: Path) -> None:
    profile = TechProfile(
        name="kt_roundtrip",
        source="synthetic",
        architecture="bulk",
        T_nom_C=25.0,
        V_nom=1.1,
        T_min_C=0.0,
        T_max_C=140.0,
        vdd_min=0.77,
        vdd_max=1.43,
        V_th0=0.42,
        k_T=0.0011,
        m=1.35,
        alpha=1.45,
        kT_sigma=0.00005,
    )
    out = profile.to_json(tmp_path / "kt_roundtrip.json")
    assert load_tech_profile(out).kT_sigma == 0.00005

    with pytest.raises(ValueError, match="kT_sigma"):
        replace(profile, kT_sigma=-1e-4)


def test_all_bundled_ptm_presets_load_and_normalize() -> None:
    expected = {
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
    }
    assert expected.issubset(set(list_tech_profiles()))
    for name in expected:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            profile = load_tech_profile(name, allow_unusable=True)
            assert profile.scaling_factor(profile.T_nom_C, profile.V_nom) == pytest.approx(1.0)

    with pytest.raises(ValueError, match="is unusable"):
        load_tech_profile("ptm_130nm_bulk")


def test_high_rmse_profile_emits_warning() -> None:
    with pytest.warns(UserWarning, match="RMSE="):
        load_tech_profile("ptm_16nm_lp", allow_unusable=True)


def test_default_profile_and_removed_model_switches() -> None:
    assert DEFAULT_PROFILE == "ptm_45nm_hp"
    assert "isvlsi2026" not in list_tech_profiles()
    package_root = Path(__file__).resolve().parents[2] / "pypuf"
    forbidden = ("scale_bias", "model_variant", "DEFAULT_M", "DEFAULT_ALPHA")
    for path in package_root.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        for token in forbidden:
            assert token not in source, f"{token} remains in {path}"
