from pathlib import Path

import pytest

from pypuf.simulation.tech_profile import TechProfile, list_tech_profiles, load_tech_profile
from pypuf.simulation.temp_voltage import PhysicalFactors


def test_builtin_isvlsi2026_profile_matches_legacy_physical_factors() -> None:
    assert "isvlsi2026" in list_tech_profiles()
    profile = load_tech_profile("isvlsi2026")
    pf_legacy = PhysicalFactors(temperature=85.0, vdd=1.4, Tfactor=True, Vfactor=True)
    pf_profile = PhysicalFactors.from_profile(profile, temperature=85.0, vdd=1.4)
    assert pf_profile.process(True, True) == pytest.approx(pf_legacy.process(True, True))
    assert pf_profile.process(True, False) == pytest.approx(pf_legacy.process(True, False))
    assert pf_profile.process(False, True) == pytest.approx(pf_legacy.process(False, True))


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


def test_all_bundled_ptm_presets_load_and_normalize() -> None:
    expected = {
        "isvlsi2026",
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
        profile = load_tech_profile(name)
        assert profile.scaling_factor(profile.T_nom_C, profile.V_nom) == pytest.approx(1.0)


def test_high_rmse_profile_emits_warning() -> None:
    with pytest.warns(UserWarning, match="RMSE="):
        load_tech_profile("ptm_16nm_lp")
