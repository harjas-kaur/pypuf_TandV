import shutil
import subprocess

import numpy as np
import pytest

from tools.ptm_extraction import (
    constant_current_vth,
    delay_fit_window,
    flag_bound_hits,
    fit_delay_parameters,
    kt1_to_k_t,
    relative_error_metrics,
)


def test_constant_current_threshold_interpolates_log_current() -> None:
    vgs = np.array([0.0, 0.1, 0.2, 0.3])
    current = np.array([1e-9, 1e-8, 1e-7, 1e-6])
    assert constant_current_vth(vgs, current, 3.162277660168379e-7) == pytest.approx(0.25)


def test_constant_current_threshold_rejects_unbracketed_current() -> None:
    with pytest.raises(ValueError, match="outside the Id-Vgs sweep"):
        constant_current_vth([0.0, 0.1], [1e-9, 2e-9], 1e-7)


def test_kt1_to_k_t_converts_card_coefficient_to_absolute_volts_per_kelvin() -> None:
    expected = abs((-0.12 + 0.02 / 0.05 + 0.022 * -0.5) / 300.15)
    assert kt1_to_k_t(-0.12, 0.02, 0.022, 0.05, 300.15, vbs=-0.5) == pytest.approx(expected)


def test_fit_window_intersects_voltage_bounds_and_hot_threshold() -> None:
    bounds, mask = delay_fit_window(
        v_nom=1.0,
        temperatures_c=[25.0, 140.0],
        vth_eff=[0.35, 0.55],
        voltages=[0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3],
    )
    assert bounds == pytest.approx((0.8, 1.2))
    assert mask.shape == (2, 7)
    np.testing.assert_array_equal(mask[0], [False, True, True, True, True, True, False])
    np.testing.assert_array_equal(mask[1], [False, True, True, True, True, True, False])


def test_bound_flagging_uses_one_percent_of_each_parameter_range() -> None:
    hits = flag_bound_hits({"Vth0": 0.0589, "m": 1.0, "alpha": 1.995}, {
        "Vth0": (0.05, 0.95),
        "m": (-0.5, 2.0),
        "alpha": (1.0, 2.0),
    })
    assert hits == ["Vth0", "alpha"]


def test_joint_delay_fit_recovers_synthetic_effective_parameters() -> None:
    temperature, voltage = np.meshgrid(np.linspace(0.0, 140.0, 9), np.linspace(0.8, 1.2, 12))
    temperature, voltage = temperature.ravel(), voltage.ravel()
    vnom, tnom, kt = 1.0, 25.0, 0.0003
    expected = {"Vth0": 0.38, "m": 1.7, "alpha": 1.4}
    temperature_term = ((temperature + 273.15) / (tnom + 273.15)) ** expected["m"]
    voltage_term = voltage / vnom
    threshold_numerator = vnom - expected["Vth0"]
    threshold_denominator = voltage - (expected["Vth0"] - kt * (temperature - tnom))
    threshold_term = (threshold_numerator / threshold_denominator) ** expected["alpha"]
    measured = temperature_term * voltage_term * threshold_term
    fitted, hits, _ = fit_delay_parameters(
        temperature, voltage, measured, vnom, kt, tnom, "bulk_cmos", 0.4
    )
    assert hits == []
    for parameter, value in expected.items():
        assert fitted[parameter] == pytest.approx(value, abs=1e-5)
    assert relative_error_metrics(temperature, voltage, measured, fitted, kt, tnom, vnom)[0] < 1e-5


@pytest.mark.skipif(shutil.which("ngspice") is None, reason="ngspice is not installed")
def test_ngspice_smoke_test(tmp_path) -> None:
    netlist = tmp_path / "smoke.cir"
    netlist.write_text("V1 in 0 1\nR1 in 0 1k\n.control\nop\nquit\n.endc\n.end\n", encoding="utf-8")
    result = subprocess.run(
        ["ngspice", "-b", str(netlist)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr + result.stdout
