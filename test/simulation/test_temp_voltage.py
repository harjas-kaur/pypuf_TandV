import pytest

from pypuf.metrics import reliability
from pypuf.simulation import ArbiterPUF, RandomTransformationPUF
from pypuf.simulation.temp_voltage import PhysicalFactors


def test_temperature_only_uses_nominal_vdd() -> None:
    pf_low_v = PhysicalFactors(temperature=80.0, vdd=0.8)
    pf_high_v = PhysicalFactors(temperature=80.0, vdd=2.5)
    assert pf_low_v.temperature_dependencies() == pytest.approx(
        pf_high_v.temperature_dependencies()
    )


def test_voltage_only_uses_nominal_temperature() -> None:
    pf_cold = PhysicalFactors(temperature=5.0, vdd=1.5)
    pf_hot = PhysicalFactors(temperature=120.0, vdd=1.5)
    assert pf_cold.voltage_dependencies() == pytest.approx(
        pf_hot.voltage_dependencies()
    )


def test_nominal_coordinates_return_one() -> None:
    pf = PhysicalFactors(temperature=20.0, vdd=1.0)
    assert pf.process() == pytest.approx(1.0)


def test_out_of_range_raises() -> None:
    with pytest.raises(ValueError):
        PhysicalFactors(temperature=-10.0, vdd=1.2)
    with pytest.raises(ValueError):
        PhysicalFactors(temperature=25.0, vdd=0.2)


def test_environmental_arbiter_puf_reliability() -> None:
    puf = ArbiterPUF(n=16, seed=1, noisiness=0.05, temperature=85.0, vdd=0.9)
    rel = reliability(puf, seed=42, N=200, r=5)
    assert 0.0 <= float(rel.mean()) <= 1.0


def test_environmental_random_transformation_puf_reliability() -> None:
    puf_a = RandomTransformationPUF(n=16, k=2, seed=1, noisiness=0.05, temperature=85.0, vdd=0.9)
    puf_b = RandomTransformationPUF(n=16, k=2, seed=1, noisiness=0.05, temperature=85.0, vdd=0.9)
    rel_a = reliability(puf_a, seed=42, N=100, r=5)
    rel_b = reliability(puf_b, seed=42, N=100, r=5)
    assert 0.0 <= float(rel_a.mean()) <= 1.0
    assert float(rel_a.mean()) == pytest.approx(float(rel_b.mean()))
