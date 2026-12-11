# PyPUF-Temp Verification & Port to `pypuf_TandV` Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Verify and fix the environmental modeling (`PhysicalFactors` and `LTFArray`) using `pypuf-temp`'s `pytest` suite and `USE_CASE` verification scripts, then port the verified fixes and deterministic tests into `/home/Harjas/pypuf_TandV`.

**Architecture:** `pypuf_TandV` is the clean library extraction of `pypuf-temp`. We will first establish a reproducible Python virtual environment, resolve the empty `pypuf/` directory in `/home/Harjas/pypuf-temp` (where `USE_CASE/` scripts live in the nested checkout), fix the `LTFArray` and `PhysicalFactors` regressions, verify both `pytest` and `USE_CASE` scripts pass, and finally port the verified code and new `pytest` tests into `/home/Harjas/pypuf_TandV`.

**Tech Stack:** Python 3, `pytest`, `numpy`, `scipy`, `matplotlib`, `git`.

**Spec:** Approved two-phase fix-and-port design from the brainstorming session.

## Global Constraints
- Preserve backward compatibility with upstream `pypuf` APIs when `temperature=None` and `vdd=None` (`T_factor=False`, `V_factor=False`).
- Do not copy heavy paper artifacts (`.png`, `.csv`, `.ipynb`) into `/home/Harjas/pypuf_TandV`.
- Keep all test assertions deterministic (fixed `seed`s, no flaky random thresholds).

## Review Focus
- Default `LTFArray(weight_array, transform='id', bias=...)` without `temperature`/`vdd` must not raise `TypeError` in `PhysicalFactors`.
- `LTFArray.normal_weights(n=..., k=..., seed=...)` must work without requiring `T_factor`, `V_factor`, `temperature`, or `vdd`.
- `PhysicalFactors.process(Tfactor=True, Vfactor=False)` must isolate temperature scaling without dividing by `(vdd / V_nom) ** alpha`.
- Out-of-range inputs (`temperature < 0` or `> 150`, `vdd < 0.5` or `> 5.0`) must raise `ValueError`, and `USE_CASE/verify_reliability_plot.py` must sweep valid ranges.
- Nominal operating point (`T_nom_C`, `V_nom`) must match between `PhysicalFactors` and `README.md`.

---

### Task 1: Set Up Test Environment & Baseline in `pypuf-temp`

**Files:**
- Inspect: `/home/Harjas/pypuf-temp/pypuf-temp/USE_CASE/test_metrics_all_pufs.py`
- Inspect: `/home/Harjas/pypuf-temp/pypuf-temp/USE_CASE/verify_reliability_plot.py`

**Interfaces:**
- Produces: `/home/Harjas/pypuf_TandV/.venv` (Python virtual environment with `pytest`, `numpy`, `scipy`, `matplotlib`).

- [ ] **Step 1: Create `.venv` and install test dependencies**

Run: `python3 -m venv /home/Harjas/pypuf_TandV/.venv && /home/Harjas/pypuf_TandV/.venv/bin/pip install pytest numpy scipy matplotlib more-itertools`
Expected: `Successfully installed ... pytest ...`

- [ ] **Step 2: Run baseline `pytest` on `/home/Harjas/pypuf_TandV/test`**

Run: `/home/Harjas/pypuf_TandV/.venv/bin/pytest /home/Harjas/pypuf_TandV/test -v`
Expected: Failures in `test_ltf` (`TypeError` in `PhysicalFactors.__init__`) and `test_ff_degenerated` (`TypeError` in `normal_weights`).

- [ ] **Step 3: Run baseline `USE_CASE/test_metrics_all_pufs.py` against `pypuf_TandV`**

Run: `PYTHONPATH=/home/Harjas/pypuf_TandV /home/Harjas/pypuf_TandV/.venv/bin/python /home/Harjas/pypuf-temp/pypuf-temp/USE_CASE/test_metrics_all_pufs.py`
Expected: Baseline output showing current metric behavior / any errors.

---

### Task 2: Fix `LTFArray` Backward Compatibility in `base.py`

**Files:**
- Modify: `/home/Harjas/pypuf_TandV/pypuf/simulation/base.py:313-321`
- Modify: `/home/Harjas/pypuf_TandV/pypuf/simulation/base.py:481-489`
- Test: `/home/Harjas/pypuf_TandV/test/simulation/test_delay.py`

**Interfaces:**
- Produces: `LTFArray.normal_weights(cls, n: int, k: int, seed: int, mu: float = 0, sigma: float = 1, *, T_factor: bool = False, V_factor: bool = False, temperature: Optional[float] = None, vdd: Optional[float] = None) -> ndarray`
- Produces: `LTFArray.ltf_eval(self, sub_challenges: ndarray) -> ndarray` skipping `PhysicalFactors` when `not (self.T_factor or self.V_factor)` or when both `temperature` and `vdd` are `None`.

- [ ] **Step 1: Verify existing failing tests**

Run: `/home/Harjas/pypuf_TandV/.venv/bin/pytest /home/Harjas/pypuf_TandV/test/simulation/test_delay.py -v`
Expected: `test_ltf` and `test_ff_degenerated` FAIL.

- [ ] **Step 2: Update `LTFArray.normal_weights` and `LTFArray.ltf_eval` in `pypuf/simulation/base.py`**

Give `normal_weights` keyword-only environmental arguments sensible defaults (`T_factor: bool = False, V_factor: bool = False, temperature: Optional[float] = None, vdd: Optional[float] = None`), and in `ltf_eval` compute `scaling_factor = 1.0` whenever `not self.T_factor and not self.V_factor` (or fall back to nominal `20°C` / `1.35V` only if one factor is enabled and the other coordinate is `None`).

- [ ] **Step 3: Run `pytest` to verify all existing `test/` tests pass**

Run: `/home/Harjas/pypuf_TandV/.venv/bin/pytest /home/Harjas/pypuf_TandV/test -v`
Expected: All tests in `test/simulation/test_base.py` and `test/simulation/test_delay.py` PASS.

---

### Task 3: Fix `PhysicalFactors` Temperature/Voltage Isolation & Add Unit Tests

**Files:**
- Modify: `/home/Harjas/pypuf_TandV/pypuf/simulation/temp_voltage.py:87-160`
- Create: `/home/Harjas/pypuf_TandV/test/simulation/test_temp_voltage.py`

**Interfaces:**
- Consumes: `PhysicalFactors` from `pypuf/simulation/temp_voltage.py`.
- Produces: Verified `PhysicalFactors.temperature_dependencies()`, `voltage_dependencies()`, and `process(Tfactor, Vfactor)` with `test_temp_voltage.py`.

- [ ] **Step 1: Write failing unit tests in `test/simulation/test_temp_voltage.py`**

```python
import pytest
from pypuf.simulation.temp_voltage import PhysicalFactors
from pypuf.simulation import ArbiterPUF
from pypuf.metrics import reliability


def test_temperature_only_ignores_vdd() -> None:
    pf_low_v = PhysicalFactors(temperature=80.0, vdd=0.8)
    pf_high_v = PhysicalFactors(temperature=80.0, vdd=2.5)
    assert pf_low_v.process(Tfactor=True, Vfactor=False) == pytest.approx(
        pf_high_v.process(Tfactor=True, Vfactor=False)
    )


def test_voltage_only_ignores_temperature() -> None:
    pf_cold = PhysicalFactors(temperature=5.0, vdd=1.5)
    pf_hot = PhysicalFactors(temperature=120.0, vdd=1.5)
    assert pf_cold.process(Tfactor=False, Vfactor=True) == pytest.approx(
        pf_hot.process(Tfactor=False, Vfactor=True)
    )


def test_out_of_range_raises() -> None:
    with pytest.raises(ValueError):
        PhysicalFactors(temperature=-10.0, vdd=1.2)
    with pytest.raises(ValueError):
        PhysicalFactors(temperature=25.0, vdd=0.2)


def test_environmental_arbiter_puf_reliability() -> None:
    puf = ArbiterPUF(n=16, seed=1, noisiness=0.05, temperature=85.0, vdd=0.9)
    rel = reliability(puf, seed=42, N=200, r=5)
    assert 0.0 <= rel.mean() <= 1.0
```

- [ ] **Step 2: Run test to verify `test_temperature_only_ignores_vdd` fails**

Run: `/home/Harjas/pypuf_TandV/.venv/bin/pytest /home/Harjas/pypuf_TandV/test/simulation/test_temp_voltage.py -v`
Expected: `test_temperature_only_ignores_vdd` FAILS because `temperature_dependencies()` divides by `volt_term`.

- [ ] **Step 3: Fix `temperature_dependencies()` in `pypuf/simulation/temp_voltage.py`**

In `temperature_dependencies()`, isolate temperature by keeping voltage at `V_nom` (`volt_term = 1.0`), returning `np.power(current_T_K / T_nom_K, m)`.

- [ ] **Step 4: Run `pytest` to verify all tests pass**

Run: `/home/Harjas/pypuf_TandV/.venv/bin/pytest /home/Harjas/pypuf_TandV/test -v`
Expected: All tests PASS.

---

### Task 4: Verify `USE_CASE` Scripts in `pypuf-temp`

**Files:**
- Inspect/Run: `/home/Harjas/pypuf-temp/pypuf-temp/USE_CASE/test_metrics_all_pufs.py`
- Modify (if needed for valid sweep bounds): `/home/Harjas/pypuf-temp/pypuf-temp/USE_CASE/verify_reliability_plot.py`

**Interfaces:**
- Consumes: Fixed `pypuf_TandV` library via `PYTHONPATH=/home/Harjas/pypuf_TandV`.

- [ ] **Step 1: Run `USE_CASE/test_metrics_all_pufs.py`**

Run: `PYTHONPATH=/home/Harjas/pypuf_TandV /home/Harjas/pypuf_TandV/.venv/bin/python /home/Harjas/pypuf-temp/pypuf-temp/USE_CASE/test_metrics_all_pufs.py`
Expected: All 8 PUF architectures compute metrics cleanly with 0 uncaught exceptions.

- [ ] **Step 2: Verify `USE_CASE/verify_reliability_plot.py` with valid `(0..150°C, 0.5..5.0V)` sweep bounds**

Update sweep bounds in `verify_reliability_plot.py` (or clamp to `PhysicalFactors` valid range) and run with `-N 200` using non-interactive `MPLBACKEND=Agg`.
Expected: Exits with code 0 and produces valid reliability grid in `[0, 1]`.

---

### Task 5: Finalize `pypuf_TandV` Documentation & Commit

**Files:**
- Modify: `/home/Harjas/pypuf_TandV/README.md:106-117`

- [ ] **Step 1: Fill in `README.md` usage example and repo structure placeholders**

Replace the `[[ ... ]]` placeholder blocks in `README.md` with a working minimal `ArbiterPUF(..., temperature=85, vdd=0.9)` snippet and the actual directory layout.

- [ ] **Step 2: Run full `pytest` suite and `git status` check**

Run: `cd /home/Harjas/pypuf_TandV && ./.venv/bin/pytest -v && git status`
Expected: All tests PASS; `.venv/` is gitignored or untracked without polluting commits.

- [ ] **Step 3: Commit verified changes in `/home/Harjas/pypuf_TandV`**

```bash
git add pypuf/simulation/base.py pypuf/simulation/temp_voltage.py test/simulation/test_temp_voltage.py README.md
git commit -m "fix: restore LTFArray defaults, isolate temperature scaling, and add PhysicalFactors tests"
```
