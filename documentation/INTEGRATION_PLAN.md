> Superseded by [MODEL.md](MODEL.md) for current model behavior.
>
> The environment API is `profile`, `temperature`, and `vdd`, with `m` and
> `alpha` available for no-profile calculations. Use the profile nominal
> coordinate for one-axis analyses; use `r_eval()` for temporary overrides.
> See `MIGRATION.md` for updates to older calls.

# Integration Plan: `TechProfile` PTM Scaling in `pypuf`

## Goal
Integrate the extracted ASU PTM `TechProfile` presets (`180nm`–`16nm`) into `pypuf.simulation` so users specify `(profile, temperature, vdd)` cleanly while preserving ideal (`profile=None`) behavior and per-call `r_eval()` corner overrides.

---

## Step 1: Warn on High-RMSE Profiles in `pypuf/simulation/tech_profile.py`
- **File**: [`pypuf/simulation/tech_profile.py`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/tech_profile.py)
- **Changes**:
  - In `load_tech_profile(name_or_path)`: after loading a `TechProfile`, check `if profile.rmse_pct > 5.0:` and emit `warnings.warn(...)` (via `warnings.warn(..., UserWarning, stacklevel=2)`) noting the node's `rmse_pct` and `vdd_min` (covers `ptm_22nm_mgk` 5.22%, `ptm_22nm_lp` 5.61%, and `ptm_16nm_lp` 9.82%).
  - Keep all 18 PTM presets + `isvlsi2026` loadable without raising.

---

## Step 2: Simplify `Simulation`, `LTFArray`, and `NoisyLTFArray` in `pypuf/simulation/base.py`
- **File**: [`pypuf/simulation/base.py`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/base.py)
- **Changes**:
  1. **`Simulation.eval` / `Simulation.r_eval` (lines 44–98)**:
     - Use `(temperature: Optional[float] = None, vdd: Optional[float] = None, profile: Optional[Union[str, TechProfile]] = None)` for temporary overrides.
     - Save/restore `self.temperature`, `self.vdd`, and `self._profile` (and `self.profile`) in a `try ... finally` block so enrollment at nominal `(T_nom_C, V_nom)` and stressed evaluation on the same PUF instance work seamlessly.
     - Add optional `temperature`, `vdd`, `profile` overrides to `eval(...)` as well (or route through the same context helper) so users don't only get overrides in `r_eval(...)`.
  2. **`LTFArray.__init__` & `NoisyLTFArray.__init__` (lines 323–355, 520–540)**:
     - Keep `m` and `alpha` available for no-profile calculations.
     - Add `profile: Optional[Union[str, TechProfile]] = None`, `temperature: Optional[float] = None`, `vdd: Optional[float] = None`.
     - If `profile is not None`: load `self._profile = load_tech_profile(profile)` once at init, and default `temperature` / `vdd` if `None` to `self._profile.T_nom_C` / `self._profile.V_nom`.
  3. **`LTFArray.ltf_eval` (lines 481–489)**:
     - If `self._profile is None`: `scaling_factor = 1.0` (ideal case).
     - Else: resolve `eff_t = self._profile.T_nom_C if self.temperature is None else self.temperature` and `eff_v = self._profile.V_nom if self.vdd is None else self.vdd`, and compute `scaling_factor = self._profile.scaling_factor(eff_t, eff_v)` (which enforces `T_min_C <= T <= T_max_C`, `vdd_min <= vdd <= vdd_max`, and `vdd > V_th(T)`).
  4. **`LTFArray.normal_weights` (line 313)**:
     - Keep weight generation independent of environment settings.

---

## Step 3: Update Delay-Based PUF Classes in `pypuf/simulation/delay.py`
- **File**: [`pypuf/simulation/delay.py`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/delay.py)
- **Changes**:
  - Update all classes (`SimulationMajorityLTFArray`, `XORArbiterPUF`, `ArbiterPUF`, `LightweightSecurePUF`, `PermutationPUF`, `FeedForwardArbiterPUF`, `XORFeedForwardArbiterPUF`, `InterposePUF`, `RandomTransformationPUF`, and any helper/composite classes) to:
    - Accept `profile: Optional[Union[str, TechProfile]] = None`, `temperature: Optional[float] = None`, `vdd: Optional[float] = None`.
    - Keep `m` and `alpha` for no-profile calculations and remove legacy default-value auto-detection.
    - Forward `profile=profile, temperature=temperature, vdd=vdd` cleanly to `super().__init__(...)`.

---

## Step 4: Update & Expand Tests in `test/simulation/`
- **Files**: [`test/simulation/test_tech_profile.py`](file:///home/Harjas/pypuf_TandV/test/simulation/test_tech_profile.py), [`test/simulation/test_temp_voltage.py`](file:///home/Harjas/pypuf_TandV/test/simulation/test_temp_voltage.py)
- **Changes**:
  - Update `test_temp_voltage.py` to test:
    - `ArbiterPUF(n=16, seed=1)` with `profile=None` runs in ideal mode (`scaling_factor == 1.0`).
    - `ArbiterPUF(n=16, seed=1, profile="ptm_65nm_lp")` scales weights according to Eq. (2) when evaluated at stressed `(temperature, vdd)` via `puf.eval(..., temperature=..., vdd=...)`, and returns identical responses at nominal `(25.0, 1.1)` as ideal mode.
    - Operating outside `[vdd_min, vdd_max]` or `[T_min_C, T_max_C]` raises `ValueError`.
    - Loading `ptm_16nm_lp` emits a `UserWarning` about `rmse_pct > 5.0`.
  - Keep `PhysicalFactors` unit tests intact in `test_tech_profile.py` and `test_temp_voltage.py`.

---

## Step 5: Verification
1. Run full test suite:
   ```bash
   /home/Harjas/pypuf_TandV/.venv/bin/pytest /home/Harjas/pypuf_TandV/test
   ```
2. Run a quick smoke script verifying enrollment vs. stressed evaluation across multiple PTM nodes (`ptm_180nm_bulk`, `ptm_65nm_lp`, `ptm_22nm_hp`, `ptm_16nm_hp`).
