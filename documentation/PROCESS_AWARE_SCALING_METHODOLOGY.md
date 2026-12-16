# Process-Aware Delay Scaling Methodology in `pypuf_TandV`

This document summarizes the ISVLSI Alpha-Power Law scaling formula, technology-node parameter extraction/schema, and end-to-end parameter propagation across `pypuf_TandV`'s Arbiter-family PUF simulations.

---

## 1. Scaling Formula & Methodology

### 1.1 Eq. (2) Alpha-Power Law

Implemented in `TechProfile.scaling_factor()` (`pypuf/simulation/tech_profile.py`) and `PhysicalFactors.process()` (`pypuf/simulation/temp_voltage.py`), the normalized delay scaling factor $S(T, V_{\text{DD}})$ relative to a technology node's nominal operating point $(T_{\text{nom},C}, V_{\text{nom}})$ is:

$$S(T, V_{\text{DD}}) = \underbrace{\left(\frac{T_K}{T_{K,\text{nom}}}\right)^m}_{\text{temperature term}} \cdot \underbrace{\left(\frac{V_{\text{DD}}}{V_{\text{nom}}}\right) \cdot \left(\frac{V_{\text{nom}} - V_{\text{th}}(T_{\text{nom}})}{V_{\text{DD}} - V_{\text{th}}(T)}\right)^\alpha}_{\text{voltage \& threshold term}}$$

where:
- $T_K = T_{\text{eff}} + 273.15$ and $T_{K,\text{nom}} = T_{\text{nom},C} + 273.15$ (in Kelvin),
- Threshold voltage varies linearly around nominal temperature:
  $$V_{\text{th}}(T) = V_{\text{th0}} - k_T \cdot (T - T_{\text{nom},C}), \qquad V_{\text{th}}(T_{\text{nom}}) = V_{\text{th0}}$$
- At the nominal operating point $(T_{\text{nom},C}, V_{\text{nom}})$, both terms equal $1.0$, yielding $S(T_{\text{nom},C}, V_{\text{nom}}) = 1.0$.

### 1.2 One-Axis Analysis

The scaling formula always uses both supplied operating coordinates. For a
temperature-only analysis, set `vdd` to `profile.V_nom`; for a voltage-only
analysis, set `temperature` to `profile.T_nom_C`. These are equivalent to
holding the other coordinate at its nominal value, including the temperature
dependence of threshold voltage. With no profile, temperature, voltage, `m`,
or `alpha`, the simulation remains ideal and uses $S = 1.0$. Supplying any
environmental coordinate or exponent without a profile selects
`DEFAULT_PROFILE = "ptm_45nm_hp"`.

Omitted profile coordinates use that profile's nominal values. Optional `m`
and `alpha` arguments override the selected profile values. The one-axis
`PhysicalFactors` methods use the same profile resolution as PUF constructors.

### 1.3 Operating-Point Domain Validation

Before computing $S(T, V_{\text{DD}})$, `TechProfile.validate_operating_point(T, V)` enforces:
1. `T` and `V` are finite and $T > -273.15^\circ\text{C}$,
2. $T \in [T_{\min,C}, T_{\max,C}]$ and, for v2 profiles, uses `fit_window_v` as the calibrated voltage interval,
3. Strictly super-threshold operation: $V_{\text{DD}} > V_{\text{th}}(T)$ and $V_{\text{nom}} > V_{\text{th0}}$.

For a profile with `fit_window_v`, the JSON fields
`window_tol_below_frac` and `window_tol_above_frac` define the tolerated
voltage excursions as fractions of `V_nom`; larger excursions raise
`ValueError`, while smaller excursions outside the fit window emit
`UserWarning`. Profiles without a fit window use `vdd_min`/`vdd_max`.

### 1.4 Effect on PUF Evaluation & Characteristic GRR V-Shape

Inside `LTFArray.ltf_eval()` (`pypuf/simulation/base.py`):
1. The stage-delay weights $W$ (`weight_array[:, :-1]`) are scaled by their
   per-weight factors $S_{ij}(T, V_{\text{DD}})$; without Vth mismatch, this is
   a uniform factor.
2. The bias $b$ (`weight_array[:, -1]`) remains unscaled. `NoisyLTFArray`
   adds Gaussian noise with `sigma_eff = sigma_noise * S_mean`, where
   `S_mean` is the mean of the per-weight scale array or scalar `S`.
   Noise is a user parameter assumed to scale with delay; no separate
   temperature/voltage noise physics is modelled.
3. Consequently:
   - At $(T_{\text{nom},C}, V_{\text{nom}})$, $S = 1.0$, so responses match the nominal golden reference ($100\%$ Global Reference Reliability / $0\%$ bit-flip error when `noisiness=0`).
   - Away from nominal on either side ($T < T_{\text{nom}}$ or $T > T_{\text{nom}}$; $V_{\text{DD}} < V_{\text{nom}}$ or $V_{\text{DD}} > V_{\text{nom}}$), $S \neq 1.0$ shifts the balance between $S \cdot W$ and fixed bias $b$ (and effective SNR under noise), flipping marginal challenges and producing the characteristic **V-shape** in GRR.

---

## 2. Technology Node Parameters (`pypuf/simulation/tech_profiles/`)

The bundled library (`presets.json` and individual `ptm_*.json` files for 25 PTM nodes) stores calibrated `TechProfile` records. Each JSON profile provides:

| JSON Field | Role in Simulation |
| :--- | :--- |
| `T_nom_C`, `V_nom` | Nominal temperature ($25.0^\circ\text{C}$ for PTM nodes) and supply voltage (e.g., $1.8\,\text{V}$ at `180nm`, $1.1\,\text{V}$ at `65nm_lp`, $0.7\,\text{V}$ at `16nm_hp`). Used for normalization and as defaults when `temperature` or `vdd` is omitted. |
| `V_th0`, `k_T` | Delay-fit effective threshold at $T_{\text{nom},C}$ and linear thermal coefficient in $V_{\text{th}}(T) = V_{\text{th0}} - k_T(T - T_{\text{nom},C})$. `V_th0_dc` separately stores the constant-current threshold reference. |
| `m`, `alpha` | Fitted temperature mobility exponent ($m$) and velocity saturation index ($\alpha$) for Eq. (2). |
| `T_min_C`, `T_max_C`, `fit_window_v` | Valid temperature and fitted voltage domain. The window replaces `vdd_min`/`vdd_max` for v2 runtime checks. |
| `fit_rmse_window_pct`, `fit_rmse_dense_pct`, `bounds_hit` | Fit quality in the supported window and across the diagnostic grid, plus parameters close to fit bounds. |
| `kT_source`, `usable`, `unusable_reason` | Traceable card-coefficient or constant-current kT source, and loader eligibility. |
| `vth_sigma` | Device-mismatch standard deviation. |
| `vth_clip_sigma`, `vth_floor_abs_V`, `vth_floor_frac` | JSON-controlled mismatch clip multiplier and shared minimum stage-Vth floor. |
| `overdrive_margin_V`, `window_tol_below_frac`, `window_tol_above_frac` | JSON-controlled minimum headroom and voltage-window tolerances. |
| `rmse_pct`, `max_rel_err_pct` | SPICE-to-model fit error metrics (`load_tech_profile` issues a `UserWarning` if `rmse_pct > 5.0%`). |
| `name`, `source`, `architecture`, `grid` | Profile identifier, source `.pm` card, technology flavor (`bulk_hp`, `bulk_lp`, `bulk_mgk`), and calibration $(T, V_{\text{DD}})$ grid. |

*(For details on how these parameters were extracted from ASU PTM SPICE cards via `ngspice` DC $V_{\text{th}}$ sweeps and 5-stage FO4 transient delay sweeps, see `documentation/PTM_EXTRACTION_METHODOLOGY.md`.)*

### 2.1 Per-stage threshold mismatch and clipping

When `vth_sigma > 0`, `LTFArray` draws its per-stage Gaussian threshold
offsets once using the existing seeded RNG procedure, then clips each offset
to

$$|\Delta V_{\text{th}}| \le \min\left(
\text{vth\_clip\_sigma}\cdot\sigma,\ 
V_{\text{th0}}-\max(\text{vth\_floor\_abs\_V},\text{vth\_floor\_frac}\cdot V_{\text{th0}}),\ 
V_{\text{lo}}-\max_T V_{\text{th}}(T)-\text{overdrive\_margin\_V}
\right).$$

The floor is shared by the clip and runtime stage-threshold validation. If the
clip bound is below one sigma, construction emits a warning with the observed
fraction of devices clipped. Vanilla and zero-`vth_sigma` cases draw no
threshold offsets.

---

## 3. Parameter Resolution and Propagation Pipeline

### 3.1 Construction-Time Resolution (`_resolve_env_config` in `pypuf/simulation/base.py`)

All PUF constructors and `LTFArray` route `(profile, temperature, vdd, m, alpha)` through `_resolve_env_config(...)`:
1. **Vanilla mode** (`profile`, `temperature`, `vdd`, `m`, and `alpha` all `None`):
   - Sets `profile=None`, `temperature=None`, and `vdd=None`.
   - `ltf_eval` evaluates with `scaling_factor = 1.0`, matching original `pypuf`.
2. **Process-aware / Environmental mode** (a `profile`, `temperature`, `vdd`, `m`, or `alpha` is provided):
   - If `profile` is given (preset name, JSON path, or `TechProfile` instance):
     - Loads via `load_tech_profile(profile)`; `usable=false` presets require the explicit `allow_unusable=True` loader override.
     - Defaults omitted `temperature` to `profile.T_nom_C` and omitted `vdd` to `profile.V_nom`.
     - Uses profile `m` and `alpha`, unless explicitly overridden.
     - Validates the operating point via `profile.validate_operating_point(...)`.
   - If `profile is None`, selects `ptm_45nm_hp`; omitted coordinates use its nominal point.

### 3.2 Propagation Across All 8 Arbiter-Family PUFs (`pypuf/simulation/delay.py`)

- **Direct `NoisyLTFArray` subclasses** (`ArbiterPUF`, `XORArbiterPUF`, `LightweightSecurePUF`, `RandomTransformationPUF`, `PermutationPUF`, plus `SimulationMajorityLTFArray`):
  Forward `(temperature, vdd, m, alpha, profile)` to `super().__init__(...)` → `NoisyLTFArray` → `LTFArray`.
  - `XORArbiterPUF.chain(idx)` forwards `self`'s stored environmental attributes into the returned single-chain `LTFArray`.
- **Multi-section / Composite PUFs**:
  - `FeedForwardArbiterPUF`: Resolves config in `super().__init__` and passes stored environmental attributes (`temperature`, `vdd`, `m`, `alpha`, `profile`) into each section's temporary `NoisyLTFArray` inside `val()`.
  - `XORFeedForwardArbiterPUF` (subclass of `XORPUF`): Resolves config once via `_resolve_env_config` and passes all resolved fields to each of the `k` child `FeedForwardArbiterPUF` instances.
  - `InterposePUF` (subclass of `Simulation`): Resolves config once via `_resolve_env_config` and passes all resolved fields to both `self.up` and `self.down` `XORArbiterPUF` instances.

### 3.3 Evaluation & Temporary Overrides (`ltf_eval` and `Simulation.r_eval`)

- **`eval(challenges)`**: `LTFArray.ltf_eval()` computes scaling from the resolved profile (or uses `1.0` in vanilla mode), scales `weight_array[:, :-1]`, computes `einsum('ji,...ji->...j', scaled_weights, sub_challenges)`, adds the unscaled bias, and (`NoisyLTFArray`) adds Gaussian noise.
- **`r_eval(r, challenges, temperature=..., vdd=..., profile=...)`**:
  - `Simulation._temporary_env()` gathers all affected simulation objects via `_env_targets()` (recursing into `XORPUF.simulations` and `InterposePUF.up`/`down`).
  - Saves existing environmental attributes, applies temporary overrides (defaulting omitted `T`/`V` to the profile's nominal values), runs `r` evaluations, and restores original attributes in a `finally:` block.

---

## 4. Related Verification & Plot Artifacts

- Sweep runner: `tools/run_reliability_sweeps.py`
- Acceptance tests: `test/simulation/test_process_aware_pufs.py`
- Generated GRR V-shape plots:
  - `docs/plots/reliability_vs_vdd_by_node.png`
  - `docs/plots/reliability_vs_temp_by_node.png`
  - `docs/plots/grr_vshape_architectures.png`
  - `docs/plots/reliability_heatmaps_xor4.png`
  - `docs/plots/reliability_sweep_summary.json`
