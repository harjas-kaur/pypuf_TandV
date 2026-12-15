# ASU PTM Parameter Extraction Methodology

This document describes the v2 procedure used to convert ASU Predictive Technology Model (PTM) SPICE model cards (`.pm`) into `TechProfile` JSON presets.

The pipeline is implemented across three modules:
- [`tools/extract_asu_ptm.py`](file:///home/Harjas/pypuf_TandV/tools/extract_asu_ptm.py): Automated `ngspice` netlist generation, simulation orchestration, $V_{\text{th}}(T)$ extraction, Eq. (2) Alpha-Power Law fitting via `scipy.optimize.least_squares`, and validation.
- [`pypuf/simulation/tech_profile.py`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/tech_profile.py): `TechProfile` dataclass, operating-point domain validation, Eq. (2) scaling evaluation, and JSON serialization.
- [`pypuf/simulation/temp_voltage.py`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/temp_voltage.py): `PhysicalFactors` wrapper integrating `TechProfile` presets into PUF MUX delay simulation.

---

## 1. Pipeline Overview

```
ASU PTM (.pm)
   │
   ▼  parse_ptm_card()
PTMCardInfo (nmos/pmos model names, vth0 seeds, node_nm, V_nom)
   │
   ├─► DC sweeps: single-device Id(Vgs) at Vds=Vnom, and constant-current Vth at Vds=50mV
   │      └─► card kt1 coefficients when available; otherwise constant-current Vth(T) fit
   │
   └─► Sweep 2: ngspice 5-stage FO4 transient sweep (sweep_delay.cir)
          └─► stage 3→4 t_pd(T, V_DD) on a dense grid ─► normalized measured delays
                 │
                 ▼  joint fit of (Vth0_eff, m, alpha), with kT fixed
          window metrics, bounds flags, usability decision
                 │
                 ▼  apply the 3% fit-window usability rule
          TechProfile JSON (<name>.json) + windowed validation plot
```

---

## 2. Step 1: Parsing the PTM Model Card

`parse_ptm_card(pm_path, v_nom_override=None)` reads the `.pm` file and preprocesses SPICE line continuations (`\r?\n\s*\+` joined into single lines):

1. **Model Identification**: Scans `.model <name> nmos|pmos ...` statements (case-insensitive) to record `nmos_model`, `pmos_model`, and the absolute magnitude of each device's `vth0` parameter. Raises `ValueError` if either NMOS or PMOS `vth0` cannot be found.
2. **Technology Node & Nominal Supply (`V_nom`)**: Extracts `node_nm` from `(\d+)\s*nm` in the filename. If `v_nom_override` (`--v-nom`) is not supplied, `V_nom` is selected from `NODE_NOMINAL_VDD` (defaulting to `1.0 V` if the node is unlisted):

| Node (nm) | 180 | 130 | 90 | 65 | 45 | 32 | 22 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`V_nom` (V)** | 1.8 | 1.3 | 1.2 | 1.1 | 1.0 | 0.9 | 0.8 |

---

## 3. Step 2: DC Threshold and Temperature Coefficient

### 3.1 Constant-current threshold

At each temperature in
$$T \in \{0,\ 12.5,\ 25,\ 40,\ 60,\ 80,\ 100,\ 120,\ 140\}^\circ\text{C},$$
the extraction runs low-drain-bias ($V_{DS}=50\text{ mV}$) DC sweeps and defines
the constant-current threshold at $I_D=100\text{ nA}\cdot W/L$. Planar devices
use $W_n/L=2$ and $W_p/L=4$ in the extraction testbench. FinFET width is
derived from the PTM-MG card geometry as
$W=N_{fin}(2H_{fin}+T_{fin})$, with $L=L_{min}$; the testbench uses one NMOS
fin and two PMOS fins. The NMOS and PMOS thresholds are averaged to define
$V_{\text{th,eff}}(T)$, and the 25°C value is retained separately as
`V_th0_dc`.

### 3.2 kT source and single-device alpha

For cards defining BSIM4 `kt1`, `kt1l`, and `kt2`, the per-polarity
temperature coefficient is calculated from the card parameters:
$$k_T=\left|\frac{kt1+kt1l/L_{eff}+kt2V_{BS}}{T_{nom,K}}\right|.$$
`Tnom` is interpreted in kelvin (a card value at or below 200 is Celsius and
converted to kelvin; omitted values use 27°C), `Leff` is in micrometres, and
$V_{BS}=0$ for the extraction testbench. NMOS and PMOS magnitudes are averaged
and recorded with `kT_source="card_kt1"`. For cards without the BSIM4
coefficients, `k_T` is the negative slope from a linear fit to the averaged
constant-current thresholds; those profiles record
`kT_source="const_current"`. The maximum-$g_m$ tangent is not used to derive
`k_T`.

The high-$V_{DS}$ (`VDS=Vnom`) Id(Vgs) sweep at 25°C also gives informational
`alpha_nmos` and `alpha_pmos` values. Each alpha is fitted with free threshold
and gain in strong inversion, $V_{GS}\ge V_{\text{th,CC}}+0.1$ V.

## 4. Step 3: Dense FO4 inverter-chain delay sweep

The voltage grid contains at least 12 points from
$V_{\text{th,eff}}(140^\circ\text{C})+0.05$ V to $1.3V_{nom}$, plus $V_{nom}$.
Six candidate points are added across the possible fit window, in addition to the base grid.
The transient grid uses the nine temperatures above. The 5-stage FO4 inverter
chain topology and 50%-to-50% stage 3→4 measurements are described below.
Planar transient sweeps use the existing 2.5 ns run; FinFET sweeps use the
1.5 ns variant and record every missing measurement as a failed point.
---

### 4.1 Exact Netlist Topology (`build_delay_sweep_netlist`)

`sweep_delay.cir` defines a parameterized supply `.param pvdd = 1.0`, `Vdd vdd 0 {pvdd}`, and an inverter subcircuit `.subckt inv a y vdd_s gnd_s` using the same sizing ($W_p = 4L$, $W_n = 2L$):

```
Vin (PULSE 0 -> pvdd, 100p delay, 20p tr/tf, 1n pw, 2.2n period)
 │
 ▼
[X1] ─n1─► [X2] ─n2─► [X3] ─n3─► [X4] ─n4─► [X5] ─► n5
                             │          │
                             ├─► X3d1   ├─► X4d1
                             ├─► X3d2   ├─► X4d2
                             └─► X3d3   └─► X4d3
                          (3 dummy loads each -> FO4)
```

- **Main 5-stage chain**: `X1` through `X5` (`in -> n1 -> n2 -> n3 -> n4 -> n5`).
- **FO4 loading on measured stages**: Stages 3 (`n3`) and 4 (`n4`) each drive 1 downstream stage (`X4` or `X5`) plus 3 dummy `inv` instances (`X3d1`–`X3d3` on `n3`, `X4d1`–`X4d3` on `n4`), giving both nodes an exact Fan-Out of 4.
- **Transient measurement**: For every $(T, V_{DD})$ grid point (`alterparam pvdd = <vdd>`, `reset`, `option temp = <T>`), `ngspice` measures 50%-to-50% propagation delays across stage 4 (`n3 -> n4`, `VAL = 0.5 * vdd`). The planar run is 2.5 ns; FinFET run is 1.5 ns:
  - `tplh`: `TRIG v(n3) FALL=1 TARG v(n4) RISE=1`
  - `tphl`: `TRIG v(n3) RISE=1 TARG v(n4) FALL=1`
- **Average delay & normalization**:
  $$t_{pd}(T, V_{DD}) = \frac{t_{pLH} + t_{pHL}}{2}, \qquad S_{\text{meas}}(T, V_{DD}) = \frac{t_{pd}(T, V_{DD})}{t_{pd}(T_{\text{nom},C}, V_{\text{nom}})}$$

---

## 5. Step 4: Eq. (2) Alpha-Power Law Formulation & Fitting

### 5.1 Eq. (2) Delay Scaling Model

In `alpha_power_scaling`, `TechProfile.scaling_factor`, and
`PhysicalFactors.process`, normalized delay scaling relative to
$(T_{\text{nom},C}, V_{\text{nom}})$ is modeled by:

$$S(T, V_{DD}) = \left(\frac{T_K}{T_{\text{nom},K}}\right)^{m} \cdot \left(\frac{V_{DD}}{V_{\text{nom}}}\right) \cdot \left(\frac{V_{\text{nom}} - V_{\text{th0}}}{V_{DD} - V_{\text{th}}(T)}\right)^{\alpha}$$

where:
- $T_K = T + 273.15$ and $T_{\text{nom},K} = T_{\text{nom},C} + 273.15$,
- $V_{\text{th}}(T) = V_{\text{th0}} - k_T (T - T_{\text{nom},C})$,
- $m$ is the temperature mobility exponent,
- $\alpha$ is the velocity saturation index.

Both supplied operating coordinates are used by `TechProfile.scaling_factor`
and `PhysicalFactors.process()`. A one-axis analysis holds the other coordinate
at its nominal value ($T_{\text{nom},C}$ or $V_{\text{nom}}$). Eq. (2) with the
temperature-dependent threshold voltage is the only runtime formula.

### 5.2 Windowed bounded nonlinear least squares

`fit_window_v` is the voltage interval formed by intersecting
$[0.8V_{nom},1.2V_{nom}]$ with the strong-inversion condition
$V\ge V_{\text{th,eff}}(T)+0.15$ V. The required lower endpoint is based on the
hottest measured effective threshold. At least six distinct measured voltages
must remain in the window. $k_T$ is fixed to the DC/card value; $V_{\text{th0,eff}}$,
$m$, and $\alpha$ are fit jointly to normalized FO4 delays:

$$r_i(V_{\text{th0,eff}},m,\alpha) =
\frac{S_{\text{model}}(T_i,V_i;V_{\text{th0,eff}},m,\alpha)-S_{\text{meas},i}}
{S_{\text{meas},i}}$$

- **Bounds**: $\alpha\in[1,2]$, $V_{\text{th0,eff}}\in[0.05,V_{nom}-0.15]$ V.
  Bulk CMOS uses $m\in[0.5,3]$; FinFET and MGK use $m\in[-0.5,2]$.
- A value within 1% of its allowed range is included in `bounds_hit`.
- No voltage floor is raised to meet an error target.

---

## 6. Step 5: Validation Criteria & `TechProfile` Export

### 6.1 Fit errors and usability

The profile records RMSE and maximum relative error within the fit window, plus
RMSE across all measured dense points where the model has positive overdrive.
The profile is marked `usable=false` if there are fewer than six fit-window
voltages, if the fitted alpha or Vth0 is within 1% of a bound, or if window
RMSE exceeds 3%. It remains in the preset file for inspection, but the loader
rejects it unless `allow_unusable=True` is explicitly supplied. Failed SPICE
points are listed in `grid.failed_points`. Each node also has a plot with SPICE
points, fit-window model curves, and the dense-grid extrapolation shaded.

### 6.2 Runtime validation

For profiles with a calibrated voltage interval `fit_window_v`, the
`window_tol_below_frac` and `window_tol_above_frac` JSON fields set the
permitted relative excursions; tolerated excursions warn and larger ones
raise `ValueError`. Temperature range and strict positive-overdrive checks
remain active. Profiles without `fit_window_v` use `vdd_min`/`vdd_max`.

The validated `TechProfile` is serialized and bundled into [`pypuf/simulation/tech_profiles/presets.json`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/tech_profiles/presets.json) (packaged via `setup.py` `package_data`), so library users do not need `ngspice` or PDK files unless they want to extract custom technology nodes.

---

## 7. Anatomy of a `TechProfile` Preset

Each entry in `presets.json` is a self-contained JSON object mapped directly to the `TechProfile` dataclass:

| Field | Type | Units | Meaning & Role |
| :--- | :--- | :--- | :--- |
| `name` | `str` | — | Unique preset identifier (e.g., `"ptm_65nm_lp"`). |
| `source` | `str` | — | Provenance filename or reference (e.g., `"65nm_bulk.pm"`). |
| `architecture` | `str` | — | Process tier tag (for example `"bulk_hp"`, `"bulk_lp"`, or `"finfet_hp"`). |
| `T_nom_C` | `float` | °C | Nominal reference temperature where $S(T_{\text{nom}}, V_{\text{nom}}) = 1.0$. |
| `V_nom` | `float` | V | Nominal supply voltage for the technology node. |
| `T_min_C`, `T_max_C` | `float` | °C | Calibrated temperature bounds (`0.0` to `140.0` °C for PTM presets). |
| `vdd_min`, `vdd_max` | `float` | V | Retained for compatibility; v2 profiles use `fit_window_v` for runtime voltage validity. |
| `V_th0` | `float` | V | Delay-fit effective threshold at `T_nom_C` used by Eq. (2). |
| `k_T` | `float` | V/K | Linear threshold voltage temperature coefficient in $V_{\text{th}}(T) = V_{\text{th0}} - k_T (T - T_{\text{nom},C})$. |
| `m` | `float` | — | Fitted temperature mobility exponent in Eq. (2). |
| `alpha` | `float` | — | Fitted carrier velocity saturation index in Eq. (2). |
| `fit_window_v` | `list[float]` | V | Lower and upper voltage edges of the fitted region. |
| `fit_rmse_window_pct`, `fit_max_window_pct` | `float` | % | Relative fit errors within `fit_window_v`. |
| `fit_rmse_dense_pct` | `float` | % | RMSE over valid measured dense-grid points, including points outside the fit window. |
| `kT_source`, `V_th0_dc` | `str`, `float` | source, V | Provenance of kT and separate constant-current DC threshold reference; `V_th0` is the delay-fitted effective threshold. |
| `alpha_nmos`, `alpha_pmos` | `float` | — | Informational single-device strong-inversion alpha fits. |
| `bounds_hit`, `temperature_inversion` | `list`, `int` | — | Fitted bounds within 1% and the measured sign of d(delay)/dT at Vnom (-1, 0, +1). |
| `vth_sigma`, `noise_scale_nom` | `float` | V, — | Existing Stage 1.5 mismatch and nominal noise calibrations, preserved unchanged during extraction. |
| `vth_clip_sigma`, `vth_floor_abs_V`, `vth_floor_frac` | `float` | —, V, — | JSON-driven Vth mismatch clip multiplier and shared threshold floor. |
| `overdrive_margin_V`, `window_tol_below_frac`, `window_tol_above_frac` | `float` | V, —, — | JSON-driven mismatch headroom and fit-window tolerances. |
| `extraction_version`, `usable`, `unusable_reason` | `int`, `bool`, `str` | — | Extraction version and explicit loader eligibility. |
| `grid` | `dict \| null` | °C, V | Exact `temps_C` and `vdds_V` arrays swept in `ngspice` for reproducibility (`null` for analytical baseline). |

---

## 8. Model interpretation and scope

Eq. (2) is used as an alpha-power-law approximation fitted to a generic FO4
inverter-chain delay proxy, not a particular standard cell or a complete PDK
timing model. The fitted `V_th0`, `m`, and `alpha` are effective parameters
for this topology and its sizing. Predictions are supported inside
`fit_window_v`; the denser outside-window points are diagnostic and do not
expand the supported operating range. Users with another cell or topology
should re-extract and provide a custom profile.

## 9. Using your own PDK

The planar extractor accepts an ASU-style `.pm` card containing NMOS and PMOS
`.model` entries. It builds its own generic FO4 proxy netlist around those
models; it does not ingest an arbitrary user netlist unchanged. Run it with
`ngspice` available on `PATH`:

```bash
.venv/bin/python tools/extract_asu_ptm.py /path/to/process.pm \
  --name my_process --architecture bulk_cmos --v-nom 1.0 \
  --output-dir ./custom_profiles --plot ./custom_profiles/my_process.png
```

The output JSON contains the fitted Eq. (2) parameters, `fit_window_v`,
window/dense-grid errors, `bounds_hit`, `kT_source`, DC threshold reference,
and `usable` status. `fit_window_v` is the range where the fit is calibrated;
`fit_rmse_window_pct` and `fit_rmse_dense_pct` distinguish in-window quality
from broader-grid error. A bound flag or `usable=false` requires investigation,
not parameter extrapolation. For a different model-card syntax, device sizing,
or gate topology, adapt the card parser/netlist builders and refit against that
topology rather than treating this generic proxy as a cell timing model.

Load the generated JSON by path and pass the resulting profile to a PUF:

```python
from pypuf.simulation import ArbiterPUF
from pypuf.simulation.tech_profile import load_tech_profile

profile = load_tech_profile("./custom_profiles/my_process.json")
puf = ArbiterPUF(n=64, seed=1, profile=profile)
```

Profiles marked unusable are rejected by default. `allow_unusable=True` is an
explicit diagnostic override; it does not change the recorded usability status
or expand the calibrated voltage window.
