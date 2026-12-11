# ASU PTM Parameter Extraction Methodology

This document describes the end-to-end methodology used in `pypuf_TandV` to convert ASU Predictive Technology Model (PTM) SPICE model cards (`.pm`) into validated `TechProfile` JSON presets for temperature- and voltage-aware delay scaling.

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
   ├─► Sweep 1: ngspice DC V_GS sweep (sweep_vth.cir)
   │      └─► max-g_m tangent intercept ─► V_th,eff(T) ─► linear fit ─► (V_th0, k_T)
   │
   └─► Sweep 2: ngspice 5-stage FO4 transient sweep (sweep_delay.cir)
          └─► stage 3→4 t_pd(T, V_DD) ─► S_meas = t_pd / t_pd,nom
                 │
                 ▼  fit_alpha_power_law() via scipy.optimize.least_squares
          (m, alpha, rmse_pct, max_rel_err_pct)
                 │
                 ▼  validate rmse_pct <= 5.0% & compute vdd_min
          TechProfile JSON (<name>.json) + optional overlay plot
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

## 3. Step 2: Sweep 1 — Threshold Voltage & Temperature Coefficient (`V_th0`, `k_T`)

### 3.1 DC Sweep Netlist Topology (`build_vth_sweep_netlist`)

All transistors use minimum channel length $L = \text{l\_eff\_nm} \text{ (or } \text{node\_nm} \text{, fallback } 65\text{ nm)}$ with a 2:1 PMOS-to-NMOS width ratio:
- $W_n = 2 L$, $W_p = 4 L$.

`sweep_vth.cir` instantiates two isolated single-transistor testbenches with source and bulk tied to ground (`0`):
- **NMOS**: `Vds_n dn 0 <V_nom>`, `Vgs_n gn 0 0`, `Mn dn gn 0 0 <nmos_model> W=<W_n>n L=<L>n`
- **PMOS**: `Vds_p dp 0 <-V_nom>`, `Vgs_p gp 0 0`, `Mp dp gp 0 0 <pmos_model> W=<W_p>n L=<L>n`

Inside `.control`, `ngspice` iterates over the default temperature grid:
$$T \in \{0,\ 25,\ 50,\ 75,\ 100,\ 125,\ 140\}^\circ\text{C}$$
At each temperature (`option temp = <T>`), it runs 101-point DC sweeps:
- `dc Vgs_n 0 <V_nom> <V_nom/100>` → writes `i(Vds_n)` to `vth_n_<T>.dat`
- `dc Vgs_p 0 <-V_nom> <-V_nom/100>` → writes `i(Vds_p)` to `vth_p_<T>.dat`

### 3.2 Max-$g_m$ Tangent Intercept Extraction (`extract_vth_from_id_vgs`)

For each temperature and device type, `|V_GS|` and `|I_D|` are loaded from the `.dat` file, and the transconductance is computed numerically via central differences (`np.gradient`):
$$g_m(V_{GS}) = \frac{d|I_D|}{d|V_{GS}|}$$

Let $\text{idx} = \arg\max(g_m)$ and $g_{m,\max} = g_m[\text{idx}]$ (requiring $g_{m,\max} > 0$). The threshold voltage is the voltage-axis intercept of the tangent line to $|I_D(V_{GS})|$ at the point of maximum transconductance:
$$V_{\text{th}} = V_{GS}[\text{idx}] - \frac{|I_D[\text{idx}]|}{g_{m,\max}}$$

At each temperature $T$, the effective CMOS threshold voltage is the arithmetic mean of the NMOS and PMOS values:
$$V_{\text{th,eff}}(T) = \frac{V_{\text{th},n}(T) + V_{\text{th},p}(T)}{2}$$

### 3.3 Linear Temperature Fit (`fit_vth_temperature_coeff`)

`V_th0` and `k_T` are obtained by ordinary linear regression (`np.polyfit` of degree 1) of $V_{\text{th,eff}}(T)$ against $\Delta T = T - T_{\text{nom},C}$ (default $T_{\text{nom},C} = 25.0^\circ\text{C}$):
$$V_{\text{th}}(T) = V_{\text{th0}} - k_T (T - T_{\text{nom},C})$$
where `V_th0` is the fitted intercept at $T_{\text{nom},C}$ and `k_T = -slope` (in $\text{V/K}$, positive when $V_{\text{th}}$ decreases as temperature rises).

---

## 4. Step 3: Sweep 2 — 5-Stage FO4 Inverter Chain Delay

### 4.1 Voltage Grid Selection

Before running the transient sweep, `run_ngspice_sweeps` constructs the supply-voltage grid:
1. Generates 7 linearly spaced voltages across $[0.7 V_{\text{nom}}, 1.3 V_{\text{nom}}]$ rounded to 4 decimal places, ensuring $V_{\text{nom}}$ is included.
2. Filters to strictly super-threshold points satisfying:
   $$V_{DD} > \max_{T \in \text{DEFAULT\_TEMPS\_C}} V_{\text{th}}(T) + 0.1\text{ V}$$
   and guarantees $V_{\text{nom}}$ remains in `v_grid`.

### 4.2 Exact Netlist Topology (`build_delay_sweep_netlist`)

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
- **Transient measurement**: For every $(T, V_{DD})$ grid point (`alterparam pvdd = <vdd>`, `reset`, `option temp = <T>`, `tran 1p 2.5n`), `ngspice` measures 50%-to-50% propagation delays across stage 4 (`n3 -> n4`, `VAL = 0.5 * vdd`):
  - `tplh`: `TRIG v(n3) FALL=1 TARG v(n4) RISE=1`
  - `tphl`: `TRIG v(n3) RISE=1 TARG v(n4) FALL=1`
- **Average delay & normalization**:
  $$t_{pd}(T, V_{DD}) = \frac{t_{pLH} + t_{pHL}}{2}, \qquad S_{\text{meas}}(T, V_{DD}) = \frac{t_{pd}(T, V_{DD})}{t_{pd}(T_{\text{nom},C}, V_{\text{nom}})}$$

---

## 5. Step 4: Eq. (2) Alpha-Power Law Formulation & Fitting

### 5.1 Eq. (2) Delay Scaling Model

In `alpha_power_scaling`, `TechProfile.scaling_factor` (`model_variant="alpha_power_vth"`), and `PhysicalFactors.process`, normalized delay scaling relative to $(T_{\text{nom},C}, V_{\text{nom}})$ is modeled by:

$$S(T, V_{DD}) = \left(\frac{T_K}{T_{\text{nom},K}}\right)^{m} \cdot \left(\frac{V_{DD}}{V_{\text{nom}}}\right) \cdot \left(\frac{V_{\text{nom}} - V_{\text{th0}}}{V_{DD} - V_{\text{th}}(T)}\right)^{\alpha}$$

where:
- $T_K = T + 273.15$ and $T_{\text{nom},K} = T_{\text{nom},C} + 273.15$,
- $V_{\text{th}}(T) = V_{\text{th0}} - k_T (T - T_{\text{nom},C})$,
- $m$ is the temperature mobility exponent,
- $\alpha$ is the velocity saturation index.

When `Tfactor=False` or `Vfactor=False` in `TechProfile.scaling_factor` / `PhysicalFactors.process`, the disabled factor is held at its nominal value ($T_{\text{nom},C}$ or $V_{\text{nom}}$). When `model_variant="legacy_ratio"` (or `V_th0 is None` in `PhysicalFactors`), the model falls back to $(T_K / T_{\text{nom},K})^m / (V_{DD} / V_{\text{nom}})^\alpha$.

### 5.2 Bounded Nonlinear Least Squares (`fit_alpha_power_law`)

With $V_{\text{th0}}$ and $k_T$ fixed from Sweep 1, $(m, \alpha)$ are fitted to $S_{\text{meas}}(T_i, V_i)$ using `scipy.optimize.least_squares` minimizing relative residuals:

$$r_i(m, \alpha) = \frac{S_{\text{model}}(T_i, V_i; m, \alpha) - S_{\text{meas},i}}{S_{\text{meas},i}}$$

- **Initial guess**: `x0 = [1.5, 1.3]` ($m_0 = 1.5$, $\alpha_0 = 1.3$)
- **Parameter bounds**: $m \in [0.5,\ 2.5]$, $\alpha \in [0.8,\ 2.2]$

---

## 6. Step 5: Validation Criteria & `TechProfile` Export

### 6.1 Fit Error Metrics & Acceptance Gate

From the fitted predictions $S_{\text{model},i}$, `fit_alpha_power_law` computes point-wise relative percentage error $\varepsilon_i = \frac{|S_{\text{model},i} - S_{\text{meas},i}|}{S_{\text{meas},i}} \times 100\%$:
- **`rmse_pct`**: $\sqrt{\frac{1}{N}\sum_{i=1}^{N} \varepsilon_i^2}$
- **`max_rel_err_pct`**: $\max_{i} \varepsilon_i$

`extract_profile_from_pm` enforces `rmse_pct <= max_rmse_pct` (default `5.0%`), raising `RuntimeError` if exceeded. When `--plot` is provided, `save_validation_plot` generates an overlay PNG comparing `S_SPICE(T, V_DD)` markers against `S_model(T, V_DD)` curves at each temperature.

### 6.2 Super-Threshold Domain Bounds (`vdd_min`) & Runtime Validation

To prevent evaluation near or below threshold where Eq. (2) diverges, `vdd_min` is recorded as:
$$\text{vdd\_min} = \max\left(\min(V_{\text{arr}}),\ \text{round}\left(\max_{T \in \text{DEFAULT\_TEMPS\_C}} V_{\text{th}}(T) + 0.1,\ 4\right)\right)$$

At simulation time, `TechProfile.validate_operating_point(temperature, vdd)` enforces:
1. $T_{\min,C} \le T \le T_{\max,C}$
2. $\text{vdd\_min} \le V_{DD} \le \text{vdd\_max}$
3. $V_{DD} > V_{\text{th}}(T)$ (when `model_variant == "alpha_power_vth"`)

The validated `TechProfile` is serialized and bundled into [`pypuf/simulation/tech_profiles/presets.json`](file:///home/Harjas/pypuf_TandV/pypuf/simulation/tech_profiles/presets.json) (packaged via `setup.py` `package_data`), so library users do not need `ngspice` or PDK files unless they want to extract custom technology nodes.

---

## 7. Anatomy of a `TechProfile` Preset

Each entry in `presets.json` is a self-contained JSON object mapped directly to the `TechProfile` dataclass:

| Field | Type | Units | Meaning & Role |
| :--- | :--- | :--- | :--- |
| `name` | `str` | — | Unique preset identifier (e.g., `"ptm_65nm_lp"`, `"isvlsi2026"`). |
| `source` | `str` | — | Provenance filename or reference (e.g., `"65nm_bulk.pm"`). |
| `architecture` | `str` | — | Process tier tag (`"bulk_hp"`, `"bulk_lp"`, or `"analytical_baseline"`). |
| `model_variant` | `str` | — | `"alpha_power_vth"` (full Eq. 2 with $V_{\text{th}}(T)$) or `"legacy_ratio"` (ISVLSI baseline). |
| `T_nom_C` | `float` | °C | Nominal reference temperature where $S(T_{\text{nom}}, V_{\text{nom}}) = 1.0$ (`25.0` °C for PTM, `20.0` °C for `isvlsi2026`). |
| `V_nom` | `float` | V | Nominal supply voltage for the technology node. |
| `T_min_C`, `T_max_C` | `float` | °C | Calibrated temperature bounds (`0.0` to `140.0` °C for PTM presets). |
| `vdd_min`, `vdd_max` | `float` | V | Validated super-threshold supply voltage bounds (`vdd_min` enforces safety margin above $\max_T V_{\text{th}}(T)$). |
| `V_th0` | `float` | V | Effective NMOS/PMOS threshold voltage at `T_nom_C` from Sweep 1. |
| `k_T` | `float` | V/K | Linear threshold voltage temperature coefficient in $V_{\text{th}}(T) = V_{\text{th0}} - k_T (T - T_{\text{nom},C})$. |
| `m` | `float` | — | Fitted temperature mobility exponent in Eq. (2). |
| `alpha` | `float` | — | Fitted carrier velocity saturation index in Eq. (2). |
| `rmse_pct` | `float` | % | Relative root-mean-square error between Eq. (2) and `ngspice` FO4 delays across the `(T, V_DD)` grid. |
| `max_rel_err_pct` | `float` | % | Worst-case point-wise relative error across the `(T, V_DD)` grid (typically at the lowest-$V_{DD}$ corner). |
| `grid` | `dict \| null` | °C, V | Exact `temps_C` and `vdds_V` arrays swept in `ngspice` for reproducibility (`null` for analytical baseline). |

---

## 8. Bundled ASU PTM Preset Summary (`presets.json`)

All 9 bulk CMOS ASU PTM nodes (plus `isvlsi2026`) were extracted using `ngspice` 45.2 over $T \in \{0, 25, 50, 75, 100, 125, 140\}^\circ\text{C}$ and super-threshold $V_{DD} \in [0.7\,V_{\text{nom}}, 1.3\,V_{\text{nom}}]$:

| Preset | $V_{\text{nom}}$ (V) | $[v_{\text{dd,min}}, v_{\text{dd,max}}]$ (V) | $V_{th0}$ (V) | $k_T$ (V/K) | $m$ | $\alpha$ | RMSE (%) | Max Err (%) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `isvlsi2026` | 1.00 | [0.50, 5.00] | 0.0000 | 0.00000 | 1.500 | 1.200 | 0.00 | 0.00 |
| `ptm_65nm_lp` | 1.10 | [0.77, 1.43] | 0.3517 | 0.00038 | 2.027 | 1.393 | 2.32 | 7.90 |
| `ptm_45nm_hp` | 1.00 | [0.70, 1.30] | 0.3982 | 0.00009 | 1.946 | 1.488 | 2.99 | 9.73 |
| `ptm_45nm_lp` | 1.10 | [0.77, 1.43] | 0.6484 | 0.00009 | 2.433 | 1.162 | 2.07 | 6.68 |
| `ptm_32nm_hp` | 0.90 | [0.63, 1.17] | 0.3657 | 0.00009 | 2.081 | 1.718 | 4.42 | 13.11 |
| `ptm_32nm_lp` | 1.00 | [0.80, 1.30] | 0.6196 | 0.00006 | 2.500 | 1.310 | 3.15 | 5.85 |
| `ptm_22nm_hp` | 0.80 | [0.56, 1.04] | 0.3212 | 0.00013 | 2.266 | 1.956 | 5.34 | 15.55 |
| `ptm_22nm_lp` | 0.95 | [0.76, 1.235] | 0.6297 | -0.00001 | 2.500 | 1.526 | 8.11 | 12.28 |
| `ptm_16nm_hp` | 0.70 | [0.49, 0.91] | 0.2632 | 0.00018 | 2.456 | 2.198 | 5.95 | 17.68 |
| `ptm_16nm_lp` | 0.90 | [0.72, 1.17] | 0.5779 | -0.00000 | 2.500 | 2.038 | 17.61 | 27.34 |

**Physical Interpretation of Error Trends:** For `65nm`–`32nm` nodes, the super-threshold Alpha-Power Law matches `ngspice` within `2.07%–4.42%` RMSE. In nanoscale `LP` nodes (`22nm_lp`, `16nm_lp`), high nominal $V_{\text{th0}}$ ($\approx 0.58\text{–}0.63\text{ V}$) leaves very small gate overdrive ($V_{DD} - V_{\text{th}} \approx 0.13\text{–}0.14\text{ V}$) at the lowest $V_{DD}$ grid points, entering the near-threshold regime where exponential subthreshold conduction causes the power-law approximation to underestimate delay.
