# Node-Derived, $(T, V_{\text{DD}})$-Dependent Thermal Noise Approach

**Status**: Approved Design Approach (Zero New PUF Constructor Parameters)  
**Target Repo**: `/home/Harjas/pypuf_TandV`  
**Related Docs**: [PELGROM_VTH_MISMATCH_APPROACH.md](./PELGROM_VTH_MISMATCH_APPROACH.md), [COPILOT_HANDOFF.md](./COPILOT_HANDOFF.md)

---

## 1. Design Principle & Motivation

Currently, `NoisyLTFArray` (`pypuf/simulation/base.py`) computes a single static standard deviation at construction time:
$$\sigma_{\text{noise}, 0} = \sqrt{n} \cdot \sigma_w \cdot \text{noisiness}$$
and keeps it constant across all operating temperatures, supply voltages, and technology nodes. Because the deterministic delay signal scales as $S(T, V_{\text{DD}}) \cdot \Delta t$, whenever $S(T, V_{\text{DD}}) > 1$ (e.g., high temperature in planar bulk nodes), the effective signal-to-noise ratio $\text{SNR} = |S \cdot \Delta t| / \sigma_{\text{noise}, 0}$ **artificially increases**, causing Local Repeatability Reliability (LRR) to rise at high temperature instead of degrading.

To fix this without adding any new user-facing PUF constructor parameters:
1. Each `alpha_power_vth` node in `presets.json` stores a node-derived nominal noise susceptibility factor $\kappa_{\text{node}}$ (`noise_scale_nom`, normalized to `ptm_65nm_lp = 1.0`).
2. `NoisyLTFArray.ltf_eval()` dynamically scales $\sigma_{\text{noise}, 0}$ using $\kappa_{\text{node}}$ and the first-principles CMOS thermal-noise $(T, V_{\text{DD}})$ dependence.
3. Vanilla mode (no profile or environmental arguments) keeps `sigma_eff = self.sigma_noise` unchanged. An explicit environment without a profile selects `ptm_45nm_hp` and uses its JSON noise parameters.

---

## 2. First-Principles Derivation (Thermal Channel Jitter)

Start from the normalized Sakurai–Newton alpha-power stage delay:
$$t_d(T, V_{\text{DD}}) = t_{d,\text{nom}} \cdot S(T, V_{\text{DD}})$$
$$S(T, V_{\text{DD}}) = \left(\frac{T_K}{T_{K,\text{nom}}}\right)^m \cdot \left(\frac{V_{\text{DD}}}{V_{\text{nom}}}\right) \cdot \left(\frac{V_{\text{nom}} - V_{\text{th0}}}{V_{\text{DD}} - V_{\text{th}}(T)}\right)^\alpha$$

During a logic/MUX switching transition of duration $\sim t_d \propto \frac{C_L V_{\text{DD}}}{I_{\text{on}}}$ driving load capacitance $C_L$, white thermal channel noise has current power spectral density $S_{i_n} = 4 k_B T_K \gamma g_m$. Integrating this noise current onto $C_L$ over the transition window $t_d$ yields charge variance:
$$\sigma_Q^2 \propto (k_B T_K \, g_m) \cdot t_d$$
Converting charge uncertainty to timing jitter ($\sigma_{t_d} = \sigma_Q / I_{\text{on}}$):
$$\sigma_{t_d}^2 \propto \frac{k_B T_K \, g_m \, t_d}{I_{\text{on}}^2} = t_d^2 \cdot \frac{k_B T_K}{C_L V_{\text{DD}}} \cdot \frac{g_m}{I_{\text{on}}}$$

In the alpha-power MOSFET model, $I_{\text{on}} \propto (V_{\text{DD}} - V_{\text{th}}(T))^\alpha$, which gives transconductance efficiency:
$$\frac{g_m}{I_{\text{on}}} = \frac{\alpha}{V_{\text{DD}} - V_{\text{th}}(T)}$$
Substituting this into $\sigma_{t_d}^2$ gives the dimensionless jitter-to-delay ratio:
$$\left(\frac{\sigma_{t_d}}{t_d}\right)^2 \propto \frac{k_B T_K \cdot \alpha}{C_L \cdot V_{\text{DD}} \cdot \left(V_{\text{DD}} - V_{\text{th}}(T)\right)}$$

---

## 3. Node-Derived Nominal Scale ($\kappa_{\text{node}}$) & Off-Nominal Formula

### 3.1 Cross-Node Nominal Susceptibility (`noise_scale_nom`)
At each node's nominal operating point $(T_{\text{nom}, C}, V_{\text{nom}})$, the minimum-sized PUF 2-to-1 MUX gate capacitance scales with oxide/channel geometry from the node's PTM / PTM-MG `.pm` card:
$$C_{\text{gate}} = \frac{\varepsilon_{\text{ox}}}{\text{EOT}} \cdot W_{\text{eff}} \cdot L_{\text{eff}}$$
where:
- **Planar CMOS (`180nm`–`16nm`)**: $L_{\text{eff}} = L_{\min}$, $W_{\text{eff}} = 2 L_{\min}$, $\text{EOT}$ from `toxe`/`eot`.
- **FinFET (`20nm`–`7nm` `PTM-MG`, $N_{\text{fin}}=1$)**: $L_{\text{eff}} = L_{\text{gate}}$, $W_{\text{eff}} = 2 H_{\text{fin}} + T_{\text{fin}}$, $\text{EOT}$ from `EOT`/`TOXE`.

Each node's raw nominal thermal jitter-to-delay susceptibility is:
$$\chi_{\text{node}} = \sqrt{\frac{T_{K,\text{nom}} \cdot \alpha}{C_{\text{gate}} \cdot V_{\text{nom}} \cdot (V_{\text{nom}} - V_{\text{th0}})}}$$

Because `pypuf`'s `noisiness` parameter is a dimensionless multiplier tuned to $\text{LRR} \approx 0.90\text{–}0.98$ at nominal, we normalize $\chi_{\text{node}}$ to the `65nm` literature reference node (`ptm_65nm_lp`):
$$\kappa_{\text{node}} = \text{noise\_scale\_nom} = \frac{\chi_{\text{node}}}{\chi_{\text{ptm\_65nm\_lp}}}$$
with node-specific `noise_scale_nom` values from the profile JSON. Older bulk nodes (`180nm`–`90nm`) have $\kappa_{\text{node}} < 1.0$ (larger $C_{\text{gate}}$ and $V_{\text{nom}}$), while scaled HKMG and FinFET nodes (`22nm`–`7nm`) have $\kappa_{\text{node}} > 1.0$ (fewer switching electrons and tighter overdrive).

### 3.2 Dynamic Evaluation Formula in `NoisyLTFArray.ltf_eval()`
For an active profile, noise uses the configured operating
point $(T_{\text{eff}}, V_{\text{eff}})$. In a one-axis analysis, set the other
coordinate to its profile nominal value.
$$\sigma_{\text{eff}}(T_{\text{eff}}, V_{\text{eff}}) = \sigma_{\text{noise}, 0} \cdot \kappa_{\text{node}} \cdot S_{\text{mean}}(T_{\text{eff}}, V_{\text{eff}}) \cdot \sqrt{\frac{T_{K,\text{eff}}}{T_{K,\text{nom}}} \cdot \frac{V_{\text{nom}} (V_{\text{nom}} - V_{\text{th0}})}{V_{\text{eff}} (V_{\text{eff}} - V_{\text{th}}(T_{\text{eff}}))}}$$
where $S_{\text{mean}}$ is the scalar `scaling_factor` (or `np.mean(scaling_factor)` when per-stage $\Delta V_{\text{th}, l, i}$ produces a `(k, n)` array).

Key physical properties:
1. **Cancels artificial $S > 1$ SNR boost**: Both signal $\Delta t$ and noise $\sigma_{\text{eff}}$ scale with $S(T, V_{\text{DD}})$.
2. **High-$T$ degradation**: Effective SNR drops as $\sqrt{T_{K,\text{nom}} / T_{K,\text{eff}}}$, so LRR decreases monotonically with temperature on both planar and FinFET nodes.
3. **Low-$V_{\text{DD}}$ degradation**: Effective SNR drops as $\sqrt{\frac{V_{\text{eff}} (V_{\text{eff}} - V_{\text{th}}(T_{\text{eff}}))}{V_{\text{nom}} (V_{\text{nom}} - V_{\text{th0}})}}$, with stronger sensitivity on low-headroom scaled nodes.
4. **Nominal exactness**: At $(T_{\text{nom}, C}, V_{\text{nom}})$, $\sigma_{\text{eff}} = \sigma_{\text{noise}, 0} \cdot \kappa_{\text{node}}$.

*(Note: Power-supply / substrate voltage ripple noise $\sigma_{\text{supply}} \propto \left|\partial t_d / \partial V_{\text{DD}}\right| \sigma_{V_{\text{DD}}}$ is omitted in this zero-parameter baseline to avoid introducing an uncalibrated supply-ripple ratio $w_{\text{th}}$.)*

---

## 4. Published References

1. **Timing Jitter in CMOS Ring Oscillators / Delay Chains**:  
   A. Hajimiri and T. H. Lee, *"A general theory of phase noise in electrical oscillators,"* **IEEE Journal of Solid-State Circuits (JSSC)**, Vol. 33, No. 2, pp. 179–194, Feb. 1998. DOI: `10.1109/4.658619`
2. **Jitter Scaling with Supply Voltage & Technology**:  
   A. Hajimiri, S. Limotyrakis, and T. H. Lee, *"Jitter and phase noise in ring oscillators,"* **IEEE Journal of Solid-State Circuits (JSSC)**, Vol. 34, No. 6, pp. 790–804, June 1999. DOI: `10.1109/4.766813`
3. **Physical Phase Noise & Thermal Jitter Derivation**:  
   A. A. Abidi, *"Phase noise and jitter in CMOS ring oscillators,"* **IEEE Journal of Solid-State Circuits (JSSC)**, Vol. 41, No. 8, pp. 1803–1816, Aug. 2006. DOI: `10.1109/JSSC.2006.876206`
4. **Alpha-Power Delay & $g_m / I_{\text{on}}$ Model**:  
   T. Sakurai and A. R. Newton, *"Alpha-power law MOSFET model and its applications to CMOS inverter delay and other formulas,"* **IEEE Journal of Solid-State Circuits (JSSC)**, Vol. 25, No. 2, pp. 584–594, Apr. 1990. DOI: `10.1109/4.52187`
