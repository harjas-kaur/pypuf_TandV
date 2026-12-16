> Superseded by [MODEL.md](MODEL.md) for current model behavior.

# Pelgrom-Calibrated Per-Stage $V_{\text{th}}$ Mismatch Approach

---

## 1. Profile-Defined Per-Stage Mismatch

Each technology profile stores `vth_sigma` alongside `m`, `alpha`, `V_th0`,
and `k_T`. PUF constructors use the profile's mismatch value:

1. **Profile calibration (`TechProfile.vth_sigma`)**: Each PTM profile stores a
   Pelgrom-derived standard deviation in volts. A value of zero disables
   threshold-offset draws. Vanilla simulations have no profile offsets.
2. **Static per-instance draw (`LTFArray.__init__`)**: When `vth_sigma > 0`,
   `LTFArray` draws `self._vth_delta` with shape `(k, n)` from
   $\mathcal{N}(0, \sigma_{\Delta V_{\text{th}}}^2)$ once during construction,
   using a dedicated PRNG derived from `seed`.
   The offset remains fixed across `eval()`, `r_eval()`, and temporary
   environment overrides.
3. **Vectorized operating-point scaling (`TechProfile.scaling_factor`)**:
   $$V_{\text{th}, l, i}(T) = (V_{\text{th0}} + \Delta V_{\text{th}, l, i}) - k_T (T - T_{\text{nom}, C})$$
   $$S_{l, i}(T, V_{\text{DD}}) = \left(\frac{T_K}{T_{K, \text{nom}}}\right)^m \cdot \left(\frac{V_{\text{DD}}}{V_{\text{nom}}}\right) \cdot \left(\frac{V_{\text{nom}} - (V_{\text{th0}} + \Delta V_{\text{th}, l, i})}{V_{\text{DD}} - V_{\text{th}, l, i}(T)}\right)^\alpha$$
   - Guarantees $S_{l,i}(T_{\text{nom}, C}, V_{\text{nom}}) \equiv 1.0$ for every stage $(l, i)$.
   - Enforces super-threshold operating points and clips offsets to the
     configured headroom bound.

---

## 2. How $\sigma_{\Delta V_{\text{th}}}$ and $A_{V_{\text{th}}}$ Are Determined Per Node

### 2.1 Pelgrom's Law
$$\sigma_{\Delta V_{\text{th}}} = \frac{A_{V_{\text{th}}}}{\sqrt{W \cdot L}}$$
where $A_{V_{\text{th}}}$ is the Pelgrom mismatch coefficient ($\text{mV}\cdot\mu\text{m}$) and $(W, L)$ are the effective width and channel length ($\mu\text{m}$) of the PUF 2-to-1 MUX transistors.

### 2.2 Canonical Minimum-Sized PUF MUX Geometry
- **Planar CMOS (`180nm`–`16nm` BSIM4)**:
  $$L = L_{\min}, \qquad W = 2 L_{\min}$$
- **FinFET (`20nm`–`7nm` BSIM-CMG `PTM-MG`, $N_{\text{fin}} = 1$)**:
  $$L = L_{\text{gate}}, \qquad W_{\text{eff}} = N_{\text{fin}} \cdot (2 H_{\text{fin}} + T_{\text{fin}})$$
  where `L`/`LGATE`, `HFIN`, and `TFIN` are read from the node's PTM-MG card.

### 2.3 Determining $A_{V_{\text{th}}}$
ASU PTM / PTM-MG `.pm` cards are nominal (TT) compact models and do not include statistical Monte Carlo mismatch cards. Therefore, $A_{V_{\text{th}}}$ is derived from PTM physical parameters and cross-checked against published silicon benchmarks:

1. **Planar Bulk CMOS (`180nm`–`45nm`) — Analytical RDF Formula**:  
   Computed directly from `toxe` ($t_{\text{ox}}$) and `ndep` ($N_{\text{dep}}$) in the PTM `.pm` card:
   $$A_{V_{\text{th}}, \text{RDF}} = \frac{q \, t_{\text{ox}}}{\varepsilon_{\text{ox}}} \sqrt{\frac{N_{\text{dep}} \, W_{\text{dep}}}{3}}$$
   where $W_{\text{dep}} = \sqrt{\frac{2 \varepsilon_{\text{Si}} (2 \phi_F)}{q N_{\text{dep}}}}$ and $\phi_F = \frac{k_B T}{q} \ln\!\left(\frac{N_{\text{dep}}}{n_i}\right)$.

2. **Planar HKMG (`32nm`–`16nm`) & FinFET (`20nm`–`7nm`) — EOT Scaling**:  
   Where Metal-Gate Granularity (MGG) and Line-Edge Roughness (LER) dominate over RDF, $A_{V_{\text{th}}}$ scales with effective oxide thickness (`toxe` / `eot` from the PTM card):
   $$A_{V_{\text{th}}} \approx c_{\text{ox}} \cdot \text{EOT}$$
   cross-checked against published silicon ranges:
   - Planar SiON (`180nm`–`45nm`): $A_{V_{\text{th}}} \approx 2.0\text{–}5.5\ \text{mV}\cdot\mu\text{m}$
   - Planar HKMG (`32nm`–`16nm`): $A_{V_{\text{th}}} \approx 1.5\text{–}3.0\ \text{mV}\cdot\mu\text{m}$
   - FinFET (`20nm`–`7nm`): $A_{V_{\text{th}}} \approx 1.0\text{–}2.0\ \text{mV}\cdot\mu\text{m}$

---

## 3. Published References

1. **Pelgrom's Law**:  
   M. J. M. Pelgrom, A. C. J. Duinmaijer, and A. P. G. Welbers, *"Matching Properties of MOS Transistors,"* **IEEE Journal of Solid-State Circuits (JSSC)**, Vol. 24, No. 5, pp. 1433–1440, Oct. 1989. DOI: `10.1109/JSSC.1989.572629`
2. **Experimental RDF Fluctuation Origin**:  
   T. Mizuno, J.-i. Okamura, and A. Toriumi, *"Experimental study of threshold voltage fluctuation due to statistical variation of channel dopant number in MOSFET's,"* **IEEE Transactions on Electron Devices (TED)**, Vol. 41, No. 11, pp. 2216–2221, Nov. 1994.
3. **Closed-Form Analytical RDF $A_{V_{\text{th}}}$ Model**:  
   P. A. Stolk, F. P. Widdershoven, and D. B. M. Klaassen, *"Modeling Statistical Dopant Fluctuations in MOS Transistors,"* **IEEE Transactions on Electron Devices (TED)**, Vol. 45, No. 9, pp. 1960–1971, Sept. 1998. DOI: `10.1109/16.711362`
4. **Multi-Fab $V_{\text{th}}$ Variability Decomposition & EOT/MGG Scaling**:  
   K. Takeuchi, T. Fukai, T. Tsunomura, A. T. Putra, A. Nishida, S. Kamohara, and T. Hiramoto, *"Understanding Random Threshold Voltage Fluctuation by Comparing Multiple Fabs and Technologies,"* **2007 IEEE International Electron Devices Meeting (IEDM)**, pp. 467–470. DOI: `10.1109/IEDM.2007.4418975`
5. **Alpha-Power Delay Law**:  
   T. Sakurai and A. R. Newton, *"Alpha-power law MOSFET model and its applications to CMOS inverter delay and other formulas,"* **IEEE Journal of Solid-State Circuits (JSSC)**, Vol. 25, No. 2, pp. 584–594, Apr. 1990.

---

## 4. Scope

The per-weight offsets approximate independent threshold mismatch for delay
weights. They are not a model of spatial correlation or a full transistor-level
device distribution. Profile and extraction details are documented in
[`MODEL.md`](MODEL.md) and
[`PTM_EXTRACTION_METHODOLOGY.md`](PTM_EXTRACTION_METHODOLOGY.md).

