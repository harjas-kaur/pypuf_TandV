# Environment and delay model

The simulator has one profile-backed environment path. The default profile
name is `DEFAULT_PROFILE = "ptm_45nm_hp"`; the name is a selector only. Model
values come from the selected JSON node. When `profile`, `temperature`, `vdd`,
`m`, and `alpha` are all omitted, simulation remains vanilla: no environment
is active, `S = 1`, and no per-weight threshold offsets are drawn. Supplying a
profile selects it; supplying any of temperature, voltage, `m`, or `alpha`
without a profile selects the default node. Omitted coordinates use the
profile's nominal point. Explicit `m` and `alpha` are overrides.

## Equations

For profile nominal values `(T_nom_C, V_nom)`, the linear threshold model is

$$V_{\mathrm{th}}(T) = V_{\mathrm{th0}} - k_T (T - T_{\mathrm{nom},C}).$$

If `vth_sigma > 0`, two independent per-path manufacturing offsets ($p \in \{a, b\}$)
are drawn once per weight at construction from separate deterministic RNG streams,
each with shape `(k, n)`, and clipped to the profile's `vth_delta_clip_bound()`:

$$\Delta^p_{ij} \sim \mathcal{N}(0,\mathrm{vth\_sigma}^2).$$

Temperature is essentially uniform across a compact PUF, but each transistor's
threshold temperature coefficient varies with process effects such as doping,
effective length, and oxide variation. `kT_sigma` models that per-path spread
as an independent calibration parameter:

$$
\kappa^p_{ij} \sim \mathcal{N}(0,\mathrm{kT\_sigma}^2),
\qquad |\kappa^p_{ij}| \le \mathrm{vth\_clip\_sigma}\,\mathrm{kT\_sigma}.
$$

Each path's threshold is

$$
V^p_{\mathrm{th},ij}(T)
= V_{\mathrm{th0}}+\Delta^p_{ij}
- (k_T+\kappa^p_{ij})(T-T_{\mathrm{nom},C}).
$$

`kT_sigma` has no PDK-card value; it is a calibration parameter and defaults
to `0.0` V/K. Calibrating against Lee et al. (2004) (`4.8%` GRR error at
$T_{\mathrm{nom}} + 40\,^\circ\mathrm{C}$ on `ptm_180nm_bulk`, `noisiness=0.02`,
provisional `kt_device` profile) yields `kT_sigma = 0.0577 mV/K`
(`kT_sigma / k_T = 0.060`).

Each path's scaling factor is

$$
S^p_{ij}(T,V) =
\left(\frac{T_K}{T_{\mathrm{nom},K}}\right)^m
\left(\frac{V}{V_{\mathrm{nom}}}\right)
\left(
\frac{V_{\mathrm{nom}}-V_{\mathrm{th0}}-\Delta^p_{ij}}
{V-V^p_{\mathrm{th},ij}(T)}
\right)^\alpha,
$$

where `T_K = T + 273.15` and `T_nom_K = T_nom_C + 273.15`. Physically, $(T, V)$
scale each path delay $D$ (not the small difference $w_{ij} = D_a - D_b$). Defining
the path-delay ratio $R = D / \sigma_w$ ($\sigma_w$ is the typical weight scale: 1 for the built-in PUFs; for a user-built LTFArray it is the optional `sigma_weight` argument, defaulting to the RMS of the supplied weights) from
Pelgrom mismatch of one path element ($\sigma_{\mathrm{rel}} = \alpha\,\mathrm{vth\_sigma}/(V_{\mathrm{nom}} - V_{\mathrm{th0}})$,
$R = 1 / (\sqrt{2}\,\sigma_{\mathrm{rel}})$, or an explicit JSON `path_delay_ratio`),
each weight scales as

$$
w_{ij}(T,V) = w_{ij}\,\bar{S}_{ij} + R\,\sigma_w\,(S^a_{ij} - S^b_{ij}),
\qquad \bar{S}_{ij} = \frac{S^a_{ij} + S^b_{ij}}{2}.
$$

At `(T_nom_C, V_nom)`, $S^p_{ij} = 1$ so $w_{ij}(T_{\mathrm{nom},C}, V_{\mathrm{nom}}) = w_{ij}$
exactly. The bias is a fixed offset and is **not scaled**.

Noise is Gaussian with a user-selected standard deviation. For random
weights, `sigma_noise = sqrt(n) * sigma_w * noisiness`; under an active
environment, the effective standard deviation is:

$$
\sigma_{\mathrm{eff}} =
\sigma_{\mathrm{noise}} S_{\mathrm{mean}}.
$$

Here `S_mean` is the mean of the `(k, n)` mean-path scaling array $\bar{S}_{ij}$,
or the scalar `S` when no per-weight array is active. `SimulationMajorityLTFArray.majority_vote`
uses the same $\sigma_{\mathrm{eff}}$ rule. At the nominal point `S_mean = 1`, so
`sigma_eff = sigma_noise`. Vanilla mode has no active environment and keeps
`sigma_eff = sigma_noise`.

This is a modeling assumption: noise is a user parameter assumed to scale
with delay; no separate temperature/voltage noise physics is modelled.

## Reliability metrics

**Global reference reliability (GRR)** compares a noisy PUF read at an
operational point `(T, V)` with a nominal reference.  In the silicon-style
definition, the nominal reference is the majority vote of noisy reads at
nominal conditions.  `nominal_reference(puf_instance, N, seed, votes=11)`
creates this reference using a noise stream derived independently from
`(seed, 'nominal_reference')` (leaving the instance's own noise PRNG state
untouched), and `reliability_at_point(puf_instance, reference)`
measures the resulting reliability.  The default 11-read convention follows
Lee et al. (2004); one read is obtained with `votes=1`.  With noise enabled,
GRR at nominal conditions is below 1 even though there is no environmental
drift.

### Silicon validation (`kT_sigma = 0.0577 mV/K`, provisional `kt_device` profiles)

| Quantity | Silicon reference | Model (mean ± 95% CI) | Status |
|---|---|---|---|
| Calibration (`ptm_180nm_bulk`, `+40°C`, `noisiness=0.02`) | Lee 2004: `4.8%` | `4.799%` | Calibrated |
| Nominal (`ptm_180nm_bulk`, `noisiness=0.02` / `0.03`) | Lee 2004: `0.7%`; FPGA: `0.45–1.58%` | `0.704% ± 0.035%` / `1.055% ± 0.057%` | Pass |
| `±2% VDD` at `25°C` (`ptm_180nm_bulk`, `noisiness=0.02`) | Lee 2004: `3.7%` | `1.072% ± 0.052%` (`-2%`), `1.062% ± 0.053%` (`+2%`) | Below silicon (~3.5×) |
| Box `0..85°C × ±10% V` (`65nm_lp`, `45nm_*`, `noisiness=0.02`) | Katzenbeisser 2012: `< 10%` | `7.515%–8.974%` (`45nm_lp`: `10.152% ± 0.588%`) | Pass (4/5 `<10%`, `45nm_lp` at `10%`) |
| 4-XOR parity (`180nm_bulk`, `+40°C` / `-2% VDD`) | `(1-(1-2p)^4)/2`: `16.606%` / `4.150%` | `16.422% ± 0.368%` / `4.131% ± 0.108%` | Pass |
| LRR (`180nm_bulk`, `noisiness=0.02`, nom / `+40°C` / `-10% V`) | Flat by design | `99.069%` / `99.072%` / `99.088%` (±`0.04%`) | Pass |

**Local reference reliability (LRR)** compares two independent noisy reads at
the same operational point, isolating intrinsic read-to-read noise from
nominal-reference and environmental effects.

## References

Lee, J. W., Lim, D., Gassend, B., Suh, G. E., van Dijk, M., and Devadas, S.,
"A technique to build a secret key in integrated circuits for identification
and authentication applications," Symposium on VLSI Circuits, 2004,
pp. 176-179.

## Variables and units

| Variable / field | Source | Meaning and use | Units |
| --- | --- | --- | --- |
| `profile` | Runtime argument | Profile name, path, or `TechProfile`; chooses the JSON node. | — |
| `DEFAULT_PROFILE` | Module constant | Default node name only: `ptm_45nm_hp`. | — |
| `temperature` | Runtime argument | Operating temperature; defaults to `T_nom_C` when a profile is active. | °C |
| `vdd` | Runtime argument | Operating supply; defaults to `V_nom` when a profile is active. | V |
| `m` | JSON `m`; optional runtime override | Temperature exponent in `S`. | — |
| `alpha` | JSON `alpha`; optional runtime override | Voltage/overdrive exponent in `S`. | — |
| `T_nom_C` | JSON | Reference temperature. | °C |
| `V_nom` | JSON | Reference supply voltage. | V |
| `T_min_C`, `T_max_C` | JSON | Allowed profile temperature bounds. | °C |
| `vdd_min`, `vdd_max` | JSON | Voltage bounds when no `fit_window_v` is present. | V |
| `fit_window_v` | JSON | Calibrated low/high voltage fit window; the configured tolerance fields control warning/error margins. | V |
| `V_th0` | JSON | Delay-fit threshold at `T_nom_C`; used by the threshold and scaling equations. | V |
| `k_T` | JSON | Linear temperature coefficient of threshold voltage. | V/K |
| `vth_sigma` | JSON | Standard deviation of per-weight threshold offsets; zero disables offset draws. | V |
| `kT_sigma` | JSON, default `0.0` | Calibration standard deviation of per-path threshold-temperature coefficients; no PDK-card value. | V/K |
| `path_delay_ratio` | JSON, optional | Explicit path-delay ratio $R = D/\sigma_w$; if omitted, derived from `1/(sqrt(2)*sigma_rel)`. | — |
| `vth_clip_sigma` | JSON, default `3.0` | Multiplier on `vth_sigma` in the symmetric clip bound. | — |
| `vth_floor_abs_V` | JSON, default `0.1` | Absolute component of the minimum stage-threshold floor. | V |
| `vth_floor_frac` | JSON, default `0.3` | Fraction of `V_th0` used by the minimum stage-threshold floor. | — |
| `overdrive_margin_V` | JSON, default `0.15` | Reserved overdrive at the lowest calibrated voltage for the offset clip bound. | V |
| `window_tol_below_frac` | JSON, default `0.05` | Permitted extrapolation below `fit_window_v`, as a fraction of `V_nom`. | — |
| `window_tol_above_frac` | JSON, default `0.10` | Permitted extrapolation above `fit_window_v`, as a fraction of `V_nom`. | — |
| `sigma_noise` | Runtime/model parameter | Base Gaussian noise standard deviation before profile scaling. | Model units |
| `k`, `n` | Runtime dimensions | Number of LTF weights and weights per LTF; offset shape is `(k, n)`. | — |
| `weight_array[:, :-1]` | Runtime weights | Delay weights multiplied by `S_ij`. | Model units |
| `weight_array[:, -1]` / `bias` | Runtime argument | Fixed additive bias, not multiplied by `S_ij`. | Model units |
| `T_K`, `T_nom_K` | Derived | Absolute operating and nominal temperatures. | K |
| `V_th(T)` | Derived | Threshold voltage at the operating temperature. | V |
| `Delta_ij` | Construction-time draw | Per-weight threshold offset, clipped once and reused across evaluations. | V |
| `S_ij`, `S_mean` | Derived | Per-weight delay scale and mean scale used by the noise model. | — |
| `sigma_eff` | Derived | Standard deviation of Gaussian evaluation noise. | Model units |

`TechProfile` rejects temperatures outside `[T_min_C, T_max_C]`, sub-threshold
operating points, and voltages beyond the configured fit tolerance. Values
within a tolerance but outside `fit_window_v` produce a warning. The default
node's temperature range is 0–140°C and its fit window is 0.8–1.2V.

## Provenance and scope

The following JSON fields document source data, extraction quality, or
eligibility rather than entering the delay-scaling equation:
`name`, `source`, `architecture`, `rmse_pct`, `max_rel_err_pct`,
`fit_rmse_*`, `fit_max_window_pct`, `kT_source`, `alpha_nmos`, `alpha_pmos`,
`bounds_hit`, `temperature_inversion`, `extraction_version`, `V_th0_dc`,
`grid`, `usable`, and `unusable_reason`. `usable` is additionally a loader
gate; it does not change the scaling formula.

Eleven of the 25 bundled profiles have `usable=false` and are rejected by the
loader unless explicitly allowed. Per-weight independent offsets approximate
threshold variation; actual arbiter PUF weights share stage delays.
Feed-forward Arbiter PUF sections use zero additive bias. The model does not
include metastability windows, slew/load effects, spatial correlation, or
aging. Bistable ring PUFs use a separate evaluation model and do not use the
`NoisyLTFArray` noise parameter.
