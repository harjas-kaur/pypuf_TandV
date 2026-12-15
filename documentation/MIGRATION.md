# Environment API migration

The public environment API uses `profile`, `temperature`, and `vdd`.
`m` and `alpha` remain optional overrides; `None` takes the values from the
selected JSON profile. If all of `profile`, `temperature`, `vdd`, `m`, and
`alpha` are omitted, simulation stays vanilla with `S = 1` and no mismatch
draw. If any environmental setting or exponent is provided without a profile,
the runtime uses `DEFAULT_PROFILE = "ptm_45nm_hp"`. Its profile values determine
the default operating point and all model parameters.

| Older call | Current call |
| --- | --- |
| `ArbiterPUF(..., profile=profile, temperature=t, vdd=v, T_factor=True, V_factor=True)` | `ArbiterPUF(..., profile=profile, temperature=t, vdd=v)` |
| `ArbiterPUF(..., profile=profile, temperature=t, vdd=v, T_factor=True, V_factor=False)` | `ArbiterPUF(..., profile=profile, temperature=t, vdd=profile.V_nom)` |
| `ArbiterPUF(..., profile=profile, temperature=t, vdd=v, T_factor=False, V_factor=True)` | `ArbiterPUF(..., profile=profile, temperature=profile.T_nom_C, vdd=v)` |
| `ArbiterPUF(..., temperature=t, vdd=v, T_factor=False, V_factor=False)` | `ArbiterPUF(...)` for ideal scaling, or set both coordinates to their nominal values |
| `profile.scaling_factor(t, v, Tfactor=True, Vfactor=False)` | `profile.scaling_factor(t, profile.V_nom)` |
| `PhysicalFactors(...).process(Tfactor=True, Vfactor=False)` | `PhysicalFactors(...).temperature_dependencies()` |
| `puf.r_eval(r, challenges, temperature=t, vdd=v, T_factor=..., V_factor=...)` | `puf.r_eval(r, challenges, temperature=t, vdd=v)` |

`PhysicalFactors` delegates to the same resolved profile as PUF constructors.
The default node's calibrated temperature range is 0–140°C and its fitted
voltage window is 0.8–1.2V; tolerated small voltage excursions warn, and larger
excursions raise. This validation now applies to no-profile runs whenever an
environment is activated. Bias remains unscaled, the old `scale_bias` option
is removed, and the legacy ratio / `isvlsi2026` profile is no longer available.
`V_th0=None` no longer selects a separate voltage formula, and former
hard-coded environment defaults and wide range checks are removed.

The paper's experiment code is maintained in
[pypuf-temp](https://github.com/harjas-kaur/pypuf-temp), tag
[`v2.0.0`](https://github.com/harjas-kaur/pypuf-temp/tree/v2.0.0).
