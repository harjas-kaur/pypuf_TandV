# Environment API migration

The public environment API uses `profile`, `temperature`, and `vdd`. For
no-profile calculations, `m` and `alpha` remain available. Scaling always uses
both coordinates; leave the other axis at the profile's nominal value for a
one-axis analysis. `PhysicalFactors.temperature_dependencies()` and
`voltage_dependencies()` are the corresponding standalone one-axis helpers.

| Older call | Current call |
| --- | --- |
| `ArbiterPUF(..., profile=profile, temperature=t, vdd=v, T_factor=True, V_factor=True)` | `ArbiterPUF(..., profile=profile, temperature=t, vdd=v)` |
| `ArbiterPUF(..., profile=profile, temperature=t, vdd=v, T_factor=True, V_factor=False)` | `ArbiterPUF(..., profile=profile, temperature=t, vdd=profile.V_nom)` |
| `ArbiterPUF(..., profile=profile, temperature=t, vdd=v, T_factor=False, V_factor=True)` | `ArbiterPUF(..., profile=profile, temperature=profile.T_nom_C, vdd=v)` |
| `ArbiterPUF(..., temperature=t, vdd=v, T_factor=False, V_factor=False)` | `ArbiterPUF(...)` for ideal scaling, or set both coordinates to their nominal values |
| `profile.scaling_factor(t, v, Tfactor=True, Vfactor=False)` | `profile.scaling_factor(t, profile.V_nom)` |
| `PhysicalFactors(...).process(Tfactor=True, Vfactor=False)` | `PhysicalFactors(...).temperature_dependencies()` |
| `puf.r_eval(r, challenges, temperature=t, vdd=v, T_factor=..., V_factor=...)` | `puf.r_eval(r, challenges, temperature=t, vdd=v)` |

Omitted profile coordinates default to the profile's nominal point. With no
profile, an entirely omitted environment remains ideal; specifying either
coordinate uses the established no-profile defaults for the other coordinate.
The paper's experiment code is maintained in
[pypuf-temp](https://github.com/harjas-kaur/pypuf-temp), tag
[`v2.0.0`](https://github.com/harjas-kaur/pypuf-temp/tree/v2.0.0).
