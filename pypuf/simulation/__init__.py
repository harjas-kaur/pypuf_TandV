r"""
# PUF Simulation Guide

This module provides hardware-inspired PUF models, challenge-response evaluation,
and process/temperature/voltage (PVT) scaling.

## Quick Comparison of PUF Architectures

| Class | Key Parameters | Default `noisiness` | Notes |
|---|---|---|---|
| `ArbiterPUF` | `n, seed=None, noisiness=0` | `0` | Single-chain delay PUF (`k=1`). |
| `XORArbiterPUF` | `n, k, seed=None, transform=None, noisiness=0` | `0` | `k` parallel Arbiter chains XORed together. |
| `FeedForwardArbiterPUF` | `n, ff, seed=None, noisiness=0` | `0` | Arbiter PUF with feed-forward loops `ff=[(i, j), ...]`. |
| `XORFeedForwardArbiterPUF` | `n, k, ff, seed=None, noisiness=0` | `0` | `k` feed-forward chains XORed together. |
| `InterposePUF` | `n, k_down, k_up=1, interpose_pos=None, seed=None, noisiness=0.05` | `0.05` | Two-layer XOR PUF; upper output feeds into `interpose_pos`. |
| `LightweightSecurePUF` | `n, k, seed=None, noisiness=0` | `0` | XOR Arbiter PUF with Majzoobi shift/XOR input transform (`n` even). |
| `PermutationPUF` | `n, k, seed=None, noisiness=0` | `0` | XOR Arbiter PUF with derangement permutations per chain. |
| `RandomTransformationPUF` | `n, k, seed=None, noisiness=0` | `0` | XOR Arbiter PUF with independent random bit transforms per chain. |
| `BistableRingPUF` | `n, weights` | n/a | Single-ring LTF model (`weights` shape `(n + 1,)`). **No noise or T/V delay model.** |
| `XORBistableRingPUF` | `n, k, weights` | n/a | `k`-ring XOR LTF model (`weights` shape `(k, n + 1)`). **No noise or T/V delay model.** |
| `IntegratedOpticalPUF` | `n, m, seed` | n/a | Idealized optical PUF (`n` inputs, `m` pixels). **No noise, T/V, or process model.** |

## PUF Architectures Explained

- **`ArbiterPUF` / `XORArbiterPUF`**: Models $k$ parallel arbiter delay chains (`k=1` for `ArbiterPUF`) using the additive Linear Threshold Function (LTF) representation. Challenges $c \in \{-1, +1\}^n$ are mapped via the Arbiter-Transformation-Function (`transform_atf`), each chain computes a signed delay difference, and the $k$ signs are multiplied (XOR in $\{-1,+1\}$). Use `chain(idx)` to extract a noiseless `LTFArray` snapshot of a single chain.
- **`FeedForwardArbiterPUF` / `XORFeedForwardArbiterPUF`**: Extends the Arbiter PUF with feed-forward loops `ff=[(i, j), ...]`, where an intermediate arbiter after stage $i$ resolves a bit and feeds it into stage $j > i$ (making the total stage count `n + len(ff)`). `XORFeedForwardArbiterPUF` combines $k$ such chains via XOR.
- **`InterposePUF`**: Two-layer defense against ML attacks consisting of an upper `XORArbiterPUF` (`k_up` chains, length `n`) whose 1-bit response is inserted at bit position `interpose_pos` (default `n // 2`) of a lower `XORArbiterPUF` (`k_down` chains, length `n + 1`).
- **`LightweightSecurePUF`, `PermutationPUF`, `RandomTransformationPUF`**: `XORArbiterPUF` variants that apply an input challenge transformation before the arbiter chains — cyclic bit-shifts and pairwise XORs (`LightweightSecurePUF`, even `n` only), fixed derangement permutations (`PermutationPUF`), or independent per-challenge PRNG bit mappings (`RandomTransformationPUF`).
- **`LTFArray` / `SimulationMajorityLTFArray` / `XORPUF`**: Low-level building blocks. `LTFArray` (and its noisy subclass `NoisyLTFArray`) evaluates arbitrary weight/bias arrays with custom `transform` and `combiner` functions. `SimulationMajorityLTFArray` adds `vote_count`-way majority voting per evaluation. `XORPUF` combines an arbitrary list of `Simulation` objects by multiplying their responses.
- **`BistableRingPUF` / `XORBistableRingPUF`**: Simulates bistable ring PUFs via an LTF model (`transform_id` + XOR combiner) from user-supplied `weights`. **Note:** Transient noise (`noisiness`) is **not** modelled for bistable PUFs, and they sit outside the T/V delay model (`sigma_weight=1.0`; `temperature`, `vdd`, and `profile` are accepted only for API compatibility).
- **`IntegratedOpticalPUF`**: Idealized optical scattering model evaluating $|c \cdot A e^{i\phi}|^2$ with random amplitude $A \in [0, 1)$ and phase $\phi \in [0, 2\pi)$. **Note:** It has **no** noise, temperature/voltage scaling, or process-variation model.

## How Delay & PVT Scaling Are Modelled

Delay-based PUFs represent each stage's differential delay as a weight $w_{ij} = D_a - D_b$ (drawn from $\mathcal{N}(0, 1)$, with first weight and bias $\mathcal{N}(0, 0.5^2)$) and compute $\text{sign}(\sum_i w_{ij}\varphi_i(c) + b_j + \text{noise})$.

When a technology `profile` (or `temperature`/`vdd`) is active:

1. **Per-path threshold & temperature spread**: Each path $p \in \{a, b\}$ draws fixed manufacturing offsets $\Delta^p_{ij} \sim \mathcal{N}(0, \text{vth\_sigma}^2)$ and $\kappa^p_{ij} \sim \mathcal{N}(0, \text{kT\_sigma}^2)$ (clipped), giving $V^p_{\text{th},ij}(T) = V_{\text{th0}} + \Delta^p_{ij} - (k_T + \kappa^p_{ij})(T - T_{\text{nom},C})$.
2. **Alpha-Power Law path scaling**: Each path scales relative to nominal $(T_{\text{nom}}, V_{\text{nom}})$ as
   $$S^p_{ij}(T, V) = \left(\frac{T_K}{T_{\text{nom},K}}\right)^m \left(\frac{V}{V_{\text{nom}}}\right) \left(\frac{V_{\text{nom}} - V_{\text{th0}} - \Delta^p_{ij}}{V - V^p_{\text{th},ij}(T)}\right)^\alpha.$$
3. **Differential weight scaling**: Because $(T, V)$ scales path delays $D$ rather than just their difference, each weight scales as
   $$w_{ij}(T, V) = w_{ij}\bar{S}_{ij} + R\,\sigma_w\,(S^a_{ij} - S^b_{ij}), \quad \bar{S}_{ij} = \frac{S^a_{ij} + S^b_{ij}}{2},$$
   where $R = D / \sigma_w$ is derived from Pelgrom mismatch (or `path_delay_ratio` in the profile JSON). At nominal $(T_{\text{nom}}, V_{\text{nom}})$, $S^p_{ij} = 1$ identically. The arbiter bias $b_j$ is kept fixed and **not** scaled.
4. **Noise scaling**: Transient noise has base std $\sigma_{\text{noise}} = \sqrt{n}\cdot \sigma_w \cdot \text{noisiness}$ and scales with mean delay factor as $\sigma_{\text{eff}} = \sigma_{\text{noise}}\,\bar{S}_{\text{mean}}$ (no separate $T/V$ noise physics is modelled).

See `documentation/MODEL.md` in the repository for full derivations and silicon validation results.

## Instantiating Different PUFs

### Delay-Based PUFs

```python
from pypuf.simulation import (
    ArbiterPUF,
    XORArbiterPUF,
    FeedForwardArbiterPUF,
    XORFeedForwardArbiterPUF,
    InterposePUF,
    LightweightSecurePUF,
    PermutationPUF,
    RandomTransformationPUF,
)

# 1. Arbiter PUF (64-bit, noiseless, vanilla pypuf)
apuf = ArbiterPUF(n=64, seed=1)

# 2. 4-XOR Arbiter PUF with 3% measurement noise on 45nm HP at 85 °C, 0.9 V
xpuf = XORArbiterPUF(
    n=64, k=4, seed=1, noisiness=0.03,
    profile="ptm_45nm_hp", temperature=85.0, vdd=0.9,
)

# 3. Feed-Forward Arbiter PUF (two loops: stage 10 -> bit 30, stage 25 -> bit 50)
ff_puf = FeedForwardArbiterPUF(n=64, ff=[(10, 30), (25, 50)], seed=1, noisiness=0.02)

# 4. XOR Feed-Forward Arbiter PUF (shared loops across k=4 chains, or list of k loop lists)
xff_puf = XORFeedForwardArbiterPUF(n=64, k=4, ff=[(10, 30), (25, 50)], seed=1, noisiness=0.02)

# 5. Interpose PUF (1-up, 4-down, default interpose_pos=n//2, default noisiness=0.05)
ipuf = InterposePUF(n=64, k_down=4, k_up=1, seed=1)

# 6. Lightweight Secure, Permutation, and Random-Transformation PUFs
lspuf = LightweightSecurePUF(n=64, k=4, seed=1, noisiness=0.02)
ppuf = PermutationPUF(n=64, k=4, seed=1, noisiness=0.02)
rtpuf = RandomTransformationPUF(n=64, k=4, seed=1, noisiness=0.02)
```

### Bistable Ring & Optical PUFs

```python
import numpy as np
from pypuf.simulation import BistableRingPUF, XORBistableRingPUF, IntegratedOpticalPUF

rng = np.random.default_rng(42)
br_puf = BistableRingPUF(n=64, weights=rng.normal(size=(65,)))
xbr_puf = XORBistableRingPUF(n=64, k=4, weights=rng.normal(size=(4, 65)))

opt_puf = IntegratedOpticalPUF(n=64, m=16, seed=1)
```

*(Note: `BistableRingPUF` and `XORBistableRingPUF` accept `temperature`, `vdd`, `m`, `alpha`, and `profile` for API compatibility, but remain outside the T/V delay model with `sigma_weight=1.0`.)*

## Parameters, Defaults, and Optional Arguments

### Common Architectural & Noise Parameters

- **`n`** (`int`): Challenge length in bits. Challenges are `int8` arrays of shape `(N, n)` with values in `{-1, +1}` (generate with `pypuf.io.random_inputs(n, N, seed)`).
- **`k`** (`int`): Number of parallel PUF chains combined by XOR.
- **`seed`** (`int` or `str`, optional): Seed controlling random stage delay weights and noise PRNGs. Defaults to `'default'` when `None` (so omitting `seed` still produces deterministic weights unless you pass distinct seeds for distinct PUF instances).
- **`noisiness`** (`float`, default `0`, or `0.05` for `InterposePUF`): Relative transient noise level. Converted internally to $\\sigma_{\\text{noise}} = \\sqrt{n}\\cdot \\sigma_w \\cdot \\text{noisiness}$. With a technology profile, effective noise scales with the mean path delay factor $\\bar{S}(T, V)$.
- **`transform`** (`Callable` or `str`, optional, on `ArbiterPUF`/`XORArbiterPUF`): Challenge transformation function (defaults to `transform_atf`).

### Process, Temperature, and Voltage (PVT) Parameters

All delay PUFs accept these optional PVT arguments (all default to `None`):

- **`profile`** (`str | Path | TechProfile | None`): Technology node preset name (see `list_tech_profiles()`), path to a JSON profile, or `TechProfile` object.
- **`temperature`** (`float | None`): Operating temperature in °C.
- **`vdd`** (`float | None`): Supply voltage in Volts.
- **`m`** (`float | None`): Override for the profile's temperature mobility exponent $m$.
- **`alpha`** (`float | None`): Override for the profile's velocity saturation index $\\alpha$.

**How environment resolution works:**

1. **Vanilla `pypuf` mode** (`profile=None, temperature=None, vdd=None, m=None, alpha=None`):
   No PVT scaling or threshold mismatch is applied — identical to upstream `pypuf`.
2. **Profile given, `temperature`/`vdd` omitted**:
   Uses the profile's nominal operating point (`profile.T_nom_C`, `profile.V_nom`).
3. **`temperature` or `vdd` given with `profile=None`**:
   Automatically loads `DEFAULT_PROFILE` (`"ptm_45nm_hp"`) and fills any omitted `temperature` or `vdd` with that profile's nominal value.

## Evaluating Challenges & Sweeping `(T, V)` Corners

- **`puf.eval(challenges)`**: Returns binary responses in `{-1, +1}` of shape `(N,)` (or `(N, m)` for `IntegratedOpticalPUF`) at the PUF's configured environment.
- **`puf.r_eval(r, challenges, temperature=..., vdd=..., profile=...)`**: Temporarily evaluates the **same physical PUF instance** `r` times (same weights and per-path $\Delta V_{\text{th}}$ mismatch) at a new `temperature` (°C), `vdd` (V), and/or `profile`, returning shape `(N, response_length, r)`, then restores the original environment.

```python
from pypuf.io import random_inputs
from pypuf.simulation import ArbiterPUF, list_tech_profiles

print(list_tech_profiles())  # available built-in technology presets

puf = ArbiterPUF(n=64, seed=7, noisiness=0.03, profile="ptm_45nm_hp")
c = random_inputs(n=64, N=500, seed=10)

r_nom = puf.eval(c)                                     # single read at nominal (25 °C, 1.0 V)
r_hot = puf.r_eval(5, c, temperature=85.0, vdd=0.9)     # 5 reads of the same chip at 85 °C, 0.9 V
```
"""

from .base import Simulation, LTFArray, XORPUF

from .bistable import XORBistableRingPUF, BistableRingPUF

from .delay import (
    XORArbiterPUF,
    XORFeedForwardArbiterPUF,
    ArbiterPUF,
    LightweightSecurePUF,
    RandomTransformationPUF,
    PermutationPUF,
    InterposePUF,
    FeedForwardArbiterPUF,
)

from .optical import IntegratedOpticalPUF

from .tech_profile import (
    DEFAULT_PROFILE,
    ResolvedEnvironment,
    TechProfile,
    list_tech_profiles,
    load_tech_profile,
    resolve_environment,
)

__all__ = [
    "Simulation",
    "LTFArray",
    "XORPUF",
    "XORBistableRingPUF",
    "BistableRingPUF",
    "XORArbiterPUF",
    "XORFeedForwardArbiterPUF",
    "ArbiterPUF",
    "LightweightSecurePUF",
    "RandomTransformationPUF",
    "PermutationPUF",
    "InterposePUF",
    "FeedForwardArbiterPUF",
    "IntegratedOpticalPUF",
    "DEFAULT_PROFILE",
    "ResolvedEnvironment",
    "TechProfile",
    "list_tech_profiles",
    "load_tech_profile",
    "resolve_environment",
]
