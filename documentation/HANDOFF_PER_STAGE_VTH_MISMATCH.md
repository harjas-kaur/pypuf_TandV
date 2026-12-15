> Superseded by [MODEL.md](MODEL.md) for current model behavior.

# Handoff: Per-Stage $V_{\text{th},i}$ Mismatch & Vectorized $S_i(T, V_{\text{DD}})$ Scaling

> **API update:** Use `profile`, `temperature`, and `vdd`; hold the other
> coordinate at its nominal value for one-axis analysis. Older API notes below
> are superseded; see `MIGRATION.md`.

> **Current API:** `vth_sigma` is supplied only by the `TechProfile`; there
> are no per-instance constructor arguments for it.

**Date**: 2026-12-11  
**Repo**: `/home/Harjas/pypuf_TandV`  
**Python env**: `/home/Harjas/pypuf_TandV/.venv/bin/python` (`numpy 2.5.5`, `scipy 1.18.1`, `matplotlib 3.11.2`)

---

## 1. Why This Is Needed (Current Limitation)

Currently, `LTFArray.ltf_eval()` (`pypuf/simulation/base.py:660–720`) computes **one global scalar** `scaling_factor` $S(T, V_{\text{DD}})$ and multiplies every stage weight uniformly:

```python
weights = self.weight_array[:, :-1]          # shape (k, n)
scaled_weights = weights * scaling_factor    # scalar broadcast
```

Because every stage scales by the exact same scalar $S$:
1. **Path delay ratios cancel out**: $\text{sgn}(S \langle W, \Phi(c) \rangle + b)$ only differs from $\text{sgn}(\langle W, \Phi(c) \rangle + b)$ via the unscaled bias $b = \text{weight\_array}[:, -1]$.
2. **`ArbiterPUF` with small random bias** (e.g., `seed=1`, `bias = +0.0053`) stays flat at `GRR = 1.0` when `noisiness = 0.0`.
3. **`FeedForwardArbiterPUF` and `XORFeedForwardArbiterPUF`** pass `bias=None` (`0.0`) to their internal section `NoisyLTFArray`s, so they **never** flip when `noisiness = 0.0` regardless of `seed` or PTM node.
4. **In real silicon**, each arbiter stage $(l, i)$ has independent threshold-voltage mismatch $\Delta V_{\text{th}, l, i}$, causing different stages to scale at slightly different rates $S_{l, i}(T, V_{\text{DD}})$ and producing real delay crossovers even when global bias is zero.

*(Note: A complementary future step is making `sigma_noise` in `NoisyLTFArray` depend on $(T, V_{\text{DD}})$ so high temperature degrades LRR instead of improving SNR; this handoff focuses specifically on per-stage $V_{\text{th},i}$ mismatch.)*

---

## 2. Target Architecture & Implementation Plan

### 2.1 Per-Stage Threshold Mismatch ($\Delta V_{\text{th}, l, i}$)
- Introduce a per-stage threshold-voltage mismatch parameter (e.g., `vth_sigma: float = 0.0` or `Optional[float] = None`, plus optional `vth_delta: Optional[np.ndarray] = None` of shape `(k, n)`).
- When `vth_sigma > 0` (in PDK / `TechProfile` mode), draw $\Delta V_{\text{th}} \sim \mathcal{N}(0, \sigma_{\Delta V_{\text{th}}}^2)$ of shape `(k, n)` **once at construction time** using a dedicated PRNG seeded deterministically from `seed` (separate from weight/noise PRNGs so existing weight draws are preserved).
- **Normalization at nominal**: At $(T_{\text{nom}, C}, V_{\text{nom}})$, each stage's scaling factor is normalized by its own nominal overdrive:
  $$V_{\text{th}, l, i}(T) = (V_{\text{th0}} + \Delta V_{\text{th}, l, i}) - k_T (T - T_{\text{nom}, C})$$
  $$S_{l, i}(T, V_{\text{DD}}) = \left(\frac{T_K}{T_{K, \text{nom}}}\right)^m \cdot \left(\frac{V_{\text{DD}}}{V_{\text{nom}}}\right) \cdot \left(\frac{V_{\text{nom}} - (V_{\text{th0}} + \Delta V_{\text{th}, l, i})}{V_{\text{DD}} - V_{\text{th}, l, i}(T)}\right)^\alpha$$
  This guarantees **$S_{l, i}(T_{\text{nom}, C}, V_{\text{nom}}) \equiv 1.0$ for every stage $(l, i)$**, preserving `GRR == 1.0` at the nominal operating point when `noisiness = 0.0`.

### 2.2 Super-Threshold Safety Guard
- With $\Delta V_{\text{th}, l, i} \neq 0$, a large positive draw could push $V_{\text{th}, l, i}(T) \ge V_{\text{DD}}$ near `vdd_min` (especially at scaled nodes like `ptm_16nm_hp` where `vdd_min = 0.56V` and `V_th0 = 0.263V`).
- Either:
  1. Truncate/clip $\Delta V_{\text{th}, l, i}$ to e.g. $\pm 3\sigma_{\Delta V_{\text{th}}}$ (and validate $V_{\text{DD}} - V_{\text{th}, l, i}(T) > \epsilon$ at `vdd_min` / `T_min_C`), or
  2. Enforce super-threshold in `TechProfile.scaling_factor()` when `vth_delta` is passed.

### 2.3 Files to Update
1. **`pypuf/simulation/tech_profile.py`**:
   - Update `TechProfile.scaling_factor(temperature, vdd, *, vth_delta=None)` to accept `vth_delta: Optional[np.ndarray] = None` (shape `(k, n)`).
   - When `vth_delta is not None` and `model_variant == "alpha_power_vth"`, compute the vectorized `(k, n)` array $S_{l, i}(T, V_{\text{DD}})$ using NumPy broadcasting.
   - *(Optional)* Add a calibrated/default `vth_sigma` field or helper (e.g., Pelgrom-style scaling across nodes, or a small default like `0.015–0.030 V` when enabled).
2. **`pypuf/simulation/base.py`**:
   - `_resolve_env_config(...)`: resolve/pass `vth_sigma` (keep `0.0` in vanilla mode and when `profile is None` unless explicitly set).
   - `LTFArray.__init__`: store `self.vth_sigma` and `self.vth_delta` (shape `(k, n)` or `None`).
   - `LTFArray.ltf_eval()` (lines 681–711): pass `vth_delta=self.vth_delta` into `prof.scaling_factor(...)`. Note that `scaled_weights = weights * scaling_factor` (line 710) and `einsum('ji,...ji->...j', scaled_weights, sub_challenges, optimize=True)` (line 713) **already support `(k, n)` arrays** without any shape changes!
   - `Simulation._temporary_env()` / `_env_targets()`: ensure `vth_delta` stays fixed across temporary $(T, V_{\text{DD}})$ overrides (it is a static manufacturing mismatch, not re-drawn per temperature!).
3. **`pypuf/simulation/delay.py`**:
   - Forward `vth_sigma` across all 8 Arbiter-family PUFs:
     - Direct `NoisyLTFArray` subclasses: `ArbiterPUF`, `XORArbiterPUF` (and `XORArbiterPUF.chain(idx)` slicing `vth_delta[idx:idx+1, :]`), `LightweightSecurePUF`, `RandomTransformationPUF`, `PermutationPUF`.
     - Composite PUFs:
       - `FeedForwardArbiterPUF`: pass each section's `(1, section_len)` slice of `vth_delta` into the temporary `NoisyLTFArray` inside `val()`.
       - `XORFeedForwardArbiterPUF`: pass `vth_sigma` (and distinct per-chain seeds) to each child `FeedForwardArbiterPUF`.
       - `InterposePUF`: pass `vth_sigma` to `self.up` and `self.down`.
4. **`pypuf/simulation/bistable.py`**:
   - `BistableRingPUF` and `XORBistableRingPUF`: support `vth_sigma` / `vth_delta` on `weights[:, :-1]` in the same way.

---

## 3. Backward Compatibility & Invariants
- **Vanilla mode** (`profile=None, temperature=None, vdd=None`) and `vth_sigma=0.0`: `vth_delta` is `None`, `scaling_factor` remains scalar `1.0`, bit-for-bit identical to current `pypuf_TandV`.
- **Nominal point invariant**: `S_{l,i}(T_nom, V_nom) == 1.0` for all `(l, i)`, so `GRR(T_nom, V_nom) == 1.0` when `noisiness == 0.0`.
- **Static manufacturing mismatch**: `vth_delta` must be drawn once per PUF instance and **never** re-drawn inside `eval()`, `r_eval()`, or `_temporary_env()`.

---

## 4. Verification Checklist
1. Run existing unit tests:
   ```bash
   /home/Harjas/pypuf_TandV/.venv/bin/python -m pytest test/
   ```
2. Verify deterministic GRR V-shape (`noisiness=0.0`) on previously flat architectures:
   - `ArbiterPUF(n=64, seed=1, noisiness=0.0, profile="ptm_65nm_lp", vth_sigma=...)`
   - `FeedForwardArbiterPUF(n=64, ff=[(2,5),(4,7)], seed=1, noisiness=0.0, profile="ptm_65nm_lp", vth_sigma=...)`
   - `XORFeedForwardArbiterPUF(...)`
   - Confirm `GRR == 1.0` at `(25.0, 1.1)` and `GRR < 1.0` on both sides (`T < 25`, `T > 25`, `V < 1.1`, `V > 1.1`).
3. Re-run grid plots & benchmark:
   - `tools/plot_all_pufs_all_nodes_grid.py`
   - `tools/run_isvlsi_comparison.py` (confirm `(k, n)` `scaling_factor` adds negligible overhead to `eval(N=100,000)`).
