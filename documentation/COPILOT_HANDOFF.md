> Superseded by [MODEL.md](MODEL.md) for current model behavior.

# Copilot CLI Handoff: Process-Aware Physics Pipeline (`pypuf_TandV`)

> **API update:** Environmental scaling now uses the configured `profile`,
> `temperature`, and `vdd`; use the profile's nominal coordinate for a one-axis
> analysis. Older API notes below are superseded; see `MIGRATION.md`.

**Date**: 2026-12-11  
**Primary Repo**: `/home/Harjas/pypuf_TandV` (fork of `nils-wisiol/pypuf` v3.2.1, GPL-3.0)  
**Python Environment**: `/home/Harjas/pypuf_TandV/.venv/bin/python` (Python 3.14.4, `pytest`, `numpy`, `scipy`, `matplotlib`, `more-itertools`; no `tensorflow`)  
**Legacy Reference Repo**: `/home/Harjas/pypuf-temp`  
**Verified Test Baseline**: `cd /home/Harjas/pypuf_TandV && /home/Harjas/pypuf_TandV/.venv/bin/python -m pytest -v` → **139 passed, 3 pre-existing high-RMSE warnings, 0 failed**

---

## 1. Completed Work (Current State)

1. **Process-Aware ISVLSI Eq. (2) Scaling**:
   - `pypuf/simulation/tech_profile.py`: `TechProfile` dataclass + `load_tech_profile()` loading 26 bundled profiles from `pypuf/simulation/tech_profiles/presets.json`:
     - `isvlsi2026` (`model_variant="legacy_ratio"`, `vth_sigma=0.0`)
     - 18 planar ASU PTM nodes (`180nm`–`16nm` bulk/HP/LP/MGK)
     - 7 FinFET ASU `PTM-MG` nodes (`20nm`, `16nm`, `14nm`, `10nm`, `7nm` HP; `10nm`, `7nm` LSTP) extracted via `ngspice-45.2` + `local_assets/osdi/bsimcmg.osdi`.
   - `pypuf/simulation/base.py`, `delay.py`, `bistable.py`: Environment-aware `Simulation._temporary_env()`, `Simulation.r_eval()`, and `XORBistableRingPUF(LTFArray)` / `BistableRingPUF` support.
   - `.gitignore` keeps only core engine files (`pypuf/simulation/*`, `setup.py`, `presets.json`, core tests) tracked; `tools/`, `local_assets/`, `docs/plots/`, etc. are gitignored.

2. **Pelgrom Per-Stage $\Delta V_{\text{th}, l, i}$ Mismatch (Zero New Public PUF Parameters)**:
   - Design spec: `documentation/PELGROM_VTH_MISMATCH_APPROACH.md` and `documentation/HANDOFF_PER_STAGE_VTH_MISMATCH.md`.
   - `tools/calibrate_pelgrom_vth_sigma.py` populated `vth_sigma` (in Volts) for all 26 entries in `presets.json` from `local_assets/ptm_cards/`.
   - `TechProfile.vth_headroom(min_overdrive=0.02)` + vectorized `TechProfile.scaling_factor(..., vth_delta=...)` compute per-stage $S_{l,i}(T, V_{\text{DD}})$ with $S_{l,i}(T_{\text{nom}}, V_{\text{nom}}) \equiv 1.0$.
   - `LTFArray.__init__` draws static `_vth_delta` once at construction time (bounded to $\pm \min(3\sigma, \text{headroom})$), passes it to `scaling_factor()` in `ltf_eval()`, and preserves it across `_temporary_env()` / `r_eval()`.
   - `XORArbiterPUF.chain(idx)` and `FeedForwardArbiterPUF.val()` slice `_vth_delta` internally without re-drawing.
   - Verified by `test/simulation/test_per_stage_vth.py`, `tools/run_isvlsi_comparison.py` (`ISVLSI_COMPARISON_REPORT.md`), and regenerated 2×5 reliability grid plots (`docs/plots/finfet_isvlsi_*.png` and `docs/plots/all_pufs_all_nodes_*.png`).

---

## 2. Current Noise Behavior and Open Work

- `NoisyLTFArray` already scales `sigma_noise` with `(T, Vdd)` for
  `alpha_power_vth` profiles.
- `isvlsi2026` (`legacy_ratio`) and vanilla (`profile=None`) retain static
  `sigma_noise`.
- Other Stage 1 open items and required decisions are tracked in
  `/home/Harjas/stage1/REPORT.md`.

1. **Arbiter Metastability Window ($t_{\text{meta}}$)**:
   - `eval()` uses ideal zero-width `sign(Δt)` with no $(T, V_{\text{DD}})$-dependent setup/hold metastability window ($|\Delta t| \lesssim t_{\text{meta}}$).
2. **Bias Term (`weight_array[:, -1]`) & FeedForward Bias**:
   - Bias remains unscaled, and `FeedForwardArbiterPUF.val()` omits the bias column (`0.0`).
3. **Bistable Ring PUF Noise (`BistableRingPUF`, `XORBistableRingPUF`, `pypuf/simulation/bistable.py`)**:
   - Subclass `LTFArray` directly with no `noisiness`/`sigma_noise`, so `LRR == 1.0` everywhere.
4. **Stage-to-Stage Nonlinearity (Slew & Load NLDM)**:
   - `ltf_eval()` is purely linear-additive $\sum S_{l,i} W_{l,i} \Phi_i(c)$ with no slew/load propagation.
5. **Spatial Correlation & Aging (BTI/HCI)**:
   - `normal_weights` and `_vth_delta` are i.i.d. across stages (no 2D spatial correlation), and $\Delta V_{\text{th}}$ has no time/stress-dependent BTI/HCI drift.

---

## 3. Immediate Next Goal for Copilot

1. **Subsequent Tiers**:
   - Arbiter metastability window $t_{\text{meta}}(T, V_{\text{DD}})$.
   - Optional `noisiness` / thermal noise for `BistableRingPUF` / `XORBistableRingPUF`.
   - BTI/HCI aging drift $\Delta V_{\text{th}}(t, T, V_{\text{DD}})$ and slew/load nonlinearity (L2–L4).
   - Regenerate reliability plots (`tools/plot_finfet_and_isvlsi_grid.py`, `tools/plot_all_pufs_all_nodes_grid.py`) and run `pytest -v` after each increment.
