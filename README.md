# pypuf_TandV

pypuf_TandV extends [pypuf](https://github.com/nils-wisiol/pypuf) — the toolbox for
simulation, testing, and attacking Physically Unclonable Functions (PUFs) — with a
**physics-informed environmental modeling layer** based on the Alpha-Power Law
(APL) MOSFET delay model. It enables large-scale, pre-silicon evaluation of how
temperature and supply-voltage variation affect the reliability, uniqueness, and
machine-learning modeling resistance of delay-based PUF architectures — without
requiring transistor-level SPICE simulation for every operating point.

This repository provides the environmental delay model and its integration into
pypuf's evaluation pipeline. The ISVLSI 2026 paper code is available in the
separate [pypuf-temp v2.0.0 release](https://github.com/harjas-kaur/pypuf-temp/tree/v2.0.0).

This repository accompanies the paper *"Physics-Informed Environmental Modeling of
PUF Architectures Using the PyPUF Framework,"* accepted as a short paper at
**IEEE ISVLSI 2026**.

## Motivation

PUFs derive device-unique cryptographic keys from intrinsic manufacturing
variation, but delay-based PUF responses are sensitive to temperature and
supply-voltage drift, which shifts internal delay margins and increases bit error
rates. Existing high-level simulators like pypuf model delay using an abstract
Linear Threshold Function (LTF) and do not capture physical temperature/voltage
dependence, while transistor-level (SPICE) simulation that does capture it is too
expensive to run at scale. pypuf_TandV closes this gap by injecting a physically
derived delay-scaling factor directly into pypuf's LTF evaluation pipeline,
enabling large-CRP-count environmental sweeps that would be impractical with
SPICE alone.

## Approach

The propagation delay dependence on temperature and supply voltage is modeled
using a relation derived from the Alpha-Power Law MOSFET model:

```
t_d ∝ (T^m / V_dd) · (V_dd − V_th)^(−α)
```

where `T` is absolute temperature, `V_dd` is supply voltage, `V_th` is threshold
voltage, `m` is the temperature mobility exponent, and `α` is the velocity
saturation index. From this, a dimensionless **delay-scaling factor** `S(T, V)` is
computed relative to nominal operating conditions and applied dynamically to the
LTF delay weights during each response computation — propagating environmental
effects through hierarchical PUF architectures while remaining compatible with
pypuf's existing metrics and ML-attack modules.

A `PhysicalFactors` module computes the scaling factor from temperature, supply
voltage, and technology parameters; this factor is applied inside a
`NoisyLTFArray`-compatible evaluation step, so any LTF-based PUF architecture
already supported by pypuf can be evaluated environmentally without changes to
the surrounding simulation pipeline.

## Reliability Metrics

Two complementary reliability definitions are implemented to separate systematic
environmental drift from intrinsic stochastic noise:

- **Local Reference Reliability (LRR):** compares responses to a reference
  measured at the *same* operating point — captures intrinsic noise only.
- **Global Reference Reliability (GRR):** compares responses to a reference
  measured once at the technology profile's nominal conditions and re-evaluated across the
  full sweep — captures the combined effect of environmental drift and
  stochastic variability.

For GRR, generate the nominal enrolment reference with `nominal_reference` and
compare an operating point with `reliability_at_point`; default 11 noisy reads
provide a majority-voted nominal reference.

## Key Results

- **Setup:** `n = 64` challenge bits, 100,000 CRPs, evaluated across Arbiter,
  XOR Arbiter, Feed-Forward Arbiter, XOR Feed-Forward Arbiter, Permutation,
  Interpose, and Lightweight Secure PUF architectures. The implicit node is
  `ptm_45nm_hp` (0–140°C, 0.8–1.2V); `m`, `alpha`, and all other model
  parameters are loaded from the selected profile JSON.
- **Structural metrics** (bias/uniformity, uniqueness, similarity) stay close to
  their theoretical 50% ideal across the full environmental range (deviations
  under 0.15%), regardless of architecture.
- **Reliability** peaks near the nominal operating point and degrades as
  conditions move away from it. **Voltage variation causes larger reliability
  degradation than temperature variation** across every architecture tested.
- The **Feed-Forward Arbiter PUF** is the most environmentally robust
  architecture; the **Interpose PUF** is the most sensitive, since delay
  perturbations propagate through its sequential PUF stages.
- **ML modeling attacks** (Least Squares, LMN, Logistic Regression, MLP) were
  trained at profile nominal conditions and evaluated across the full
  environmental sweep without retraining. The MLP attack was most effective
  (0.84 nominal accuracy) and was used for cross-environment analysis.
  Modeling accuracy is strongly dependent on operating conditions — lowest at
  high supply voltage and low temperature — but only weakly dependent on the
  delay-model parameters `m` and `α` themselves, indicating attack success is
  driven primarily by architectural structure rather than delay-model choice.

## Getting Started

This project builds on pypuf's simulation API. If you're new to pypuf itself,
start with the
[pypuf hello world](https://pypuf.readthedocs.io/en/latest/#getting-started) in
the [pypuf documentation](https://pypuf.readthedocs.org/).

### Installation

```bash
# Core simulation & metrics (Python >= 3.9)
pip install -e .

# With TensorFlow-based ML attacks (LRAttack2021, MLPAttack2021; Python 3.9–3.12)
pip install -e ".[ml]"

# With plotting or development tools
pip install -e ".[plot,dev]"
```

### Quick Example

```python
from pypuf.io import random_inputs
from pypuf.metrics import nominal_reference, reliability_at_point
from pypuf.simulation import ArbiterPUF, load_tech_profile

# Instantiate a process-aware Arbiter PUF at nominal conditions
profile = load_tech_profile("ptm_45nm_hp")
puf = ArbiterPUF(n=64, seed=1, noisiness=0.02, profile=profile)

# Build a 11-read majority-voted nominal reference (Lee et al., 2004)
ref = nominal_reference(puf, N=1000, seed=42, votes=11)

# Evaluate GRR at a shifted (T, V) corner using temporary environment override
with puf._temporary_env(temperature=85.0, vdd=0.9):
    grr = float(reliability_at_point(puf, ref)[0])
print(f"GRR at (85°C, 0.9V): {grr * 100:.2f}%")
```

`eval(challenges)` uses the environment configured on the PUF instance and
accepts no environment overrides. Use `puf.r_eval(..., temperature=..., vdd=...)`
or `with puf._temporary_env(temperature=..., vdd=...):` for temporary overrides
that are restored after evaluation.

## Technology Profiles

Bundled PTM profiles record effective Eq. (2) parameters (`V_th0`, `k_T`,
`m`, and `alpha`), the fitted `fit_window_v`, window and dense-grid errors,
`bounds_hit`, `kT_source`, usability metadata, and the `vth_sigma`
mismatch calibration. `V_th0` is delay-fit
effective threshold; `V_th0_dc` separately records the constant-current
reference. These are topology-specific fits to a generic FO4 inverter-chain
proxy, not standard-cell timing models.

For profiles with a fit window, voltages within 5% of `V_nom` below its lower
edge or 10% above its upper edge emit `UserWarning`; farther excursions raise
`ValueError`. Temperature limits and positive-overdrive checks also apply.
Profiles marked `usable=false` are rejected by `load_tech_profile` unless
`allow_unusable=True` is explicitly supplied. Profiles without `fit_window_v`
use their `vdd_min`/`vdd_max` bounds.

```python
from pypuf.simulation import ArbiterPUF, load_tech_profile

profile = load_tech_profile("ptm_65nm_lp")
puf = ArbiterPUF(n=64, seed=1, noisiness=0.02, profile=profile)
```

For model equations and custom PDK extraction, see
[the model documentation](documentation/MODEL.md) and
[PTM extraction and custom PDK use](documentation/PTM_EXTRACTION_METHODOLOGY.md#9-using-your-own-pdk).

## Repository Structure

- `pypuf/simulation/tech_profile.py` — `TechProfile` Alpha-Power Law parameters, per-device mismatch, and `load_tech_profile` / `resolve_environment`
- `pypuf/simulation/base.py` — environment-aware `LTFArray` / `NoisyLTFArray` per-path delay scaling (`w' = w*S_bar + R*sigma_weight*(S_a - S_b)`)
- `pypuf/simulation/delay.py` — delay-based PUF architectures (`ArbiterPUF`, `XORArbiterPUF`, etc.) accepting `profile`, `temperature`, `vdd`, `m`, and `alpha`
- `pypuf/metrics/common.py` — `nominal_reference` and `reliability_at_point` silicon-style reliability metrics
- `pypuf/attack/` — built-in modeling attacks (`LRAttack2021`, `MLPAttack2021`, `LMNAttack`, `LeastSquaresRegression`)
- `test/simulation/` — unit tests for simulation, profiles, mismatch, noise scaling, and environmental modeling

## Paper

> H. Kaur, D. M. Das, and N. Goel, "Physics-Informed Environmental Modeling of
> PUF Architectures Using the PyPUF Framework," accepted at *IEEE International
> Symposium on VLSI (ISVLSI) 2026* (short paper).

[[ Add DOI / IEEE Xplore link once available. ]]

If this work is useful to you, please cite it as:

```bibtex
@inproceedings{kaur2026pypuftandv,
  author    = {Kaur, Harjas and Das, Devarshi Mrinal and Goel, Neeraj},
  title     = {Physics-Informed Environmental Modeling of {PUF} Architectures Using the {PyPUF} Framework},
  booktitle = {IEEE International Symposium on VLSI (ISVLSI)},
  year      = {2026},
  note      = {Short paper}
}
```

## Relationship to pypuf

pypuf_TandV is built on top of, and depends on, the original
[pypuf](https://github.com/nils-wisiol/pypuf) toolbox. If you use this
repository, please also cite pypuf itself:

> Nils Wisiol, Christoph Gräbnitz, Christopher Mühl, Benjamin Zengin, Tudor
> Soroceanu, Niklas Pirnay, Khalid T. Mursi, & Adomas Baliuka. pypuf:
> Cryptanalysis of Physically Unclonable Functions (Version 2, June 2021).
> Zenodo. https://doi.org/10.5281/zenodo.3901410

```bibtex
@software{pypuf,
  author       = {Nils Wisiol and
                  Christoph Gräbnitz and
                  Christopher Mühl and
                  Benjamin Zengin and
                  Tudor Soroceanu and
                  Niklas Pirnay and
                  Khalid T. Mursi and
                  Adomas Baliuka},
  title        = {{pypuf: Cryptanalysis of Physically Unclonable
                   Functions}},
  year         = 2021,
  publisher    = {Zenodo},
  version      = {v2},
  doi          = {10.5281/zenodo.3901410},
  url          = {https://doi.org/10.5281/zenodo.3901410}
}
```

## Related pypuf Studies

pypuf has been used across a number of PUF-related research projects. A
selection, in reverse chronological order:

* 2021, Wisiol: [Towards Attack Resilient Arbiter PUF-Based Strong PUFs](https://eprint.iacr.org/2021/1004)
* 2021, Wisiol et al.: [Neural-Network-Based Modeling Attacks on XOR Arbiter PUFs Revisited](https://eprint.iacr.org/2021/555)
* 2020, Wisiol et al.: [Splitting the Interpose PUF: A Novel Modeling Attack Strategy](https://eprint.iacr.org/2019/1473)
* 2020, Wisiol et al.: [Short Paper: XOR Arbiter PUFs have Systematic Response Bias](https://eprint.iacr.org/2019/1091)
* 2019, Wisiol et al.: [Breaking the Lightweight Secure PUF](https://eprint.iacr.org/2019/799)
* 2019, Wisiol et al.: [Why Attackers Lose: Design and Security Analysis of Arbitrarily Large XOR Arbiter PUFs](https://doi.org/10.1007/s13389-019-00204-8)

See the full list, and the original pypuf toolbox, at
[nils-wisiol/pypuf](https://github.com/nils-wisiol/pypuf).

## Contact

Harjas Kaur — [harjaskaurbassi@gmail.com](mailto:harjaskaurbassi@gmail.com)
[GitHub](https://github.com/harjas-kaur) ·
[LinkedIn](https://www.linkedin.com/in/harjas-kaur-bassi/)

