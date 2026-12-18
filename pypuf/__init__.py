"""
# pypuf-tandv

Process-, temperature-, and voltage-aware Physically Unclonable Function (PUF)
simulator extending [pypuf](https://github.com/nils-wisiol/pypuf).

## What It Is Used For

- **PUF Architecture Simulation:** Delay-based PUFs (`ArbiterPUF`,
  `XORArbiterPUF`, `FeedForwardArbiterPUF`, `XORFeedForwardArbiterPUF`,
  `InterposePUF`, `LightweightSecurePUF`, `PermutationPUF`,
  `RandomTransformationPUF`), `BistableRingPUF` / `XORBistableRingPUF`, and
  `IntegratedOpticalPUF`.
- **PVT & Process Variation Modeling:** Evaluate how temperature ($T$), supply
  voltage ($V_{\\text{DD}}$), and per-path threshold mismatch ($\\Delta V_{\\text{th}}$)
  affect reliability across calibrated CMOS/FinFET technology nodes.
- **Reliability & Statistical Metrics:** Silicon-style Global Reliability Rate
  (`pypuf.metrics.nominal_reference` + `pypuf.metrics.reliability_at_point`),
  Local Reliability Rate (`pypuf.metrics.reliability`), `uniqueness`, `bias`,
  and Fourier influence/noise sensitivity.
- **Cryptanalysis / ML Modeling Attacks:** `pypuf.attack.LRAttack2021`,
  `pypuf.attack.MLPAttack2021`, `pypuf.attack.LMNAttack`, and
  `pypuf.attack.LeastSquaresRegression`.

## Installation

```bash
pip install pypuf-tandv          # core simulator + metrics
pip install pypuf-tandv[ml]      # + TensorFlow for LRAttack2021 / MLPAttack2021
pip install pypuf-tandv[plot]    # + matplotlib
```

## Quick Start

```python
import pypuf.simulation
import pypuf.io
import pypuf.metrics

# 1. Create a 64-bit Arbiter PUF on 45nm HP at 85 °C, 0.9 V
puf = pypuf.simulation.ArbiterPUF(
    n=64,
    seed=1,
    noisiness=0.03,
    profile="ptm_45nm_hp",
    temperature=85.0,
    vdd=0.9,
)

# 2. Generate random challenges in {-1, +1}^n and evaluate
challenges = pypuf.io.random_inputs(n=64, N=1000, seed=2)
responses = puf.eval(challenges)

# 3. Sweep another operating point on the same physical PUF instance (5 repetitions)
responses_hot = puf.r_eval(5, challenges, temperature=110.0, vdd=0.85)

# 4. Measure silicon-style GRR against an 11-vote noisy nominal reference
ref = pypuf.metrics.nominal_reference(puf, N=1000, seed=2, votes=11)
grr_pct = pypuf.metrics.reliability_at_point(puf, challenges, ref, T=85.0, vdd=0.9)
```

See `pypuf.simulation`, `pypuf.metrics`, `pypuf.attack`, and `pypuf.io` for
detailed guides and parameter references.
"""

__version__ = "0.1.0"
