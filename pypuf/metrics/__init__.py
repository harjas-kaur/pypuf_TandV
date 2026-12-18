"""
# PUF Metrics & Silicon-Style Reliability Guide

This module provides standard PUF quality metrics (reliability, uniqueness,
bias, correlation, accuracy/similarity, and Fourier analysis) as well as
silicon-style Global Reliability Rate (GRR) evaluation across $(T, V_{\\text{DD}})$
corners.

## Silicon-Style GRR vs. Local Reliability Rate (LRR)

- **GRR (`nominal_reference` + `reliability_at_point`)**: Compares one noisy
  read at `(T, vdd)` against a majority-voted noisy reference measured at
  nominal `(T_nom, V_nom)` using an independent noise stream (default `votes=11`).
- **LRR (`reliability`)**: Measures repeatability across `repetitions` noisy
  evaluations at the *same* operating point.

```python
import pypuf.io
import pypuf.metrics
import pypuf.simulation

puf = pypuf.simulation.ArbiterPUF(n=64, seed=1, noisiness=0.03, profile="ptm_45nm_hp")
challenges = pypuf.io.random_inputs(n=64, N=1000, seed=2)

# Build 11-vote nominal reference (uses its own independent noise seed)
ref = pypuf.metrics.nominal_reference(puf, N=1000, seed=2, votes=11)

# Evaluate GRR (%) at nominal and at a stressed corner
grr_nom = pypuf.metrics.reliability_at_point(puf, challenges, ref)
grr_hot = pypuf.metrics.reliability_at_point(puf, challenges, ref, T=85.0, vdd=0.9)

# Standard pypuf metrics
lrr = pypuf.metrics.reliability(puf, challenges, repetitions=5).mean()
u = pypuf.metrics.uniqueness(
    [pypuf.simulation.ArbiterPUF(n=64, seed=s) for s in range(5)],
    seed=3, N=500,
)
b = pypuf.metrics.bias(puf, seed=4, N=1000)
```
"""

from .common import (
    reliability_data,
    reliability,
    uniqueness_data,
    uniqueness,
    similarity_data,
    accuracy,
    similarity,
    bias,
    bias_data,
    correlation,
    correlation_data,
    reliability_at_point,
    nominal_reference,
)
from .fourier import total_influence, noise_sensitivity, influence

__all__ = [
    "reliability_data",
    "reliability",
    "uniqueness_data",
    "uniqueness",
    "similarity_data",
    "accuracy",
    "similarity",
    "bias",
    "bias_data",
    "correlation",
    "correlation_data",
    "reliability_at_point",
    "nominal_reference",
    "total_influence",
    "noise_sensitivity",
    "influence",
]
