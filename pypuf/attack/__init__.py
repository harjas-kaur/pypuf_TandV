"""
# PUF Modeling & Cryptanalysis Attacks

This module implements machine-learning and Fourier modeling attacks against
simulated or hardware PUFs using `pypuf.io.ChallengeResponseSet`.

- **`LRAttack2021`**: Logistic Regression attack (requires `pypuf-tandv[ml]`).
- **`MLPAttack2021`**: Multi-Layer Perceptron attack for XOR / Interpose PUFs
  (requires `pypuf-tandv[ml]`).
- **`LMNAttack`**: Low-degree Fourier / LMN attack (no TensorFlow required).
- **`LeastSquaresRegression`**: Linear least-squares baseline (no TensorFlow required).

## Quick Example

```python
import pypuf.attack
import pypuf.io
import pypuf.metrics
import pypuf.simulation

puf = pypuf.simulation.ArbiterPUF(
    n=64, seed=1, noisiness=0.02, profile="ptm_45nm_hp", temperature=85.0, vdd=0.9
)
crps = pypuf.io.ChallengeResponseSet.from_simulation(puf, N=5000, seed=2)

attack = pypuf.attack.LRAttack2021(crps, seed=3, k=1, bs=1000, lr=0.01, epochs=100)
attack.fit()
model = attack.model

test_crps = pypuf.io.ChallengeResponseSet.from_simulation(puf, N=1000, seed=99)
print("Attack accuracy:", pypuf.metrics.accuracy(model, test_crps))
```
"""

from .fourier import LMNAttack
from .linear_regression import LeastSquaresRegression

_TF_IMPORT_ERROR = None
try:
    from .lr2021 import LRAttack2021
    from .mlp2021 import MLPAttack2021
except ImportError as exc:
    _TF_IMPORT_ERROR = exc


def __getattr__(name: str):
    if name in ("LRAttack2021", "MLPAttack2021") and _TF_IMPORT_ERROR is not None:
        raise ImportError(
            f"{name} requires TensorFlow. Install ML dependencies with: pip install pypuf-tandv[ml]"
        ) from _TF_IMPORT_ERROR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "LRAttack2021",
    "MLPAttack2021",
    "LMNAttack",
    "LeastSquaresRegression",
]
