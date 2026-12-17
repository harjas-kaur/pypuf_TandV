"""Modeling and cryptanalysis attacks for Physically Unclonable Functions."""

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
