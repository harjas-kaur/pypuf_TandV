from typing import Dict, List, Tuple

import numpy as np

from pypuf.simulation import (
    ArbiterPUF,
    BistableRingPUF,
    FeedForwardArbiterPUF,
    InterposePUF,
    LightweightSecurePUF,
    PermutationPUF,
    RandomTransformationPUF,
    XORArbiterPUF,
    XORBistableRingPUF,
    XORFeedForwardArbiterPUF,
)
from pypuf.simulation.delay import SimulationMajorityLTFArray
from pypuf.simulation.tech_profile import load_tech_profile

PUF_CLASSES = (
    "ArbiterPUF",
    "XORArbiterPUF",
    "LightweightSecurePUF",
    "RandomTransformationPUF",
    "PermutationPUF",
    "FeedForwardArbiterPUF",
    "XORFeedForwardArbiterPUF",
    "InterposePUF",
    "SimulationMajorityLTFArray",
    "BistableRingPUF",
    "XORBistableRingPUF",
)
CONFIGS = ("vanilla", "vanilla_tv", "isvlsi2026", "ptm_65nm_lp", "ptm_16nm_hp")
NOISINESS = (0.0, 0.05)
N = 64
CHALLENGE_COUNT = 2000
R = 3
CHALLENGES = np.random.default_rng(202605).choice((-1, 1), size=(CHALLENGE_COUNT, N)).astype(np.int8)


def _environment(config: str) -> Dict[str, object]:
    if config == "vanilla":
        return {}
    if config == "vanilla_tv":
        return {"temperature": 60.0, "vdd": 1.2}
    return {"profile": load_tech_profile(config, allow_unusable=True)}


def _corners(config: str) -> List[Tuple[str, float, float]]:
    if config == "vanilla":
        return [
            ("nominal", 20.0, 1.0),
            ("hot_low_v", 60.0, 0.8),
            ("cold_high_v", 0.0, 1.2),
        ]
    if config == "vanilla_tv":
        return [
            ("nominal", 60.0, 1.2),
            ("hot_low_v", 100.0, 0.8),
            ("cold_high_v", 0.0, 1.5),
        ]

    profile = load_tech_profile(config, allow_unusable=True)
    hot_t = profile.T_min_C + 0.8 * (profile.T_max_C - profile.T_min_C)
    hot_v = profile.vdd_min + 0.2 * (profile.V_nom - profile.vdd_min)
    cold_t = profile.T_min_C + 0.2 * (profile.T_nom_C - profile.T_min_C)
    cold_v = profile.vdd_max - 0.2 * (profile.vdd_max - profile.V_nom)
    return [
        ("nominal", profile.T_nom_C, profile.V_nom),
        ("hot_low_v", hot_t, hot_v),
        ("cold_high_v", cold_t, cold_v),
    ]


def build_simulation(class_name: str, config: str, noisiness: float):
    env = _environment(config)
    seed = 1937
    k = 4
    if class_name == "ArbiterPUF":
        return ArbiterPUF(n=N, seed=seed, noisiness=noisiness, **env)
    if class_name == "XORArbiterPUF":
        return XORArbiterPUF(n=N, k=k, seed=seed, noisiness=noisiness, **env)
    if class_name == "LightweightSecurePUF":
        return LightweightSecurePUF(n=N, k=k, seed=seed, noisiness=noisiness, **env)
    if class_name == "RandomTransformationPUF":
        return RandomTransformationPUF(n=N, k=k, seed=seed, noisiness=noisiness, **env)
    if class_name == "PermutationPUF":
        return PermutationPUF(n=N, k=k, seed=seed, noisiness=noisiness, **env)
    if class_name == "FeedForwardArbiterPUF":
        return FeedForwardArbiterPUF(n=N, ff=[(16, 32)], seed=seed, noisiness=noisiness, **env)
    if class_name == "XORFeedForwardArbiterPUF":
        return XORFeedForwardArbiterPUF(n=N, k=k, ff=[(16, 32)], seed=seed, noisiness=noisiness, **env)
    if class_name == "InterposePUF":
        return InterposePUF(n=N, k_down=k, k_up=2, seed=seed, noisiness=noisiness, **env)

    weights = np.random.default_rng(seed).normal(size=(k, N + 1))
    if class_name == "SimulationMajorityLTFArray":
        return SimulationMajorityLTFArray(
            weight_array=weights[:, :-1],
            bias=weights[:, -1],
            transform='atf',
            combiner='xor',
            sigma_noise=np.sqrt(N) * noisiness,
            seed=seed,
            vote_count=3,
            **env,
        )
    if class_name == "BistableRingPUF":
        return BistableRingPUF(n=N, weights=weights[0], **env)
    if class_name == "XORBistableRingPUF":
        return XORBistableRingPUF(n=N, k=k, weights=weights, **env)
    raise ValueError(f"Unknown PUF class {class_name!r}")


def case_label(class_name: str, config: str, noisiness: float, corner: str) -> str:
    return f"{class_name}|{config}|{noisiness:g}|{corner}"
