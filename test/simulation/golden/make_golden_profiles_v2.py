"""Generate profile-only golden responses for the v2 PTM extraction."""

from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from golden.scenarios import (  # noqa: E402
    CHALLENGES,
    NOISINESS,
    PUF_CLASSES,
    R,
    build_simulation,
    case_label,
    _corners,
)

GOLDEN_DIR = Path(__file__).resolve().parent
PROFILE_CONFIGS = ("ptm_65nm_lp", "ptm_16nm_hp")


def _read_responses(path: Path, configs: set[str]) -> dict[str, np.ndarray]:
    with np.load(path) as fixture:
        return {
            label: fixture[f"response_{index:03d}"].copy()
            for index, label in enumerate(fixture["labels"].tolist())
            if label.split("|")[1] in configs
        }


def main() -> None:
    responses: dict[str, np.ndarray] = {}
    skipped = []
    for class_name in PUF_CLASSES:
        for config in PROFILE_CONFIGS:
            for noisiness in NOISINESS:
                try:
                    for corner, temperature, vdd in _corners(config):
                        simulation = build_simulation(class_name, config, noisiness)
                        result = simulation.r_eval(
                            r=R,
                            challenges=CHALLENGES,
                            temperature=temperature,
                            vdd=vdd,
                        )
                        label = case_label(class_name, config, noisiness, corner)
                        responses[label] = result.astype(np.int8)
                except Exception as error:
                    skipped.append(f"{class_name}|{config}|{noisiness:g}: {type(error).__name__}: {error}")

    output = GOLDEN_DIR / "responses_profiles_v2.npz"
    np.savez_compressed(
        output,
        labels=np.asarray(list(responses), dtype=np.str_),
        skipped=np.asarray(skipped, dtype=np.str_),
        **{f"response_{index:03d}": value for index, value in enumerate(responses.values())},
    )
    print(f"Wrote {len(responses)} profile-v2 scenarios to {output}")

    old = _read_responses(GOLDEN_DIR / "responses.npz", set(PROFILE_CONFIGS))
    for label, response in responses.items():
        if label not in old:
            print(f"{label}: no corresponding old response")
            continue
        changed = np.count_nonzero(response != old[label])
        print(f"{label}: {changed}/{response.size} ({changed / response.size:.2%}) changed")
    print(f"Skipped combinations ({len(skipped)}):")
    for item in skipped:
        print(f"  {item}")


if __name__ == "__main__":
    main()
