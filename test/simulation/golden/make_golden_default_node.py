"""Generate golden responses for the implicit default technology node."""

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
CONFIG = "default_node"


def main() -> None:
    responses: dict[str, np.ndarray] = {}
    skipped = []
    for class_name in PUF_CLASSES:
        for noisiness in NOISINESS:
            try:
                for corner, temperature, vdd in _corners(CONFIG):
                    simulation = build_simulation(class_name, CONFIG, noisiness)
                    result = simulation.r_eval(
                        r=R,
                        challenges=CHALLENGES,
                        temperature=temperature,
                        vdd=vdd,
                    )
                    label = case_label(class_name, CONFIG, noisiness, corner)
                    responses[label] = result.astype(np.int8)
            except Exception as error:
                skipped.append(f"{class_name}|{CONFIG}|{noisiness:g}: {type(error).__name__}: {error}")

    output = GOLDEN_DIR / "responses_default_node.npz"
    np.savez_compressed(
        output,
        labels=np.asarray(list(responses), dtype=np.str_),
        skipped=np.asarray(skipped, dtype=np.str_),
        **{f"response_{index:03d}": value for index, value in enumerate(responses.values())},
    )
    print(f"Wrote {len(responses)} default-node scenarios to {output}")
    print(f"Skipped combinations ({len(skipped)}):")
    for item in skipped:
        print(f"  {item}")


if __name__ == "__main__":
    main()
