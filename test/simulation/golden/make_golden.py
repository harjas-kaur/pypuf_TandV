"""Generate the Stage 1 response fixture using the read-only baseline package."""

import os
from pathlib import Path
import sys

import numpy as np

BASELINE = Path(os.environ.get("PYPUF_BASELINE", "/home/Harjas/stage1/baseline")).resolve()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(BASELINE))
if not (BASELINE / "pypuf" / "__init__.py").is_file():
    raise RuntimeError(f"Baseline package not found at {BASELINE}")

from pypuf.simulation import __file__ as simulation_package_file  # noqa: E402
from golden.scenarios import (  # noqa: E402
    CHALLENGES,
    CONFIGS,
    NOISINESS,
    PUF_CLASSES,
    R,
    build_simulation,
    case_label,
    _corners,
)

if not Path(simulation_package_file).resolve().is_relative_to(BASELINE):
    raise RuntimeError(f"Imported pypuf from {simulation_package_file}, not {BASELINE}")


def main() -> None:
    responses = {}
    skipped = []
    for class_name in PUF_CLASSES:
        for config in CONFIGS:
            combination_responses = {}
            try:
                for noisiness in NOISINESS:
                    for corner, temperature, vdd in _corners(config):
                        simulation = build_simulation(class_name, config, noisiness)
                        result = simulation.r_eval(
                            r=R,
                            challenges=CHALLENGES,
                            temperature=temperature,
                            vdd=vdd,
                        )
                        label = case_label(class_name, config, noisiness, corner)
                        combination_responses[label] = result.astype(np.int8)
            except Exception as error:
                skipped.append(f"{class_name}|{config}: {type(error).__name__}: {error}")
                continue
            responses.update(combination_responses)

    output = Path(__file__).with_name("responses.npz")
    np.savez_compressed(
        output,
        labels=np.asarray(list(responses), dtype=np.str_),
        skipped=np.asarray(skipped, dtype=np.str_),
        **{f"response_{index:03d}": value for index, value in enumerate(responses.values())},
    )
    print(f"Wrote {len(responses)} scenarios to {output} ({output.stat().st_size} bytes)")
    print(f"Skipped combinations ({len(skipped)}):")
    for item in skipped:
        print(f"  {item}")


if __name__ == "__main__":
    main()
