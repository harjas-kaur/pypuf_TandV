from pathlib import Path

import numpy as np
import pytest

from golden.scenarios import CHALLENGES, R, build_simulation, _corners

GOLDEN_FILE = Path(__file__).with_name("golden") / "responses.npz"
PROFILE_GOLDEN_FILE = Path(__file__).with_name("golden") / "responses_profiles_v2.npz"
DEFAULT_NODE_GOLDEN_FILE = Path(__file__).with_name("golden") / "responses_default_node.npz"


def test_golden_responses_match_baseline() -> None:
    assert GOLDEN_FILE.stat().st_size < 5_000_000
    with np.load(GOLDEN_FILE) as fixture:
        labels = fixture["labels"].tolist()
        skipped = fixture["skipped"].tolist()
        expected = {
            label: fixture[f"response_{index:03d}"].copy()
            for index, label in enumerate(labels)
            if label.split("|")[1] == "vanilla" and label.split("|")[3] == "nominal"
        }

    if not labels:
        pytest.fail(f"Golden fixture has no responses; skipped combinations: {skipped}")

    assert PROFILE_GOLDEN_FILE.is_file(), "Generate the profile-v2 fixture with make_golden_profiles_v2.py"
    with np.load(PROFILE_GOLDEN_FILE) as fixture:
        profile_labels = fixture["labels"].tolist()
        profile_skipped = fixture["skipped"].tolist()
        assert profile_labels, f"Profile-v2 fixture is empty; skipped combinations: {profile_skipped}"
        expected.update({
            label: fixture[f"response_{index:03d}"].copy()
            for index, label in enumerate(profile_labels)
        })

    for label in labels:
        if label.split("|")[1] != "vanilla" or label.split("|")[3] != "nominal":
            continue
        _assert_golden_response(label, expected[label])

    for label in profile_labels:
        _assert_golden_response(label, expected[label])

    assert DEFAULT_NODE_GOLDEN_FILE.is_file(), (
        "Generate the default-node fixture with make_golden_default_node.py"
    )
    with np.load(DEFAULT_NODE_GOLDEN_FILE) as fixture:
        default_labels = fixture["labels"].tolist()
        default_skipped = fixture["skipped"].tolist()
        assert default_labels, f"Default-node fixture is empty; skipped: {default_skipped}"
        default_expected = {
            label: fixture[f"response_{index:03d}"].copy()
            for index, label in enumerate(default_labels)
        }
    for label in default_labels:
        _assert_golden_response(label, default_expected[label])


def _assert_golden_response(label: str, expected: np.ndarray) -> None:
    class_name, config, noisiness_text, corner_name = label.split("|")
    noisiness = float(noisiness_text)
    corner = next(
        (item for item in _corners(config) if item[0] == corner_name),
        None,
    )
    assert corner is not None, f"Unknown golden corner in {label}"
    _, temperature, vdd = corner
    if config == "ptm_16nm_hp":
        with pytest.warns(UserWarning, match="Vth clip bound"):
            simulation = build_simulation(class_name, config, noisiness)
    else:
        simulation = build_simulation(class_name, config, noisiness)
    if config == "vanilla":
        actual = simulation.r_eval(r=R, challenges=CHALLENGES)
    else:
        actual = simulation.r_eval(
            r=R,
            challenges=CHALLENGES,
            temperature=temperature,
            vdd=vdd,
        )
    actual = actual.astype(np.int8)
    np.testing.assert_array_equal(actual, expected, err_msg=label)
