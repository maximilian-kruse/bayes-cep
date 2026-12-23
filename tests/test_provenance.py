"""The provenance record of a notebook result: its JSON form, its content and its comparison."""

import dataclasses
import enum
import json
from pathlib import Path

import numpy as np
import pytest

from bayes_cep.provenance import (
    PROVENANCE_FILE_NAME,
    compute_file_sha256,
    convert_to_json_compatible,
    find_differences_to_provenance,
    read_provenance,
    write_provenance,
)


class Color(enum.Enum):
    RED = "red"


@dataclasses.dataclass(frozen=True)
class Inner:
    value: float
    path: Path


@dataclasses.dataclass(frozen=True)
class Outer:
    inner: Inner
    sizes: tuple[int, ...]


def test_settings_are_converted_to_their_json_form() -> None:
    settings = {
        "outer": Outer(Inner(0.5, Path("a/b")), (1, 2)),
        "color": Color.RED,
        "count": np.int64(3),
        "unknown": object,
    }

    converted = convert_to_json_compatible(settings)

    assert converted["outer"] == {
        "__type__": "Outer",
        "inner": {"__type__": "Inner", "value": 0.5, "path": "a/b"},
        "sizes": [1, 2],
    }
    assert converted["color"] == "red"
    assert converted["count"] == 3
    assert isinstance(converted["unknown"], str)  # named by its repr
    json.dumps(converted)  # is serializable


def _write_example(directory: Path, input_file: Path, result: Path) -> dict[str, object]:
    settings = {"kappa": 0.1, "eikonal": {"velocity": 1.5, "order": 20}}
    write_provenance(directory, "test", settings, {"input.npy": input_file}, {result.name: result})
    return settings


def test_a_result_that_matches_its_record_has_no_differences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outside a repository: the code state would otherwise diff the whole working tree
    monkeypatch.chdir(tmp_path)
    input_file, result = tmp_path / "input.npy", tmp_path / "result.npy"
    np.save(input_file, np.arange(3))
    np.save(result, np.ones(3))
    settings = _write_example(tmp_path, input_file, result)

    record = read_provenance(tmp_path)

    assert record is not None
    assert record["output_sha256"] == {"result.npy": compute_file_sha256(result)}
    assert find_differences_to_provenance(tmp_path, settings, {"input.npy": input_file}) == []


def test_changed_settings_inputs_and_results_are_reported(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Outside a repository: the code state would otherwise diff the whole working tree
    monkeypatch.chdir(tmp_path)
    input_file, result = tmp_path / "input.npy", tmp_path / "result.npy"
    np.save(input_file, np.arange(3))
    np.save(result, np.ones(3))
    settings = _write_example(tmp_path, input_file, result)
    np.save(input_file, np.arange(4))
    np.save(result, np.zeros(3))
    changed = {"kappa": 0.2, "eikonal": {"velocity": 1.5, "order": 20}, "added": 1}

    messages = find_differences_to_provenance(tmp_path, changed, {"input.npy": input_file})

    assert any("setting kappa: saved 0.1, now 0.2" in message for message in messages)
    assert any("setting added" in message for message in messages)
    assert any("input input.npy" in message for message in messages)
    assert any("result result.npy" in message for message in messages)
    assert settings["kappa"] == 0.1


def test_a_directory_without_a_record_says_so(tmp_path: Path) -> None:
    messages = find_differences_to_provenance(tmp_path, {}, {})

    assert len(messages) == 1
    assert PROVENANCE_FILE_NAME in messages[0]
