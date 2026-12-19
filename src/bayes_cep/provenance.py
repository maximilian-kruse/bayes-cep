"""Provenance of results saved from a notebook: which settings, inputs and code produced them.

The runs of `runs/` record their provenance through `pystuds`; the notebooks save a few files by
hand (the MAP estimate, the eigenpairs of the Laplace approximation), and this module writes the
same kind of record next to them as one `provenance.json`: the settings as given, the hashes of the
input and output files, the git state of the code and the environment. On loading, the record is
compared with the current settings and inputs, so that a result of other settings is noticed.

Git is read through its command line and never stops a notebook: where it fails, the entries are
`None`.

Constants:
    PROVENANCE_FILE_NAME: Name of the record in the directory of the results.

Functions:
    convert_to_json_compatible: The JSON form of settings (dataclasses, paths, numbers, containers).
    compute_file_sha256: Hash of a file.
    read_code_state: Commit and uncommitted changes of the repository of a directory.
    write_provenance: Write the record of a result.
    read_provenance: Read the record of a result.
    find_differences_to_provenance: Compare the record with current settings and inputs.
"""

import dataclasses
import enum
import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

PROVENANCE_FILE_NAME = "provenance.json"
GIT_TIMEOUT_SECONDS = 10
HASH_CHUNK_BYTES = 1 << 20


def convert_to_json_compatible(value: object) -> Any:
    """The JSON form of settings.

    Dataclasses become a dictionary of their fields with their class name under `"__type__"`,
    paths strings, enums their value, numpy scalars Python numbers and tuples, lists and sets
    lists. An object of another kind is represented by its `repr`, so that the record names it even
    though it cannot be compared field by field.

    Args:
        value (object): The settings, e.g. a dataclass, a dictionary or a number.

    Returns:
        Any: A structure of dictionaries, lists, strings, numbers, booleans and `None`.

    Raises:
        ValueError: If a dictionary has a key that is not a string.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {
            field.name: convert_to_json_compatible(getattr(value, field.name))
            for field in dataclasses.fields(value)
        }
        return {"__type__": type(value).__name__, **fields}
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError(f"Settings need string keys, got {list(value)}.")
        return {key: convert_to_json_compatible(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [convert_to_json_compatible(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, enum.Enum):
        return convert_to_json_compatible(value.value)
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return repr(value)


def compute_file_sha256(path: Path) -> str:
    """The SHA-256 hash of the content of a file.

    Args:
        path (Path): The file.

    Returns:
        str: The hash as hexadecimal digits.
    """
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _run_git(directory: Path, *arguments: str) -> bytes | None:
    """The output of a git command in `directory`, or `None` if it fails or is unavailable."""
    try:
        completed = subprocess.run(
            ["git", *arguments],
            cwd=directory,
            capture_output=True,
            timeout=GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except OSError, subprocess.TimeoutExpired:
        return None
    return completed.stdout if completed.returncode == 0 else None


def read_code_state(directory: Path) -> dict[str, str | bool | None]:
    """The commit and the uncommitted changes of the git repository of `directory`.

    Args:
        directory (Path): A directory in the repository, e.g. the working directory of a notebook.

    Returns:
        dict[str, str | bool | None]: `commit`, `dirty` (uncommitted changes or untracked files)
            and `diff_sha256` (hash of the uncommitted changes of tracked files, `None` if there
            are none), each `None` where git cannot tell.
    """
    commit = _run_git(directory, "rev-parse", "HEAD")
    status = _run_git(directory, "status", "--porcelain")
    changes = _run_git(directory, "diff", "--binary", "HEAD")
    return {
        "commit": None if commit is None else commit.decode().strip(),
        "dirty": None if status is None else bool(status.strip()),
        "diff_sha256": hashlib.sha256(changes).hexdigest() if changes else None,
    }


def write_provenance(
    directory: Path,
    description: str,
    settings: Mapping[str, object],
    input_files: Mapping[str, Path],
    output_files: Mapping[str, Path],
    note: str = "",
    file_name: str = PROVENANCE_FILE_NAME,
) -> Path:
    """Write the record of a result next to it.

    Args:
        directory (Path): The directory of the result; it is created if it does not exist.
        description (str): What produced the result, e.g. `"map_notebook"`.
        settings (Mapping[str, object]): Everything that determines the result, in the form of
            `convert_to_json_compatible`.
        input_files (Mapping[str, Path]): Name and path of the files the result was computed from;
            their hashes are recorded.
        output_files (Mapping[str, Path]): Name and path of the files of the result.
        note (str): Free text for the record, e.g. that it was written after the fact. Defaults to
            none.
        file_name (str): Name of the record in `directory`. Defaults to `PROVENANCE_FILE_NAME`;
            another name lets the record sit next to a single file in a directory of many.

    Returns:
        Path: The record, `directory / file_name`.
    """
    directory.mkdir(parents=True, exist_ok=True)
    record = {
        "description": description,
        "note": note,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "code": read_code_state(Path.cwd()),
        "environment": {"python": sys.version.split()[0], "platform": platform.platform()},
        "settings": convert_to_json_compatible(settings),
        "input_sha256": {name: compute_file_sha256(path) for name, path in input_files.items()},
        "output_sha256": {name: compute_file_sha256(path) for name, path in output_files.items()},
    }
    path = directory / file_name
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return path


def read_provenance(
    directory: Path, file_name: str = PROVENANCE_FILE_NAME
) -> dict[str, Any] | None:
    """The record of a result.

    Args:
        directory (Path): The directory of the result.
        file_name (str): Name of the record in `directory`. Defaults to `PROVENANCE_FILE_NAME`.

    Returns:
        dict[str, Any] | None: The record, `None` if there is none.
    """
    path = directory / file_name
    return json.loads(path.read_text()) if path.is_file() else None


def _flatten(value: Any, prefix: str = "") -> dict[str, Any]:
    """A nested structure as one dictionary with dotted keys; a list is one entry."""
    if not isinstance(value, dict):
        return {prefix: value}
    flat: dict[str, Any] = {}
    for key, item in value.items():
        flat.update(_flatten(item, f"{prefix}.{key}" if prefix else key))
    return flat


def find_differences_to_provenance(
    directory: Path,
    settings: Mapping[str, object],
    input_files: Mapping[str, Path],
    file_name: str = PROVENANCE_FILE_NAME,
) -> list[str]:
    """Compare the record of a saved result with the current settings and inputs.

    Reported are a missing record, settings that differ or were added or removed, input files with
    another hash, result files that changed since they were written, and another commit or
    uncommitted changes of the code.

    Args:
        directory (Path): The directory of the saved result.
        settings (Mapping[str, object]): The current settings, as given to `write_provenance`.
        input_files (Mapping[str, Path]): The current input files, as given to `write_provenance`.
        file_name (str): Name of the record in `directory`. Defaults to `PROVENANCE_FILE_NAME`.

    Returns:
        list[str]: One message per difference, empty if the result matches.
    """
    record = read_provenance(directory, file_name)
    if record is None:
        return [f"{directory} has no {file_name}: its origin is unknown."]
    messages = []
    saved_settings = _flatten(record["settings"])
    current_settings = _flatten(convert_to_json_compatible(settings))
    for key in sorted(saved_settings.keys() | current_settings.keys()):
        saved = saved_settings.get(key, "<not recorded>")
        current = current_settings.get(key, "<not set>")
        if saved != current:
            messages.append(f"setting {key}: saved {saved!r}, now {current!r}")
    for name, path in input_files.items():
        recorded = record["input_sha256"].get(name)
        if recorded is None:
            messages.append(f"input {name}: not recorded")
        elif recorded != compute_file_sha256(path):
            messages.append(f"input {name}: the file changed since the result was saved")
    for name, recorded in record["output_sha256"].items():
        path = directory / name
        if not path.is_file() or compute_file_sha256(path) != recorded:
            messages.append(f"result {name}: missing or changed since it was written")
    saved_code = record["code"]
    current_code = read_code_state(Path.cwd())
    if saved_code["commit"] != current_code["commit"]:
        messages.append(
            f"code: saved at commit {saved_code['commit']}, now at {current_code['commit']}"
        )
    elif saved_code["diff_sha256"] != current_code["diff_sha256"]:
        messages.append("code: the uncommitted changes differ from those of the saved result")
    return messages
