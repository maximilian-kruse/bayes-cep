"""The bayes-cep project in the sense of pystuds: its root directory and environment files.

The root is the repository, found from the location of this file in `runs/shared/`, which is
imported from the repository root (see `PYTHONPATH` in `pyproject.toml`). Paths in run
configurations are relative to it, so that run ids do not depend on where the repository is
checked out.

Constants:
    PROJECT: The bayes-cep repository.
"""

from pathlib import Path

from pystuds import Project

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
ENVIRONMENT_FILES = (Path("pixi.lock"), Path("pyproject.toml"))

PROJECT = Project(REPOSITORY_ROOT, ENVIRONMENT_FILES)
