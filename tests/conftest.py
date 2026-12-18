from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from tests.helpers import build_unit_square_mesh


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture(scope="session")
def square_mesh() -> pv.UnstructuredGrid:
    """A 5 x 5 vertex mesh of the unit square."""
    return build_unit_square_mesh(5)


@pytest.fixture
def square_mesh_path(tmp_path: Path, square_mesh: pv.UnstructuredGrid) -> Path:
    path = tmp_path / "square.vtu"
    square_mesh.save(str(path))
    return path
