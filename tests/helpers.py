"""Importable helpers of the tests: a small mesh, its tangent basis, a fiber tensor, the scripts.

Fixtures are in `conftest.py`; everything a test module imports by name is here.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pyvista as pv
from ls_bayesian.lowrank.eigensolvers import (
    RandomizedDoublePassSettings,
    RandomizedDoublePassSolver,
)
from ls_bayesian.posterior.posterior import LogPosterior
from numpy.typing import NDArray

from bayes_cep.laplace.builder import LaplaceApproximation, LaplaceBuilder, LaplaceSettings
from bayes_cep.model.fiber_tensor import (
    AngleProjectorRule,
    DoubledAngleProjectorRule,
    FiberTensor,
    FiberTensorSettings,
)
from bayes_cep.model.parametrization import AngleParametrization, FiberParametrization

SQUARE_MESH_SIDE = 5  # vertices per side of the mesh of the `square_mesh` fixture
SQUARE_MESH_CENTER_VERTEX = SQUARE_MESH_SIDE**2 // 2
TWO_SITES = (SQUARE_MESH_CENTER_VERTEX, 0)  # the center and a corner
LONGITUDINAL_VELOCITY = 1.5
TRANSVERSAL_VELOCITY = 1.0
LAPLACE_NUM_EIGENVALUES = 6
DOUBLED_ANGLE_SMOOTHING_LENGTH = 0.1
SCRIPTS_DIRECTORY = Path(__file__).resolve().parents[1] / "scripts"


def build_unit_square_mesh(num_points_per_side: int) -> pv.UnstructuredGrid:
    """A triangulated unit square, vertex `i * n + j` at `(j, i) / (n - 1)`, two triangles a cell.

    Args:
        num_points_per_side (int): Number of vertices per side, at least 2.

    Returns:
        pv.UnstructuredGrid: The mesh, `n^2` vertices and `2 (n - 1)^2` triangles.
    """
    side = np.linspace(0.0, 1.0, num_points_per_side)
    x, y = np.meshgrid(side, side)
    points = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
    corner = np.arange(num_points_per_side - 1)
    lower_left = (corner[:, None] * num_points_per_side + corner[None, :]).ravel()
    lower_right, upper_left = lower_left + 1, lower_left + num_points_per_side
    upper_right = upper_left + 1
    triangles = np.concatenate(
        [
            np.column_stack([lower_left, lower_right, upper_right]),
            np.column_stack([lower_left, upper_right, upper_left]),
        ]
    )
    cells = np.column_stack([np.full(len(triangles), 3), triangles]).ravel()
    celltypes = np.full(len(triangles), pv.CellType.TRIANGLE)
    return pv.UnstructuredGrid(cells, celltypes, points)


def build_flat_basis_vectors(num_simplices: int) -> NDArray[np.float64]:
    """The tangent basis of a mesh in the plane z = 0, shape `(num_simplices, 3, 2)`."""
    basis = np.zeros((num_simplices, 3, 2))
    basis[:, 0, 0] = 1.0
    basis[:, 1, 1] = 1.0
    return basis


def build_fiber_tensor_settings(num_simplices: int) -> FiberTensorSettings:
    """The tensor settings of a mesh in the plane z = 0 with the velocities of this module."""
    basis = build_flat_basis_vectors(num_simplices)
    return FiberTensorSettings(
        basis_vectors_one=basis[..., 0],
        basis_vectors_two=basis[..., 1],
        longitudinal_velocities=np.full(num_simplices, LONGITUDINAL_VELOCITY),
        transversal_velocities=np.full(num_simplices, TRANSVERSAL_VELOCITY),
    )


def build_fiber_tensor(num_simplices: int) -> FiberTensor:
    """The fiber tensor of a mesh in the plane z = 0 with the velocities of this module."""
    return FiberTensor(build_fiber_tensor_settings(num_simplices), AngleProjectorRule())


def build_doubled_angle_tensor(
    num_simplices: int, smoothing_length: float = DOUBLED_ANGLE_SMOOTHING_LENGTH
) -> FiberTensor:
    """The doubled-angle tensor of the same mesh and velocities as `build_fiber_tensor`."""
    return FiberTensor(
        build_fiber_tensor_settings(num_simplices), DoubledAngleProjectorRule(smoothing_length)
    )


def draw_smooth_parameter(
    parametrization: FiberParametrization, num_vertices: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """A random parameter vector at which the forward map is differentiable.

    The angles are uniform in `[0.2, 1.0]`. For the doubled-angle vector, the vertex pairs have a
    radius in `[1, 1.4]` and the doubled angles of those angles, so they lie in a sector of
    opening below a half turn: a convex combination of them (the interpolation to a simplex) has a
    norm of at least `cos(0.8)`, far from the origin where the normalization is singular, so the
    finite differences of the tests (step `1e-2`) stay in the smooth part.
    """
    angle = rng.uniform(0.2, 1.0, num_vertices)
    if isinstance(parametrization, AngleParametrization):
        return angle
    radius = rng.uniform(1.0, 1.4, num_vertices)
    return np.concatenate([radius * np.cos(2 * angle), radius * np.sin(2 * angle)])


def load_script(name: str) -> ModuleType:
    """Execute a post-processing script of `scripts/` as a module without running it."""
    spec = importlib.util.spec_from_file_location(name, SCRIPTS_DIRECTORY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_laplace_settings(minimum_eigenvalue: float = 1e-6) -> LaplaceSettings:
    """The randomized double-pass eigensolver of the runs, with a rank for the small mesh."""
    return LaplaceSettings(
        eigensolver=RandomizedDoublePassSolver(
            RandomizedDoublePassSettings(oversampling=5, seed=0)
        ),
        num_eigenvalues=LAPLACE_NUM_EIGENVALUES,
        minimum_eigenvalue=minimum_eigenvalue,
    )


def build_laplace_approximation(
    log_posterior: LogPosterior, estimate: NDArray[np.float64]
) -> LaplaceApproximation:
    """The Laplace approximation of `log_posterior` at `estimate`."""
    return LaplaceBuilder(build_laplace_settings(), log_posterior).build(estimate)
