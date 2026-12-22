r"""Anisotropic conductivity tensor field for cardiac fiber orientation.

The metric tensor of a simplex (the inverse conductivity tensor eikonax expects) is

$$
\mathbf{M} = \frac{1}{v_\parallel^2}\, Q + \frac{1}{v_\perp^2}\, (P - Q),
\qquad P = e_1 e_1^T + e_2 e_2^T,
$$

for the fiber projector $Q$ (onto the fiber direction) and the projector $P$ onto the tangent plane
of the simplex with the local basis $(e_1, e_2)$. `FiberTensor` assembles $\mathbf{M}$ from $Q$;
how the local parameters of a simplex give $Q$ is the only thing that differs between the
parametrizations of the fiber, and it is the job of a `FiberProjectorRule`:

- the angle $\theta$: $Q = f f^T$ with $f = \cos\theta\, e_1 + \sin\theta\, e_2$;
- the doubled-angle vector $\mathbf{u} = (u_1, u_2)$, mapped to the smoothed unit vector
  $\mathbf{c} = \mathbf{u} / \sqrt{|\mathbf{u}|^2 + \varepsilon^2}$, which is
  $\approx (\cos 2\theta, \sin 2\theta)$ of the fiber for $|\mathbf{u}| \gg \varepsilon$, and
  for which $Q$ is affine,
  $Q = \tfrac12 \left( P + c_1 (e_1 e_1^T - e_2 e_2^T) + c_2 (e_1 e_2^T + e_2 e_1^T) \right)$,
  so that an unconstrained Gaussian prior on $\mathbf{u}$ (a projected Gaussian) needs no branch of
  the angle.

Classes:
    FiberTensorSettings: Settings for `FiberTensor`.
    FiberProjectorRule: ABC of the map from the local parameters of a simplex to $Q$, and of the
        map from the global parameter vector to the local parameters.
    AngleProjectorRule: The fiber angle.
    DoubledAngleProjectorRule: The doubled-angle vector, smoothly normalized to length one.
    StackedPairToSimplicesMap: The stacked vector $[u_1; u_2]$ to the pair of every simplex.
    FiberTensor: Per-simplex metric tensor from the local parameters, by a projector rule.

Functions:
    build_fiber_tensor_field: The eikonax tensor field of a projector rule.
"""

from abc import abstractmethod
from dataclasses import dataclass
from typing import override

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from eikonax import tensorfield
from eikonax.tensorfield import AbstractSimplexTensor, AbstractVectorToSimplicesMap


# ==================================================================================================
@dataclass(frozen=True)
class FiberTensorSettings:
    """Settings for `FiberTensor`.

    Attributes:
        basis_vectors_one (jax.Array | npt.NDArray): First local tangent-plane basis vector per
            simplex, shape `(num_simplices, dimension)`; the second axis is the dimension of the
            tensor (3 for a surface mesh embedded in 3D).
        basis_vectors_two (jax.Array | npt.NDArray): Second local tangent-plane basis vector per
            simplex, shape `(num_simplices, dimension)`.
        longitudinal_velocities (jax.Array | npt.NDArray): Conduction velocity along the fiber
            direction, per simplex, shape `(num_simplices,)`.
        transversal_velocities (jax.Array | npt.NDArray): Conduction velocity transverse to the
            fiber direction, per simplex, shape `(num_simplices,)`.
    """

    basis_vectors_one: jax.Array | npt.NDArray[np.float64]
    basis_vectors_two: jax.Array | npt.NDArray[np.float64]
    longitudinal_velocities: jax.Array | npt.NDArray[np.float64]
    transversal_velocities: jax.Array | npt.NDArray[np.float64]


# ==================================================================================================
class StackedPairToSimplicesMap(AbstractVectorToSimplicesMap):
    r"""Map the stacked vector $[u_1; u_2]$ to the pair $(u_1[s], u_2[s])$ of simplex $s$.

    The global parameter vector holds the first component of all simplices, followed by the second
    component of all simplices.
    """

    num_simplices: int = eqx.field(static=True)

    def __init__(self, num_simplices: int) -> None:
        self.num_simplices = int(num_simplices)

    @override
    def map(self, simplex_ind, parameters):
        return jnp.stack([parameters[simplex_ind], parameters[simplex_ind + self.num_simplices]])

    @override
    def derivative(self, simplex_ind, _parameters):
        derivative_values = jnp.identity(2)
        global_parameter_inds = jnp.stack([simplex_ind, simplex_ind + self.num_simplices])
        return derivative_values, global_parameter_inds


# ==================================================================================================
class FiberProjectorRule(eqx.Module):
    r"""How the parameters of a simplex give its fiber projector $Q$.

    A rule has two parts that belong together: the local parameters of a simplex (one angle, or a
    pair) and the map that picks them from the global parameter vector. It holds no data, so it is
    a valid JAX pytree and can be a field of `FiberTensor`.
    """

    @abstractmethod
    def compute_projector(
        self, basis_vector_one: jax.Array, basis_vector_two: jax.Array, parameters: jax.Array
    ) -> jax.Array:
        r"""The fiber projector $Q$ of one simplex, shape `(dim, dim)`.

        Args:
            basis_vector_one (jax.Array): $e_1$ of the simplex, shape `(dim,)`.
            basis_vector_two (jax.Array): $e_2$ of the simplex, shape `(dim,)`.
            parameters (jax.Array): The local parameters of the simplex.
        """

    @abstractmethod
    def build_vector_to_simplices_map(self, num_simplices: int) -> AbstractVectorToSimplicesMap:
        """The map from the global parameter vector to the local parameters of every simplex."""


# ==================================================================================================
class AngleProjectorRule(FiberProjectorRule):
    r"""The fiber angle $\theta$ of the simplex, `parameters` of shape `(1,)`.

    $Q = f f^T$ with $f = \cos\theta\, e_1 + \sin\theta\, e_2$; the global vector holds one
    angle per simplex.
    """

    @override
    def compute_projector(
        self, basis_vector_one: jax.Array, basis_vector_two: jax.Array, parameters: jax.Array
    ) -> jax.Array:
        angle = parameters[0]
        fiber_direction = jnp.cos(angle) * basis_vector_one + jnp.sin(angle) * basis_vector_two
        return jnp.outer(fiber_direction, fiber_direction)

    @override
    def build_vector_to_simplices_map(self, num_simplices: int) -> AbstractVectorToSimplicesMap:
        return tensorfield.LinearScalarMap()


# ==================================================================================================
class DoubledAngleProjectorRule(FiberProjectorRule):
    r"""The doubled-angle vector $\mathbf{u}$ of the simplex, `parameters` of shape `(2,)`.

    The forward model maps the vector to the smoothed unit vector
    $\mathbf{c}(\mathbf{u}) = \mathbf{u} / \sqrt{|\mathbf{u}|^2 + \varepsilon^2}$ with the
    smoothing length $\varepsilon > 0$, and $Q$ is the affine function of $\mathbf{c}$ of the
    module docstring. The direction of $\mathbf{u}$ is the fiber angle
    $\theta = \tfrac12 \operatorname{atan2}(u_2, u_1)$; the radius enters only through the
    contrast $|\mathbf{c}| = r / \sqrt{r^2 + \varepsilon^2} \in [0, 1)$, which is close to one for
    $r \gg \varepsilon$ (0.99 at $r = 7\varepsilon$) and shrinks the anisotropy towards the
    isotropic medium $\tfrac12 (v_\parallel^{-2} + v_\perp^{-2}) P$ at the origin. For
    $|\mathbf{c}| \leq 1$ the tensor is positive definite (its eigenvalues on the tangent plane lie
    between $v_\parallel^{-2}$ and $v_\perp^{-2}$). The global vector is the stacked $[u_1; u_2]$
    (`StackedPairToSimplicesMap`).

    Note:
        The sharp normalization $\mathbf{u} / |\mathbf{u}|$ has the derivative
        $(I - \hat u \hat u^T) / |\mathbf{u}|$, which is unbounded towards the zeros of the field,
        where the angle is undefined; zeros of a smooth two-component field are generic, and the
        optimizer stalls at them. The smoothing bounds the derivative by $1 / \varepsilon$ and
        makes the map smooth at the origin. $\varepsilon$ is small against the typical radius of
        the parameter (the standard deviation of the prior), so that the contrast is one almost
        everywhere and only the neighborhood of a zero is isotropic.

    Attributes:
        smoothing_length (float): The smoothing length $\varepsilon > 0$, in the units of the
            parameter. There is no default: it is a scientific parameter.
    """

    smoothing_length: float = eqx.field(static=True)

    @override
    def compute_projector(
        self, basis_vector_one: jax.Array, basis_vector_two: jax.Array, parameters: jax.Array
    ) -> jax.Array:
        squared_norm = parameters[0] ** 2 + parameters[1] ** 2
        smoothed = parameters / jnp.sqrt(squared_norm + self.smoothing_length**2)
        e_1, e_2 = basis_vector_one, basis_vector_two
        return 0.5 * (
            jnp.outer(e_1, e_1)
            + jnp.outer(e_2, e_2)
            + smoothed[0] * (jnp.outer(e_1, e_1) - jnp.outer(e_2, e_2))
            + smoothed[1] * (jnp.outer(e_1, e_2) + jnp.outer(e_2, e_1))
        )

    @override
    def build_vector_to_simplices_map(self, num_simplices: int) -> AbstractVectorToSimplicesMap:
        return StackedPairToSimplicesMap(num_simplices)


# ==================================================================================================
class FiberTensor(AbstractSimplexTensor):
    r"""Per-simplex metric tensor from the local parameters of a simplex, by a projector rule.

    The (metric, i.e. inverse-conductivity) tensor eikonax expects is
    $\mathbf{M} = v_\parallel^{-2} Q + v_\perp^{-2} (P - Q)$ (see the module docstring), with $Q$
    from the `FiberProjectorRule`. For the angle, $P - Q = f^\perp {f^\perp}^T$ for the transverse
    in-plane direction $f^\perp$. In 3D the metric of a surface has rank two (it is zero along the
    surface normal). That is all the eikonal update stencil needs: it evaluates the metric on edge
    vectors of a simplex, which lie in its tangent plane, and eikonax checks positive definiteness
    on that plane.

    Note:
        The data are held in single precision (`float32`), like everything inside eikonax's solver
        and derivator. The forward map is therefore accurate to single precision only, while the
        likelihood and the optimizers work in double precision; gradient checks against finite
        differences need steps well above the single-precision resolution.
    """

    _basis_vectors_one: jax.Array
    _basis_vectors_two: jax.Array
    _longitudinal_velocities: jax.Array
    _transversal_velocities: jax.Array
    _projector_rule: FiberProjectorRule

    def __init__(self, settings: FiberTensorSettings, projector_rule: FiberProjectorRule) -> None:
        """Initialize from per-simplex basis vectors and conduction velocities, and the rule."""
        self.dimension = int(np.shape(settings.basis_vectors_one)[1])
        self._basis_vectors_one = jnp.array(settings.basis_vectors_one, dtype=jnp.float32)
        self._basis_vectors_two = jnp.array(settings.basis_vectors_two, dtype=jnp.float32)
        self._longitudinal_velocities = jnp.array(
            settings.longitudinal_velocities, dtype=jnp.float32
        )
        self._transversal_velocities = jnp.array(settings.transversal_velocities, dtype=jnp.float32)
        self._projector_rule = projector_rule

    @override
    def assemble(self, simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        """Assemble the metric tensor of one simplex from its local `parameters`."""
        e_1 = self._basis_vectors_one[simplex_ind]
        e_2 = self._basis_vectors_two[simplex_ind]
        v_long = self._longitudinal_velocities[simplex_ind]
        v_trans = self._transversal_velocities[simplex_ind]
        fiber_projector = self._projector_rule.compute_projector(e_1, e_2, parameters)
        tangent_projector = jnp.outer(e_1, e_1) + jnp.outer(e_2, e_2)
        return fiber_projector / jnp.square(v_long) + (
            tangent_projector - fiber_projector
        ) / jnp.square(v_trans)

    @override
    def derivative(self, simplex_ind: jax.Array, parameters: jax.Array) -> jax.Array:
        """Parametric derivative of `assemble`, shape `(dim, dim, num_local_parameters)`, by
        forward-mode automatic differentiation."""
        return jax.jacfwd(self.assemble, argnums=1)(simplex_ind, parameters)


# ==================================================================================================
def build_fiber_tensor_field(
    settings: FiberTensorSettings, projector_rule: FiberProjectorRule
) -> tensorfield.TensorField:
    """The eikonax tensor field of the global parameter vector of a projector rule."""
    num_simplices = int(np.shape(settings.basis_vectors_one)[0])
    return tensorfield.TensorField(
        num_simplices=num_simplices,
        vector_to_simplices_map=projector_rule.build_vector_to_simplices_map(num_simplices),
        simplex_tensor=FiberTensor(settings, projector_rule),
    )
