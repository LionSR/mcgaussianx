r"""Fermions in thermal equilibrium with a classical field, for example local moments or a static gauge field.

For every configuration $x$ of the field the fermions are free, $H(x)=V(x)+\sum_{ij}h_{ij}(x)c_i^\dagger c_j$, and
their trace is a determinant. The field is then distributed as

$$
p(x)\propto e^{-\beta V(x)}\prod_k\left(1+e^{-\beta(\epsilon_k(x)-\mu)}\right)^g ,
$$

which is positive for any filling and interaction. A Markov chain in $x$ gives exact thermal
averages up to its statistical error; expectation values of the fermions follow from Wick's theorem.
"""

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import Any

import jax
import jax.numpy as jnp
from gaussianx.geometry import eigh, symmetric_function
from jax import Array

from .lowrank import Contour, contour

__all__ = ["ClassicalField"]


def _zero(params: Any, x: Any) -> float:
    return 0.0


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class ClassicalField:
    """Joint thermal state of a classical field and `species` identical copies of free fermions.

    `hopping(params, x)` returns the Hermitian matrix h(x) and `potential(params, x)` the energy
    V(x) of the field alone. `beta`, `mu` and `params` are arrays, so one compiled chain serves
    all temperatures and couplings.
    """

    beta: Array
    mu: Array
    params: Any
    hopping: Callable[[Any, Any], Array] = field(metadata={"static": True})
    potential: Callable[[Any, Any], Array] = field(default=_zero, metadata={"static": True})
    species: int = field(default=1, metadata={"static": True})
    contour: Contour | None = None
    """Quadrature used by `LocalSweep`."""

    def with_contour(self, radius: float, tolerance: float = 1e-7, *, nodes: int | None = None) -> "ClassicalField":
        r"""Add the quadrature for levels with $|\epsilon-\mu|\le$ `radius`, which must hold for every field.

        `beta` must be a number here; stack several fields afterwards to sample them together.
        """
        c = contour(float(self.beta), radius, tolerance, nodes=nodes)
        dtype = jnp.result_type(self.beta, 1j)
        bounds = self.beta, jnp.asarray(radius, jnp.result_type(self.beta))
        return replace(self, contour=Contour(c.nodes.astype(dtype), c.weights.astype(dtype), *bounds))

    def _levels(self, x: Any) -> Array:
        # `jnp.linalg.eigh` returns NaN for a few matrices on a GPU, and such a chain would never move again.
        return eigh(self.hopping(self.params, x))[0]

    def _occupation(self, levels: Array) -> Array:
        return jax.nn.sigmoid(-self.beta * (levels - self.mu))

    def log_probability(self, x: Any) -> Array:
        """Logarithm of the weight of `x`, not normalized."""
        fermions = jnp.sum(jnp.logaddexp(0, -self.beta * (self._levels(x) - self.mu)))
        return self.species * fermions - self.beta * self.potential(self.params, x)

    def moments(self, x: Any, y: Any = None) -> dict[str, Array]:
        r"""`G[i, j]` is $\langle c_i^\dagger c_j\rangle$ of one species at fixed field `x`."""
        h = self.hopping(self.params, x)
        return {"G": symmetric_function(self._occupation, h)[1].T}

    def energy(self, x: Any) -> Array:
        """Energy of field and fermions at fixed `x`, without the term of the chemical potential."""
        levels = self._levels(x)
        return self.species * jnp.sum(levels * self._occupation(levels)) + self.potential(self.params, x)

    def number(self, x: Any) -> Array:
        """Mean number of fermions of all species at fixed `x`."""
        return self.species * jnp.sum(self._occupation(self._levels(x)))
