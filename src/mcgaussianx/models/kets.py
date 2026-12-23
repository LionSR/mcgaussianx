"""States of `gaussianx` as models whose parameters are their own arrays."""

import copy
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from gaussianx.vqs.composite import NonGaussian
from gaussianx.vqs.occupations import log_amplitude, sample
from gaussianx.vqs.slater import SpinSlater
from jax import Array

from .base import Model, from_dict, to_dict


def _orthonormal(ket: Any) -> Any:
    """The same state up to its norm, with orthonormal orbitals."""
    if isinstance(ket, NonGaussian):
        return copy.replace(ket, reference=_orthonormal(ket.reference))
    if isinstance(ket, SpinSlater):
        return ket.retract()
    return ket


@dataclass(frozen=True, eq=False)
class KetModel(Model):
    r"""A `gaussianx` ket as a NetKet model.

    The variational parameters are the arrays of `initial`. Orbital frames are
    not kept orthonormal during an optimization, since NetKet normalizes by
    sampling; call `ket` and then `orthonormalize` or `retract` where a normalized
    state is needed.
    """

    initial: Any
    n_particles: int | None = None

    def init(self, rngs, x, **_) -> dict:
        """Return the arrays of the initial ket as parameters."""
        return {"params": to_dict(self.initial)}

    def ket(self, params: dict[str, Array]) -> Any:
        """Rebuild the `gaussianx` ket from variational parameters."""
        return from_dict(self.initial, params)

    def _log_value(self, params: dict, x: Array) -> Array:
        return log_amplitude(self.ket(params), x, n_particles=self.n_particles)

    def sample(self, params: dict[str, Array], key: Array, n_samples: int) -> Array:
        """Independent configurations, for `perfect_sampler`."""
        return sample(_orthonormal(self.ket(params)), key, n_samples)[0]


@dataclass(frozen=True, eq=False)
class KernelModel(Model):
    r"""A state with a reduced kernel $K(x,y)$ as a NetKet model.

    On configurations `x` the model returns $\ln K(x,x)$, to be sampled with
    `machine_pow=1`. With `doubled=True` it takes pairs $(x,y)$ and returns
    $\ln K(x,y)$, the convention of NetKet's mixed states. That kernel is the density
    matrix only if no register was traced out. Works for discrete and continuous $x$.
    """

    initial: Any
    doubled: bool = False

    def init(self, rngs, x, **_) -> dict:
        """Return the arrays of the initial state as parameters."""
        return {"params": to_dict(self.initial)}

    def state(self, params: dict[str, Array]) -> Any:
        """Rebuild the `gaussianx` state from variational parameters."""
        return from_dict(self.initial, params)

    def _log_value(self, params: dict, x: Array) -> Array:
        state = self.state(params)
        if self.doubled:
            return jax.vmap(state.log_kernel)(*jnp.split(x, 2, axis=-1))
        return jax.vmap(state.log_probability)(x)

    def sample(self, params: dict[str, Array], key: Array, n_samples: int) -> Array:
        """Independent configurations of a state that has `sample`, for `perfect_sampler`."""
        return jax.vmap(self.state(params).sample)(jax.random.split(key, n_samples))
