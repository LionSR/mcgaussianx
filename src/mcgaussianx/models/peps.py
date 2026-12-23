"""Gaussian tensor networks with configuration-dependent tensors."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.gaussian.network import GaussianNetwork, square_lattice_network
from jax import Array

from .base import Model, complex_log, init_network


@dataclass(frozen=True, eq=False)
class NeuralGaussianPEPS(Model):
    r"""Gaussian projected entangled-pair state with configuration-dependent local tensors.

    $$
    \langle n|\psi\rangle=\langle n|\langle\Omega|\bigotimes_s|Z_s(n)\rangle
    $$

    The network maps occupations of shape `(batch, 2 * n_sites)` to the independent
    entries of the pairing matrices, shape `(batch, n_sites, m * (m - 1) / 2)` with $m$
    modes per site. The state is Gaussian only for constant $Z_s$. Since a network
    acting locally on the lattice fixes a number of parameters that does not depend on
    its size, `replace(model, contraction=...)` evaluates the same parameters on a
    larger lattice. Defined for even particle numbers.
    """

    contraction: GaussianNetwork
    network: Any

    @classmethod
    def square(cls, shape: tuple[int, int], n_virtual: int, network: Any, **options) -> "NeuralGaussianPEPS":
        """Spin-1/2 fermions on a square lattice with `n_virtual` modes per bond."""
        n = shape[0] * shape[1]
        order = np.stack((np.arange(n), n + np.arange(n)), axis=1)  # down orbitals first
        return cls(square_lattice_network(shape, n_virtual, order=order, **options), network)

    def init(self, rngs, x, **_) -> dict:
        """Initialize the network."""
        return {"params": init_network(self.network, rngs, x)}

    def _log_value(self, params: dict, x: Array) -> Array:
        plan = self.contraction
        m = plan.n_physical + plan.n_virtual
        entries = self.network.apply({"params": params}, x)
        i, j = np.triu_indices(m, 1)
        Z = jnp.zeros((len(x), plan.n_sites, m, m), entries.dtype)
        Z = Z.at[..., i, j].set(entries).at[..., j, i].set(-entries)
        n = x.astype(jnp.int32).reshape(len(x), plan.n_physical, plan.n_sites).swapaxes(1, 2)
        return complex_log(*jax.vmap(plan.slog_amplitude)(Z, n))
