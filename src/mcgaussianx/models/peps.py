"""Gaussian tensor networks with configuration-dependent tensors."""

from dataclasses import dataclass
from typing import Any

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

    The network maps occupations of shape `(batch, n_physical * n_sites)` to the independent
    entries of the pairing matrices, shape `(batch, n_sites, m * (m - 1) / 2)` with $m$
    modes per site. The state is Gaussian only for constant $Z_s$. Since a network
    acting locally on the lattice fixes a number of parameters that does not depend on
    its size, `replace(model, contraction=...)` evaluates the same parameters on a
    larger lattice. Defined for even particle numbers.
    """

    contraction: GaussianNetwork
    network: Any

    @classmethod
    def square(
        cls, shape: tuple[int, int], n_virtual: int, network: Any, *, n_physical: int = 2, delay: int = 1, **options
    ) -> "NeuralGaussianPEPS":
        """Fermions on a square lattice with `n_virtual` modes per bond.

        The occupations are those of the first physical mode on all sites, then of the second, and so on:
        down and up for spin-1/2 fermions. With `n_physical=4` these are the physical and the auxiliary
        down mode, and the same for up, as in `NeuralThermofield`.

        `delay` and the other options are those of `gaussianx.gaussian.network.GaussianNetwork`, except that
        `delay` is 1 by default.
        """
        n = shape[0] * shape[1]
        order = np.arange(n_physical * n).reshape(n_physical, n).T
        return cls(
            square_lattice_network(shape, n_virtual, n_physical=n_physical, order=order, delay=delay, **options),
            network,
        )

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
        return complex_log(*plan.slog_amplitude(Z, n))
