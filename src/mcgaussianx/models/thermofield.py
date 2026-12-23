"""Purified thermal states of fermions with configuration-dependent pair orbitals."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from gaussianx.gaussian.fermion_overlap import slog_minor
from jax import Array

from .base import Model, complex_log, init_network


@dataclass(frozen=True, eq=False)
class NeuralThermofield(Model):
    r"""Purified thermal state of spinful fermions with configuration-dependent pair orbitals.

    $$
    \langle x,\tilde y|\psi\rangle=\prod_\sigma\det\!\left[\varphi_\sigma+a_\sigma(x,\tilde y)\right]_{x_\sigma,\tilde y_\sigma}
    $$

    The space is `fermions(2 * n_sites, ...)`: in each spin block the physical sites $x$
    come first and the auxiliary sites $\tilde y$ second. Observables act on the physical
    sites only. For $a=0$ and $\varphi=e^{-\beta h/2}$ the reduced state is
    $e^{-\beta c^\dagger hc}$, in the ensemble selected by the sampled configurations
    (arXiv:2512.04663, Eqs. 5-9, without the Jastrow factor), up to a sign fixed by the
    particle numbers. `pairs` has shape
    `(2, n_sites, n_sites)`, down first. The network maps occupations
    `(batch, 4 * n_sites)` to `(batch, 2 * n_sites**2)` numbers.
    """

    pairs: Array
    network: Any

    def init(self, rngs, x, **_) -> dict:
        """Initialize the network and copy the reference pair orbitals."""
        return {"params": {"pairs": self.pairs, "network": init_network(self.network, rngs, x)}}

    def _log_value(self, params: dict, x: Array) -> Array:
        a = self.network.apply({"params": params["network"]}, x)
        phi = params["pairs"] + a.reshape(-1, *self.pairs.shape)
        layers = x.reshape(len(x), 2, 2, -1)  # spin, layer, site
        phase, logabs = jax.vmap(jax.vmap(slog_minor))(phi, layers[:, :, 0], layers[:, :, 1])
        return jnp.sum(complex_log(phase, logabs), axis=-1)
