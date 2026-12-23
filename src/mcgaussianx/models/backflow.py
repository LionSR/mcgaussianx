"""Slater determinants whose orbitals depend on the configuration."""

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from gaussianx.vqs.occupations import log_slater
from gaussianx.vqs.slater import SpinSlater
from jax import Array

from .base import Model, init_network, to_dict


@dataclass(frozen=True, eq=False)
class NeuralBackflow(Model):
    r"""Slater determinants with configuration-dependent orbitals.

    $$
    \langle n|\psi\rangle=\prod_{\sigma}\det\!\left[W_\sigma+a_\sigma(n)\right]_{I_\sigma(n),:}
    $$

    The orbitals $W_\sigma$ start from the `SpinSlater` ket `reference`. The network maps
    occupations of shape `(batch, 2 * n_sites)` to $L(N_\downarrow+N_\uparrow)$ numbers
    per row, or to any number of features when `project` is true, in which case a
    linear layer, initially zero, maps them to the orbital corrections. The state is
    Gaussian only for a constant $a_\sigma$.
    """

    reference: SpinSlater
    network: Any
    project: bool = False

    @property
    def _outputs(self) -> int:
        return self.reference.down.size + self.reference.up.size

    def init(self, rngs, x, **_) -> dict:
        """Initialize the network and copy the reference orbitals."""
        network = init_network(self.network, rngs, x)
        row = jnp.reshape(x, (-1, jnp.shape(x)[-1]))[:1]
        size = jax.eval_shape(self.network.apply, {"params": network}, row).size
        params = {**to_dict(self.reference), "network": network}
        if self.project:
            params["projection"] = jnp.zeros((size, self._outputs), self.reference.down.dtype)
        elif size != self._outputs:
            raise ValueError(f"The network returns {size} numbers per configuration, not {self._outputs}.")
        return {"params": params}

    def _log_value(self, params: dict, x: Array) -> Array:
        a = self.network.apply({"params": params["network"]}, x).reshape(len(x), -1)
        if self.project:
            a = a @ params["projection"]
        down, up = params["down"], params["up"]
        a_down, a_up = jnp.split(a, [down.size], axis=-1)
        n_down, n_up = jnp.split(x.astype(jnp.int32), 2, axis=-1)
        return log_slater(down + a_down.reshape(-1, *down.shape), n_down) + log_slater(
            up + a_up.reshape(-1, *up.shape), n_up
        )
