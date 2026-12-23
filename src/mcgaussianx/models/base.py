"""The calling convention shared by all models, which is also that of NetKet and Flax."""

from abc import ABC, abstractmethod
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array


def complex_log(sign: Array, logabs: Array) -> Array:
    """Logarithm of `sign * exp(logabs)`."""
    return logabs + jnp.log(sign.astype(jnp.result_type(logabs, 1j)))


def to_dict(ket: Any) -> dict[str, Array]:
    """Name every array of a ket by its path, so that checkpoints need no custom node type."""
    leaves = jax.tree_util.tree_flatten_with_path(ket)[0]
    return {jax.tree_util.keystr(path, simple=True, separator="_"): jnp.asarray(x) for path, x in leaves}


def from_dict(template: Any, params: dict[str, Array]) -> Any:
    """Rebuild an object with the tree of `template` from the arrays named by `to_dict`."""
    # A flat dictionary changes its key order under jax.tree operations.
    return jax.tree.unflatten(jax.tree.structure(template), [params[name] for name in to_dict(template)])


def init_network(network: Any, rngs: Any, x: Array) -> dict:
    """Parameters of a network for configurations like `x`."""
    key = rngs["params"] if isinstance(rngs, dict) else rngs
    return network.init(key, jnp.asarray(x).reshape(-1, jnp.shape(x)[-1]))["params"]


class Model(ABC):
    r"""A function of parameters and configurations with the methods `init` and `apply`.

    `log_psi(params, x)` evaluates one configuration, as `gaussianx.vqs.conditional.Amplitude` and
    `mcgaussianx.natural_gradient` expect, so every model also works without NetKet.
    """

    @abstractmethod
    def init(self, rngs: Any, x: Array, **_) -> dict:
        """Initial parameters, under the key `params`."""

    @abstractmethod
    def _log_value(self, params: dict, x: Array) -> Array:
        """Logarithms for configurations of shape `(batch, size)`."""

    def apply(self, variables: dict, x: Array, *, mutable: Any = False, **_) -> Any:
        """Logarithm of the amplitude, or of the kernel, for configurations of shape `(..., size)`."""
        out = self._log_value(variables["params"], x.reshape(-1, x.shape[-1])).reshape(x.shape[:-1])
        return out if mutable is False else (out, {})

    def log_psi(self, params: dict, x: Array) -> Array:
        """Logarithm for one configuration."""
        return self._log_value(params, x[None])[0]
