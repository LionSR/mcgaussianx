"""Projection of a wavefunction on a one-dimensional representation of a symmetry group."""

from collections.abc import Iterable
from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.scipy.special import logsumexp
from numpy.typing import ArrayLike

from .base import Model


@dataclass(frozen=True, eq=False)
class SymmetryProjected(Model):
    r"""Sum of a fermionic `model` over a group of orbital permutations, with real characters.

    $$
    \langle n|P\psi\rangle=\sum_g\chi_g\,\langle n|U_g|\psi\rangle,\qquad U_gc_i^\dagger U_g^\dagger=c_{g(i)}^\dagger
    $$

    `permutations[g, i]` is the orbital $g(i)$ and `characters[g]` is $\chi_g=\pm1$. The set must be a
    group, as `from_generators` ensures. $P$ is not normalized. One amplitude costs as many amplitudes
    of `model` as the group has elements.
    """

    model: Model
    permutations: np.ndarray
    characters: np.ndarray

    @classmethod
    def from_generators(cls, model: Model, generators: Iterable[tuple[ArrayLike, int]]) -> "SymmetryProjected":
        """Projection on the states that every permutation of `generators` multiplies by its eigenvalue 1 or -1."""
        generators = [(np.asarray(g), int(value)) for g, value in generators]
        size = len(generators[0][0])
        group = {tuple(range(size)): 1}
        pending = list(group)
        while pending:
            h = pending.pop()
            for g, value in generators:
                product, character = tuple(g[list(h)].tolist()), value * group[h]
                if product not in group:
                    group[product] = character
                    pending.append(product)
                elif group[product] != character:
                    raise ValueError("no one-dimensional representation has these eigenvalues")
        return cls(model, np.array(list(group)), np.array(list(group.values())))

    def init(self, rngs, x, **options) -> dict:
        """Initialize `model`."""
        return self.model.init(rngs, x, **options)

    def _log_value(self, params: dict, x: Array) -> Array:
        p = np.asarray(self.permutations)
        # The sum contains the inverse of every element, which has the same real character.
        images = x[:, p]
        # Reordering the creation operators exchanges each occupied pair i < j with p[i] > p[j].
        crossed = np.triu(p[:, :, None] > p[:, None]).astype(np.int32)
        n = images.astype(jnp.int32)
        odd = jnp.einsum("agi,gij,agj->ag", n, crossed, n) % 2
        logs = self.model._log_value(params, images.reshape(-1, x.shape[1])).reshape(odd.shape)
        signs = jnp.where(odd == 1, -1, 1) * np.asarray(self.characters)
        # The sum can be negative even if every amplitude of the model is positive and given by a real logarithm.
        return logsumexp(logs.astype(jnp.result_type(logs, 1j)), b=signs, axis=1)
