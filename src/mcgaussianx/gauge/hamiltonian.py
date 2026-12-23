"""The Kogut-Susskind Hamiltonian."""

from dataclasses import dataclass, field
from typing import ClassVar

import jax
import jax.numpy as jnp
from gaussianx.vqs.conditional import Between, Conditional
from jax import Array

from .electric import laplacian
from .lattice import GaugeLattice

__all__ = ["KogutSusskind"]


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class KogutSusskind:
    r"""Kogut-Susskind Hamiltonian of staggered fermions of several species $\alpha$.

    $$
    H=\frac{g^2}{2}\sum_lE_l^2+g_m\sum_p\Big(1-\frac1N\mathrm{Re\,tr}\,U_p\Big)
    -t\sum_{x,e,\alpha}(\psi^\dagger_{x\alpha}U_{x,e}\psi_{x+e,\alpha}+\mathrm{h.c.})+\sum_{x\alpha}(m(-1)^x+\mu_\alpha)n_{x\alpha}.
    $$

    The fermions have $N$ colors, 1 for compact QED and 2 for SU(2). $E_l^2$ is the squared charge or the
    Casimir operator $j(j+1)$. This is an operator for `gaussianx.operator.local` and `minimize`, for states of `GaugeMatter`.
    """

    lattice: GaugeLattice = field(metadata={"static": True})
    g2: Array
    magnetic: Array
    t: Array
    mass: Array
    mu: Array
    """One chemical potential per species."""
    hermitian: ClassVar[bool] = True

    @property
    def longest_step(self) -> Array:
        r"""Longest stable step $\tau$ of `minimize(..., natural=True)` with `optax.sgd(tau)` at strong coupling.

        A step multiplies an excitation of energy $\epsilon$ by $1-\tau\epsilon$, which grows for $\tau>2/\epsilon$.
        The largest electric energy that $\Psi_G$ describes is that of two loops around one plaquette.
        """
        return 1 / (self.g2 * self.lattice.group.pair_casimir)

    def densities(self, state: Conditional | Between, theta: Array) -> dict[str, Array]:
        """Energy at fixed angles by terms, whose entries sum to `local`.

        The entries are complex. For a single state only `electric` has an imaginary part, whose mean is zero.
        `electric` is one number, `magnetic` has one
        entry per plaquette, `hopping` one per link and `onsite` one per site.
        """
        n, c = self.lattice.n_sites, self.lattice.group.colors
        moments = [m["G"].reshape(n, c, n, c) for m in state.moments(theta, theta)]
        i, j = self.lattice.links.T
        U = self.lattice.group.matrix(theta)
        density = jnp.stack([jnp.einsum("xaxa->x", G) for G in moments])
        # The two directions of a hop are conjugates of each other only if the bra is the ket.
        hops = [U * G[i, :, j, :] + (U.conj() * jnp.matrix_transpose(G[j, :, i, :])) for G in moments]
        return {
            "electric": -self.g2 / 2 * laplacian(state, theta),
            "magnetic": self.magnetic * (1 - self.lattice.plaquette_traces(theta).real),
            "hopping": -self.t * sum(jnp.sum(v, axis=(-2, -1)) for v in hops),
            "onsite": jnp.sum((self.mass * self.lattice.signs + self.mu[:, None]) * density, axis=0),
        }

    def local(self, state: Conditional | Between, theta: Array) -> Array:
        """Local energy at `theta`."""
        return sum(jnp.sum(v) for v in self.densities(state, theta).values())
