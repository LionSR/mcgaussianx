r"""Gauged Gaussian projected entangled pair states without matter.

Every site holds a Gaussian state of virtual fermions on its legs, and the two ends of a link are projected onto pairs
that the link variable joins (Zohar, Burrello, Wahl and Cirac, arXiv:1507.08837; Zohar and Cirac, arXiv:1710.11013).
At fixed links the contraction is one determinant, so the links can be sampled without a sign.
"""

from dataclasses import dataclass
from functools import cached_property
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.geometry import forward_laplacian
from gaussianx.vqs.conditional import Amplitude
from jax import Array

from ..moves import Move
from .lattice import GaugeLattice

__all__ = ["GaussianPEPS", "PEPSSweep"]


@dataclass(frozen=True)
class GaussianPEPS:
    r"""$\Psi(U)=\det\big(1-(T\otimes1)\,L(U)\big)$, with the same real symmetric matrix $T$ on every site.

    A site has two legs per axis, each with `copies` virtual modes in the fundamental representation and as many in its
    conjugate. $T$ pairs the one with the other and is the identity in the colors, which is Gauss's law without charges.
    $L(U)$ joins the leg of `x` that points along `e` to the leg of `x + e` that points back, with $U_{x,e}$ one way
    and $U_{x,e}^\dagger$ the other. Hence $\ln\Psi=-\sum_n\frac1n\mathrm{tr}\,(TL)^n$ is a sum over closed loops, and at $T=0$ the
    state is the one without electric field. It is real for a real symmetric $T$, but may change its sign.
    """

    lattice: GaugeLattice
    copies: int = 1

    def __post_init__(self):
        if not self.lattice.periodic:
            raise ValueError("GaussianPEPS needs a periodic lattice.")

    @property
    def legs(self) -> int:
        """Number of legs of a site times `copies`."""
        return 2 * self.lattice.dimension * self.copies

    def _blocks(self, U: Array) -> Array:
        """$L$ between the leg at `x` and the one at the far end of a link with the matrix `U`, for all copies and colors."""
        zero = jnp.zeros_like(U)
        return jnp.kron(jnp.block([[zero, U], [U.conj().T, zero]]), jnp.eye(self.copies, dtype=U.dtype))

    @cached_property
    def ends(self) -> np.ndarray:
        """Numbers of the modes that every link joins, in the order of `_blocks`: ends, colors, copies."""
        d, c, colors = self.lattice.dimension, self.copies, self.lattice.group.colors
        axis = np.repeat(np.arange(d), self.lattice.n_sites)[:, None]
        leg = axis + d * np.arange(2)  # the first d legs of a site point forward
        site = self.lattice.links
        number = (site * 2 * d + leg)[:, :, None, None] * c * colors
        number = number + np.arange(colors)[:, None] + colors * np.arange(c)
        return number.reshape(self.lattice.n_links, -1)

    def _hopping(self, theta: Array) -> Array:
        """The matrix $L$."""
        blocks = jax.vmap(lambda u: self._blocks(self.lattice.group.matrix(u)))(theta)
        n = self.lattice.n_sites * self.legs * self.lattice.group.colors
        return jnp.zeros((n, n), blocks.dtype).at[self.ends[:, :, None], self.ends[:, None, :]].add(blocks)

    def _times_pairs(self, params: dict, matrix: Array) -> Array:
        r"""$(T\otimes1)$ times a matrix."""
        T = (params["T"] + params["T"].T) / 2
        rows = matrix.reshape(self.lattice.n_sites, self.legs, self.lattice.group.colors, -1)
        return jnp.einsum("lm,xman->xlan", T, rows).reshape(matrix.shape)

    def log_psi(self, params: dict, theta: Array) -> Array:
        r"""$\ln|\Psi|$ for one configuration of the links."""
        L = self._hopping(theta)
        return jnp.linalg.slogdet(jnp.eye(len(L)) - self._times_pairs(params, L))[1]

    def propagator(self, params: dict, theta: Array) -> Array:
        r"""$S=(1-TL)^{-1}T$. If $L$ changes by $\Delta$, $\Psi$ is multiplied by $\det(1-S\Delta)$, where only the modes of $\Delta$ matter."""
        L = self._hopping(theta)
        one = jnp.eye(len(L), dtype=L.dtype)
        return jnp.linalg.solve(one - self._times_pairs(params, L), self._times_pairs(params, one))

    def change(self, old: Array, new: Array) -> Array:
        r"""$\Delta$ on the modes of one link."""
        matrix = self.lattice.group.matrix
        return self._blocks(matrix(new) - matrix(old))

    def derivatives(self, params: dict, theta: Array) -> tuple[Array, Array]:
        r"""First derivatives of $\ln|\Psi|$ along every link and the sum of the second ones, from one inverse."""
        S = self.propagator(params, theta)
        near = S[self.ends[:, :, None], self.ends[:, None, :]]
        group = self.lattice.group

        def along(link, S):
            def moved(s):
                delta = self.change(link, group.displace(link, s))
                return jnp.linalg.slogdet(jnp.eye(len(S)) - S @ delta)[1]

            ones = jnp.ones(group.dimension, theta.dtype)
            _, first, second = forward_laplacian(moved, 0 * ones, ones)
            return first, second

        first, second = jax.vmap(along)(theta, near)
        return first.ravel(), jnp.sum(second)

    def state(self, corner: float = 0.3, key: Array | None = None) -> Amplitude:
        """A state whose loops turn with the amplitude `corner`. `key` adds small random numbers, which `copies` need to differ.

        A plaquette has one corner between two legs that point forward. Its sign is negative and cancels the sign of the
        fermion loop, so that the state prefers links without flux. With equal signs it prefers the flux pi.
        """
        d, c = self.lattice.dimension, self.copies
        axis = jnp.tile(jnp.repeat(jnp.arange(d), c), 2)
        copy = jnp.tile(jnp.arange(c), 2 * d)
        forward = jnp.arange(self.legs) < d * c
        sign = jnp.where(forward[:, None] & forward, -1.0, 1.0)
        T = corner * sign * (axis[:, None] != axis) * (copy[:, None] == copy)
        if key is not None:
            T = T + 0.03 * jax.random.normal(key, T.shape)
        return Amplitude({"T": T}, self.log_psi)


def peps_of(state: Amplitude) -> GaussianPEPS | None:
    """The `GaussianPEPS` whose `log_psi` the state evaluates, or `None`."""
    model = getattr(state.log_psi, "__self__", None)
    return model if isinstance(model, GaussianPEPS) else None


@dataclass(frozen=True, eq=False)
class PEPSSweep:
    """`repeat` sweeps over the links of a `GaussianPEPS`, for `Metropolis`.

    `move` proposes a new value for one link at a time. Its probability needs a determinant of the size of the modes of
    the link, and an accepted one is a low-rank update of `GaussianPEPS.propagator`, which is computed anew for every sweep.
    """

    move: Move
    repeat: int = 1
    on: None = None

    def validate(self, state: Any, x: Any) -> None:
        """Raise an error for any other state."""
        if peps_of(state) is None:
            raise ValueError("PEPSSweep needs a state of GaussianPEPS.")

    def advance(self, state: Amplitude, scale: Array, x: Array, log_p: Array, key: Array):
        """Sweep one chain; return the position, its log-probability and the acceptance."""
        peps = peps_of(state)
        ends = jnp.asarray(peps.ends)

        def attempt(carry, inputs):
            x, log_p, S = carry
            link, key = inputs
            propose_key, accept_key = jax.random.split(key)
            new, correction = self.move.propose(propose_key, x[link][None], scale, None)
            modes = ends[link]
            delta = peps.change(x[link], new[0])
            ratio = jnp.eye(len(modes)) - S[modes][:, modes] @ delta
            change = 2 * jnp.linalg.slogdet(ratio)[1]
            accept = -jax.random.exponential(accept_key, (), log_p.dtype) < change + correction
            update = jnp.where(accept, delta @ jnp.linalg.solve(ratio, S[modes]), 0)
            x = x.at[link].set(jnp.where(accept, new[0], x[link]))
            return (x, log_p + jnp.where(accept, change, 0), S + S[:, modes] @ update), accept

        def sweep(carry, key):
            x, log_p = carry
            inputs = jnp.arange(len(x)), jax.random.split(key, len(x))
            (x, log_p, _), accepted = jax.lax.scan(attempt, (x, log_p, peps.propagator(state.params, x)), inputs)
            return (x, log_p), jnp.mean(accepted.astype(log_p.dtype))

        (x, log_p), rates = jax.lax.scan(sweep, (x, log_p), jax.random.split(key, self.repeat))
        return x, log_p, jnp.mean(rates)
