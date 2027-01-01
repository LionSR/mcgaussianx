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
from gaussianx.gaussian.pfaffian import slogdet
from gaussianx.geometry import forward_laplacian
from gaussianx.vqs.conditional import Amplitude
from jax import Array

from ..lowrank import bordered, delayed
from ..moves import Move
from .lattice import GaugeLattice

__all__ = ["GaussianPEPS", "GaussianPEPSSweep"]


@dataclass(frozen=True)
class GaussianPEPS:
    r"""$\Psi(U)=\det\big(1-(T\otimes1)\,L(U)\big)$, with the same real symmetric matrix $T$ on every site.

    A site has two legs per axis, each with `copies` virtual modes in the fundamental representation and as many in its
    conjugate. $T$ pairs the one with the other and is the identity in the colors, which is Gauss's law without charges.
    $L(U)$ joins the leg of `x` that points along `e` to the leg of `x + e` that points back, with $U_{x,e}$ one way
    and $U_{x,e}^\dagger$ the other. Hence $\ln\Psi=-\sum_n\frac1n\mathrm{tr}\,(TL)^n$ is a sum over closed loops, and at $T=0$ the
    state is the one without electric field. It is real for a real symmetric $T$, but may change its sign.

    Every link joins an even to an odd site. The modes of the odd sites are therefore eliminated exactly, and with
    $D=L_{eo}(T\otimes1)L_{oe}$ the determinant is that of $1-(T\otimes1)D$ on the even sites, where $D$ has one block per odd site.
    """

    lattice: GaugeLattice
    copies: int = 1

    def __post_init__(self):
        if not self.lattice.periodic or any(n % 2 for n in self.lattice.shape):
            raise ValueError("GaussianPEPS needs a periodic lattice with even lengths.")

    @property
    def legs(self) -> int:
        """Number of legs of a site times `copies`."""
        return 2 * self.lattice.dimension * self.copies

    @cached_property
    def places(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """The odd site of every link and the leg there, the link of every leg of the odd sites, and the even modes it reaches.

        The first d legs of a site point forward. The modes are ordered by legs, copies and colors.
        """
        lattice, d = self.lattice, self.lattice.dimension
        parity = np.stack(np.unravel_index(np.arange(lattice.n_sites), lattice.shape)).sum(0) % 2
        number = np.where(parity, np.cumsum(parity), np.cumsum(1 - parity)) - 1  # within the sites of the same parity
        axis = np.repeat(np.arange(d), lattice.n_sites)
        ends, legs = lattice.links, np.stack([axis, axis + d], axis=1)
        every = np.arange(lattice.n_links)
        odd = parity[ends[:, 1]]  # which end is the odd one
        site, leg = number[ends[every, odd]], legs[every, odd]
        links = np.zeros((lattice.n_sites // 2, 2 * d), int)
        links[site, leg] = every
        reached = number[ends[every, 1 - odd]] * 2 * d + legs[every, 1 - odd]
        modes = reached[links][:, :, None] * self._modes_of_leg + np.arange(self._modes_of_leg)
        return site, leg, links, modes.reshape(len(links), -1)

    @property
    def _modes_of_leg(self) -> int:
        return self.copies * self.lattice.group.colors

    def _inward(self, U: Array, forward: Array) -> Array:
        """The matrix of $L$ from the odd to the even end of a link with the matrix `U`, which points from the odd one if `forward`."""
        return jnp.where(forward, U.conj().T, U)

    def _pairs(self, params: dict) -> Array:
        """$T$ with the axes leg, copy, leg, copy."""
        d = 2 * self.lattice.dimension
        return ((params["T"] + params["T"].T) / 2).reshape(d, self.copies, d, self.copies)

    def _around(self, theta: Array, links: Array) -> Array:
        """The matrices `_inward` of the links of one odd site."""
        forward = jnp.arange(len(links)) < self.lattice.dimension
        return jax.vmap(lambda u, f: self._inward(self.lattice.group.matrix(u), f))(theta[links], forward)

    def _system(self, params: dict, theta: Array) -> tuple[Array, Array]:
        r"""$1-(T\otimes1)D$ and $T\otimes1$ on the even sites."""
        _, _, links, modes = self.places
        colors, half = self.lattice.group.colors, self.lattice.n_sites // 2
        V = jax.vmap(lambda around: self._around(theta, around))(jnp.asarray(links))
        D = jnp.einsum("acbe,xaik,xbjk->xacibej", self._pairs(params), V, V.conj())
        n = modes.size
        D = jnp.zeros((n, n), D.dtype).at[modes[:, :, None], modes[:, None, :]].add(D.reshape(half, modes.shape[1], -1))
        T = self._pairs(params).reshape(self.legs, self.legs)
        product = jnp.einsum("lm,xman->xlan", T, D.reshape(half, self.legs, colors, n)).reshape(n, n)
        return jnp.eye(n) - product, jnp.kron(jnp.eye(half), jnp.kron(T, jnp.eye(colors))).astype(D.dtype)

    def log_psi(self, params: dict, theta: Array) -> Array:
        r"""$\ln|\Psi|$ for one configuration of the links."""
        return slogdet(self._system(params, theta)[0])[1]

    def propagator(self, params: dict, theta: Array) -> Array:
        r"""$S=(1-TD)^{-1}T$ on the even sites, which is Hermitian."""
        matrix, T = self._system(params, theta)
        return slogdet(matrix, return_inv=True)[2] @ T

    def change(self, params: dict, theta: Array, link: Array, new: Array) -> Array:
        r"""$Z$ on the even modes that the odd site of `link` reaches, if this link becomes `new`.

        The change of $D$ is $ZJZ^\dagger$ with $J=\begin{pmatrix}0&1\\1&0\end{pmatrix}$, since only the row and the column of one leg change. The first
        half of $Z$ selects this leg. The block of $D$ between the leg and itself does not contain the link.
        """
        site, leg, links, _ = (jnp.asarray(v) for v in self.places)
        leg = leg[link]
        V = self._around(theta, links[site[link]])
        matrix = self.lattice.group.matrix
        delta = self._inward(matrix(new) - matrix(theta[link]), leg < self.lattice.dimension)
        others = jnp.arange(len(V)) != leg
        G = jnp.einsum("b,bcf,bik,jk->bcifj", others, self._pairs(params)[:, :, leg], V, delta.conj())
        size = self._modes_of_leg
        first = jnp.kron((~others).astype(V.dtype)[:, None], jnp.eye(size))
        return jnp.concatenate([first, G.reshape(len(first), size)], axis=1)

    def core(self, S: Array, Z: Array) -> Array:
        r"""$J-Z^\dagger SZ$ for $S$ on the modes of `Z`. Its determinant is, up to a sign, the ratio of the new and the old $\Psi$."""
        half = Z.shape[1] // 2
        return jnp.roll(jnp.eye(2 * half), half, axis=0) - Z.conj().T @ S @ Z

    def derivatives(self, params: dict, theta: Array) -> tuple[Array, Array]:
        r"""First derivatives of $\ln|\Psi|$ along every link and the sum of the second ones, from one inverse."""
        S = self.propagator(params, theta)
        site, _, _, modes = self.places
        near = S[modes[:, :, None], modes[:, None, :]]
        group = self.lattice.group

        def along(link):
            def moved(s):
                Z = self.change(params, theta, link, group.displace(theta[link], s))
                return jnp.linalg.slogdet(self.core(near[jnp.asarray(site)[link]], Z))[1]

            ones = jnp.ones(group.dimension, theta.dtype)
            _, first, second = forward_laplacian(moved, 0 * ones, ones)
            return first, second

        first, second = jax.vmap(along)(jnp.arange(len(theta)))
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
class GaussianPEPSSweep:
    """`repeat` sweeps over the links of a `GaussianPEPS`, for `Metropolis`.

    `move` proposes a new value for one link at a time. Its probability needs a determinant of the size of two legs, and
    the block of `GaussianPEPS.propagator` for one odd site. The links of a site change only its block of $D$. So they
    are visited together, and the whole propagator is updated by `delayed` after a group of sites. It is computed anew
    for every call, not for every sweep.
    """

    move: Move
    repeat: int = 1
    on: None = None

    def validate(self, state: Any, x: Any) -> None:
        """Raise an error for any other state."""
        if peps_of(state) is None:
            raise ValueError("GaussianPEPSSweep needs a state of GaussianPEPS.")

    def advance(self, state: Amplitude, scale: Array, x: Array, log_p: Array, key: Array):
        """Sweep one chain; return the position, its log-probability and the acceptance."""
        peps = peps_of(state)
        _, _, links, modes = (jnp.asarray(v) for v in peps.places)
        count, size = modes.shape
        group = min((k for k in range(1, count + 1) if count % k == 0), key=lambda k: abs(k - count**0.5))

        def attempt(carry, inputs):
            x, log_p, block = carry
            link, key = inputs
            propose_key, accept_key = jax.random.split(key)
            new, correction = self.move.propose(propose_key, x[link][None], scale, None)
            Z = peps.change(state.params, x, link, new[0])
            core = peps.core(block[:size, :size], Z)
            change = 2 * jnp.linalg.slogdet(core)[1]
            accept = -jax.random.exponential(accept_key, (), log_p.dtype) < change + correction
            SZ = block[:, :size] @ Z
            update = jnp.where(accept, jnp.linalg.solve(core, SZ.conj().T), 0)
            x = x.at[link].set(jnp.where(accept, new[0], x[link]))
            return (x, log_p + jnp.where(accept, change, 0), block + SZ @ update), accept

        def visit(carry, inputs):
            """All links of one odd site, with the update of the propagator in the corner of the bordered block."""
            x, log_p, S = carry
            place, around, keys = inputs
            columns, rows = S[:, :, place], S[:, place]
            start = x, log_p, bordered(columns[0, place])
            (x, log_p, block), accepted = jax.lax.scan(attempt, start, (around, keys))
            return (x, log_p, S + (columns @ block[size:, size:]) @ rows), accepted

        def sweep(carry, key):
            carry, accepted = delayed(visit, carry, (modes, links, jax.random.split(key, links.shape)), (group,))
            return carry, jnp.mean(accepted.astype(log_p.dtype))

        start = x, log_p, peps.propagator(state.params, x)[None]
        # As in `LocalSweep`, the default precision of products on recent GPUs is too low for accumulated updates.
        with jax.default_matmul_precision("highest"):
            (x, log_p, _), rates = jax.lax.scan(sweep, start, jax.random.split(key, self.repeat))
        return x, log_p, jnp.mean(rates)
