"""Links, plaquettes and closed lines of a rectangular lattice in two or more dimensions."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property, reduce
from itertools import combinations, product

import jax.numpy as jnp
import numpy as np
from jax import Array

from .groups import SU2, SU3, U1

__all__ = ["GaugeLattice"]


@dataclass(frozen=True)
class GaugeLattice:
    """Rectangular lattice with an element of `group` on every link, `theta` of shape `(n_links, *group.link_shape)`.

    The length of `shape` is the number of dimensions, two or more. Links are ordered by their axis, then by their first
    site, and plaquettes by their plane in `planes`, then by their corner.
    Sites count along the last axis first, and the colors of one site are adjacent. The matrix of a link
    belongs to a hop from the second to the first site of its row in `links`.
    """

    shape: tuple[int, ...]
    periodic: bool = True
    group: U1 | SU2 | SU3 = U1()
    staggered: bool = False
    """Give the fermions the signs of staggered fermions, whose product around every plaquette is -1.

    For U(1) and SU(2) the signs can be absorbed into the links instead, which changes the sign of every plaquette.
    """

    def __post_init__(self):
        if len(self.shape) < 2:
            raise ValueError("The lattice needs at least two dimensions.")
        if self.staggered:
            self._check_staggered()

    def _check_staggered(self) -> None:
        if self.periodic and any(n % 2 for n in self.shape[:-1]):
            raise ValueError("Staggered signs need an even size along every axis but the last.")

    @property
    def dimension(self) -> int:
        """Number of dimensions of space."""
        return len(self.shape)

    @property
    def planes(self) -> list[tuple[int, int]]:
        """Pairs of axes, the first smaller than the second."""
        return list(combinations(range(self.dimension), 2))

    @property
    def bound(self) -> float:
        """Bound on the norm of `hopping`, the number of neighbours of a site."""
        return 2.0 * self.dimension

    @cached_property
    def _tables(self) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
        number, links = {}, []
        for axis in range(self.dimension):
            for x in np.ndindex(self.shape):
                if self.periodic or x[axis] + 1 < self.shape[axis]:
                    number[(*x, axis)] = len(links)
                    links.append((self.site(x), self.site(self._next(x, axis))))
        plaquettes = [
            [number[k] for k in ((*x, a), (*self._next(x, a), b), (*self._next(x, b), a), (*x, b))]
            for (a, b), x in product(self.planes, np.ndindex(self.shape))
            if self.periodic or (x[a] + 1 < self.shape[a] and x[b] + 1 < self.shape[b])
        ]
        lines = [
            [number[(*(step * (a == axis) for a in range(self.dimension)), axis)] for step in range(self.shape[axis])]
            for axis in (range(self.dimension) if self.periodic else ())
        ]
        return np.array(links), np.array(plaquettes, dtype=int).reshape(-1, 4), lines

    def _next(self, x: tuple, axis: int) -> tuple:
        return tuple((c + (a == axis)) % n for a, (c, n) in enumerate(zip(x, self.shape, strict=True)))

    def site(self, x: tuple) -> int:
        """Number of the site at the coordinates `x`."""
        return int(np.ravel_multi_index(x, self.shape))

    @property
    def n_sites(self) -> int:
        """Number of sites."""
        return int(np.prod(self.shape))

    @property
    def n_links(self) -> int:
        """Number of links."""
        return len(self.links)

    @property
    def links(self) -> np.ndarray:
        """Pairs of sites (x, x + e), first those along axis 0."""
        return self._tables[0]

    @property
    def plaquettes(self) -> np.ndarray:
        """The four links of every plaquette, of which the last two are traversed backwards."""
        return self._tables[1]

    @cached_property
    def signs(self) -> np.ndarray:
        """Staggered sign of every site, 1 at the origin."""
        return np.array([(-1) ** sum(x) for x in np.ndindex(self.shape)])

    def random(self, key: Array, batch: tuple = ()) -> Array:
        """Independent uniform links."""
        return self.group.random(key, (*batch, self.n_links))

    def uniform(self, sign: int) -> Array:
        """Links 1 and -1 whose product is `sign` around every plaquette, and 1 along the lines through the origin."""
        if sign < 0:
            self._check_staggered()
        return self.group.center(self._staggered_signs if sign < 0 else np.ones(self.n_links))

    @cached_property
    def _staggered_signs(self) -> np.ndarray:
        r"""Signs of the links with the product -1 around every plaquette: $(-1)^{x_0+\dots+x_{a-1}}$ along the axis $a$."""
        x, y = np.moveaxis(np.array(np.unravel_index(self.links, self.shape)), 2, 0)
        before = np.cumsum(x, axis=0) - x
        return (-1.0) ** ((x != y) * before).sum(0)

    @property
    def signs_of_hops(self) -> np.ndarray:
        """The sign that multiplies every link in the hopping of the fermions."""
        return self._staggered_signs if self.staggered else np.ones(self.n_links)

    def hops(self, theta: Array) -> Array:
        """The matrices of the links as the fermions see them, with `signs_of_hops`."""
        U = self.group.matrix(theta)
        return U * jnp.asarray(self.signs_of_hops, theta.dtype)[:, None, None] if self.staggered else U

    def exchanges(self, species: int = 1) -> np.ndarray:
        """Pairs of modes for `mcgaussianx.exchange`, in the order of `KogutSusskind.sampled`.

        They join all colors of neighbouring sites, and the colors of one site. The number of every species is kept.
        """
        c = self.group.colors
        sites = np.unique(np.sort(self.links, axis=1), axis=0)
        bonds = (c * sites[:, None] + np.stack(np.indices((c, c)), -1).reshape(-1, 2)).reshape(-1, 2)
        colors = np.stack(np.triu_indices(c, 1), -1)
        within = (c * np.arange(self.n_sites)[:, None, None] + colors).reshape(-1, 2)
        pairs = np.concatenate((bonds, within))
        return np.concatenate([pairs + s * c * self.n_sites for s in range(species)])

    def shifted(self, axis: int, steps: int) -> np.ndarray:
        """For every site, the one that is `steps` further along `axis` of a periodic lattice."""
        return np.roll(np.arange(self.n_sites).reshape(self.shape), -steps, axis).ravel()

    def strings(self, theta: Array, length: int) -> Array:
        """Matrices of the products of `length` links along every axis from every site, `(dimension, n_sites, colors, colors)`."""
        if not self.periodic:
            raise ValueError("The strings are defined on a periodic lattice.")
        G, strings = self.group, []
        for axis, links in enumerate(theta.reshape(self.dimension, self.n_sites, *self.group.link_shape)):
            strings.append(reduce(G.multiply, [links[self.shifted(axis, k)] for k in range(length)]))
        return G.matrix(jnp.stack(strings))

    def wilson_loops(self, theta: Array, width: int, height: int) -> Array:
        """Traces around all rectangles, divided by the number of colors, of shape `(planes, n_sites)`.

        A rectangle has its corner at a site, `width` links along the first axis of its plane and `height` along the
        second, see `planes`.
        """
        wide, high = self.strings(theta, width), self.strings(theta, height)
        traces = []
        for a, b in self.planes:
            there = wide[a] @ high[b][self.shifted(a, width)]
            back = high[b] @ wide[a][self.shifted(b, height)]
            traces.append(jnp.einsum("xij,xij->x", there, back.conj()) / self.group.colors)
        return jnp.stack(traces)

    def loops(self, theta: Array) -> Array:
        """The product of the four links around every plaquette, from its corner `x` and back."""
        G = self.group
        a, b, c, d = jnp.moveaxis(theta[self.plaquettes], 1, 0)
        return G.multiply(G.multiply(a, b), G.inverse(G.multiply(d, c)))

    def plaquette_traces(self, theta: Array) -> Array:
        r"""$\mathrm{tr}\,U_p$ divided by the number of colors, which is $e^{i\theta_p}$ for U(1)."""
        return self.group.trace(self.loops(theta))

    def line_traces(self, theta: Array) -> Array:
        """The same for the closed lines through the origin, one along every axis; empty for open boundaries."""
        lines = [self.group.trace(reduce(self.group.multiply, [theta[k] for k in line])) for line in self._tables[2]]
        return jnp.stack(lines) if lines else jnp.zeros(0, theta.dtype)

    def lines_through(self, theta: Array) -> Array:
        """Traces of the closed lines along every axis through every site, of shape `(dimension, n_sites)`."""
        if not self.periodic:
            raise ValueError("Closed straight lines need a periodic lattice.")
        grid = theta.reshape(self.dimension, *self.shape, *self.group.link_shape)
        lines = []
        for axis in range(self.dimension):
            trace = self.group.trace(reduce(self.group.multiply, jnp.moveaxis(grid[axis], axis, 0)))
            lines.append(jnp.broadcast_to(jnp.expand_dims(trace, axis), self.shape).ravel())
        return jnp.stack(lines)

    @cached_property
    def cuts(self) -> np.ndarray:
        """One set of links per axis, as rows of zeros and ones, that closes around the torus.

        A common element of the center of the group on all links of a cut, an angle for U(1), -1 for SU(2) and a
        cube root of 1 for SU(3), changes one of the `line_traces` and no plaquette.
        """
        if not self.periodic:
            raise ValueError("Cuts need a periodic lattice.")
        x = np.stack(np.unravel_index(self.links[:, 0], self.shape))
        axis = np.repeat(np.arange(self.dimension), self.n_sites)
        return np.stack([(axis == a) & (x[a] == 0) for a in range(self.dimension)]).astype(float)

    @cached_property
    def flux_quanta(self) -> np.ndarray:
        r"""One row of link angles per plaquette, which add a quantum of flux to the torus.

        The row of the plaquette $p$ raises every flux by $2\pi/N$ and lowers that of $p$ by $2\pi$. The
        fluxes then change by little, but no sequence of small moves leads there (arXiv:2304.05916, App. D).
        """
        if not self.periodic or self.group != U1() or self.dimension != 2:
            raise ValueError("Flux quanta are angles on the links of a periodic U(1) lattice in two dimensions.")
        n = len(self.plaquettes)
        curl = np.zeros((n, self.n_links))
        np.add.at(curl, (np.arange(n)[:, None], self.plaquettes), [1.0, 1.0, -1.0, -1.0])
        return 2 * np.pi * np.linalg.lstsq(curl, 1 / n - np.eye(n), rcond=None)[0].T

    def hopping(self, theta: Array) -> Array:
        r"""Hermitian matrix with the blocks $h_{x,x+e}=U_{x,x+e}$, times `signs_of_hops`."""
        size = self.n_sites * self.group.colors
        return self.hop(theta)(jnp.eye(size, dtype=jnp.result_type(theta, 1j)))

    @cached_property
    def _neighbours(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every site, up to two links per axis: the site at the other end, the link, and whether it is
        traversed forwards (1) or backwards (-1).
        """
        table = [[] for _ in range(self.n_sites)]
        for link, (i, j) in enumerate(self.links):
            table[i].append((j, link, 1))
            table[j].append((i, link, -1))
        width = max(map(len, table))
        # The sign 0 marks a missing link at an open boundary.
        rows = np.array([row + [(0, 0, 0)] * (width - len(row)) for row in table])
        return rows[..., 0], rows[..., 1], rows[..., 2]

    @cached_property
    def sublattices(self) -> np.ndarray | None:
        """The even and the odd sites, `(2, n_sites / 2)`, if every link joins one of each and both are equally many."""
        if np.any(self.signs[self.links].prod(1) > 0) or self.signs.sum():
            return None
        return np.stack([np.flatnonzero(self.signs == s) for s in (1, -1)])

    def hop(self, theta: Array, amplitudes: Array | None = None) -> Callable[..., Array]:
        """The map `v -> hopping(theta) @ v` for a matrix `v`, without the zeros of `hopping`.

        `amplitudes` multiplies every link by a number, and the opposite direction by its conjugate.
        With a second argument 0 or 1, `v` has only the rows of these `sublattices`, and the result those of the other.
        """
        site, link, sign = self._neighbours
        U = self.hops(theta)
        if amplitudes is not None:
            U = U * amplitudes[:, None, None]
        U, sign, c = U[link], sign[..., None, None], self.group.colors
        U = jnp.where(sign == 0, 0, jnp.where(sign > 0, U, U.conj().mT))

        def apply(v, sublattice=None):
            if sublattice is None:
                near, matrices = site, U
            else:
                to = self.sublattices[1 - sublattice]
                near, matrices = np.searchsorted(self.sublattices[sublattice], site[to]), U[to]
            # Products and a sum compile to one loop. A matrix product would first store the neighbours of every site.
            neighbours = v.reshape(len(near), c, -1)[near]
            return jnp.sum(matrices[..., None] * neighbours[:, :, None], axis=(1, 3)).reshape(v.shape)

        return apply

    def divergence(self, field: Array) -> Array:
        """Sum over the links that leave a site minus the links that enter it."""
        i, j = self.links.T
        return jnp.zeros(self.n_sites, field.dtype).at[i].add(field).at[j].add(-field)
