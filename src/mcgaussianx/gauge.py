r"""U(1) and SU(2) lattice gauge theory with dynamical fermions, in the basis of the links.

A state is $|\Psi\rangle=\int d\theta\,\Psi_G(\theta)\,|\theta\rangle\otimes|\Psi_F(\theta)\rangle$ with a function of closed loops
$\Psi_G$ and Slater determinants $\Psi_F(\theta)$. The links $\theta$ are sampled without truncation and the
fermions are traced exactly. No sign problem arises at any filling, since the weight is $|\Psi_G|^2$.

The occupied orbitals are the columns of $g(h(\theta))D$. Here $h_{xy}(\theta)=U_{xy}$ is the covariant
hopping matrix, with $U_{xy}=e^{i\theta_{xy}}$ for U(1), $D$ selects the sites that are occupied at strong coupling, and $g$ is a variational
polynomial. A gauge transformation rotates the rows and columns of $h^nD$ site by site, so the
state obeys Gauss's law for every $g$. At half filling $g=1$ is the ground state at strong coupling, and
a step function $g$ fills the negative levels of $-h(\theta)$. This is close to the ansatz of Bender, Emonts
and Cirac (arXiv:2304.05916, Eq. 16), which has an independent angle for every pair of levels
$\pm\lambda_i(\theta)$. Here the angle is a function of $\lambda_i(\theta)$, and $h(\theta)$ is not diagonalized.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property, reduce

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.vqs.conditional import Amplitude, Conditional, Product, SlaterTarget
from jax import Array

__all__ = ["SU2", "U1", "GaugeLattice", "GaugeMatter", "KogutSusskind", "covariant_orbitals"]


@dataclass(frozen=True)
class U1:
    """Links are angles, and `mcgaussianx.translate(period=2 * jnp.pi)` moves them."""

    colors = 1
    dimension = 1
    link_shape = ()
    complex_traces = True

    def matrix(self, links: Array) -> Array:
        """The phases as matrices of size 1."""
        return jnp.exp(1j * links)[..., None, None]

    def displace(self, links: Array, s: Array) -> Array:
        """Add `s[..., 0]` to the angles."""
        return links + s[..., 0]

    def random(self, key: Array, shape: tuple) -> Array:
        """Uniform angles."""
        return jax.random.uniform(key, shape, maxval=2 * jnp.pi)


@dataclass(frozen=True)
class SU2:
    r"""Links are unit quaternions $q$ with $U=q_0+iq\cdot\sigma$, and `mcgaussianx.sphere` moves them."""

    colors = 2
    dimension = 3
    link_shape = (4,)
    complex_traces = False

    def matrix(self, links: Array) -> Array:
        """The links as 2x2 matrices."""
        a, b, c, d = jnp.moveaxis(links, -1, 0)
        return jnp.stack((a + 1j * d, c + 1j * b, -c + 1j * b, a - 1j * d), axis=-1).reshape(*a.shape, 2, 2)

    def displace(self, links: Array, s: Array) -> Array:
        r"""$Ue^{is\cdot\sigma/2}$ to second order in `s`, as the electric energy needs."""
        q, v, half = links[..., :1], links[..., 1:], s / 2
        # (q + i v.sigma)(1 + i h.sigma) = q - v.h + i(q h + v - v x h).sigma
        scalar = q - jnp.sum(v * half, axis=-1, keepdims=True)
        first = jnp.concatenate((scalar, v + q * half - jnp.cross(v, half)), axis=-1)
        return first - links * jnp.sum(half**2, axis=-1, keepdims=True) / 2

    def random(self, key: Array, shape: tuple) -> Array:
        """Links distributed by the Haar measure."""
        q = jax.random.normal(key, (*shape, 4))
        return q / jnp.linalg.norm(q, axis=-1, keepdims=True)


@dataclass(frozen=True)
class GaugeLattice:
    """Rectangular lattice with an element of `group` on every link, `theta` of shape `(n_links, *group.link_shape)`.

    Sites count along the last axis first, and the colors of one site are adjacent. The matrix of a link
    belongs to a hop from the second to the first site of its row in `links`.
    """

    shape: tuple[int, int]
    periodic: bool = True
    group: U1 | SU2 = U1()

    @cached_property
    def _tables(self) -> tuple[np.ndarray, np.ndarray, list[list[int]]]:
        number, links = {}, []
        for axis in (0, 1):
            for x in np.ndindex(self.shape):
                if self.periodic or x[axis] + 1 < self.shape[axis]:
                    number[(*x, axis)] = len(links)
                    links.append((self.site(x), self.site(self._next(x, axis))))
        plaquettes = [
            [number[k] for k in ((*x, 0), (*self._next(x, 0), 1), (*self._next(x, 1), 0), (*x, 1))]
            for x in np.ndindex(self.shape)
            if self.periodic or (x[0] + 1 < self.shape[0] and x[1] + 1 < self.shape[1])
        ]
        lines = [
            [number[(*((step, 0) if axis == 0 else (0, step)), axis)] for step in range(self.shape[axis])]
            for axis in ((0, 1) if self.periodic else ())
        ]
        return np.array(links), np.array(plaquettes, dtype=int).reshape(-1, 4), lines

    def _next(self, x: tuple, axis: int) -> tuple:
        return tuple((c + (a == axis)) % n for a, (c, n) in enumerate(zip(x, self.shape, strict=True)))

    def site(self, x: tuple) -> int:
        """Number of the site at the coordinates `x`."""
        return x[0] * self.shape[1] + x[1]

    @property
    def n_sites(self) -> int:
        """Number of sites."""
        return self.shape[0] * self.shape[1]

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

    def _trace(self, matrix: Array) -> Array:
        return jnp.trace(matrix, axis1=-2, axis2=-1) / self.group.colors

    def plaquette_traces(self, theta: Array) -> Array:
        r"""$\mathrm{tr}\,U_p$ divided by the number of colors, which is $e^{i\theta_p}$ for U(1)."""
        a, b, c, d = jnp.moveaxis(self.group.matrix(theta)[self.plaquettes], 1, 0)
        return self._trace(a @ b @ (d @ c).conj().mT)

    def line_traces(self, theta: Array) -> Array:
        """The same for the two closed lines through the origin; empty for open boundaries."""
        U = self.group.matrix(theta)
        lines = [self._trace(reduce(jnp.matmul, [U[link] for link in line])) for line in self._tables[2]]
        return jnp.stack(lines) if lines else jnp.zeros(0, U.dtype)

    def hopping(self, theta: Array) -> Array:
        r"""Hermitian matrix with the blocks $h_{x,x+e}=U_{x,x+e}$."""
        size = self.n_sites * self.group.colors
        return self.hop(theta)(jnp.eye(size, dtype=jnp.result_type(theta, 1j)))

    @cached_property
    def _neighbours(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every site, up to four links: the site at the other end, the link, and whether it is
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

    def hop(self, theta: Array) -> Callable[[Array], Array]:
        """The map `v -> hopping(theta) @ v` for a matrix `v`, without the zeros of `hopping`."""
        site, link, sign = self._neighbours
        U, sign, c = self.group.matrix(theta)[link], sign[..., None, None], self.group.colors
        U = jnp.where(sign == 0, 0, jnp.where(sign > 0, U, U.conj().mT))

        def apply(v):
            return jnp.einsum("xkab,xkbn->xan", U, v.reshape(self.n_sites, c, -1)[site]).reshape(v.shape)

        return apply

    def divergence(self, field: Array) -> Array:
        """Sum over the links that leave a site minus the links that enter it."""
        i, j = self.links.T
        return jnp.zeros(self.n_sites, field.dtype).at[i].add(field).at[j].add(-field)


def covariant_orbitals(coefficients: Array, hop: Callable, start: Array, bound: float) -> Array:
    r"""Columns of $\sum_nc_nT_n(h/b)D$, with the `bound` $b\ge\|h\|$, not normalized.

    `hop` applies $h$ to a matrix, and `start` is $D$.
    """

    def step(carry, c):
        before, now = carry
        return (now, 2 / bound * hop(now) - before), c * now

    # T_{-1} = T_1
    _, terms = jax.lax.scan(step, (hop(start) / bound, start), coefficients)
    return jnp.sum(terms, axis=0)


def _orthonormalizer(frame: Array) -> Array:
    """Matrix that makes the columns of `frame` orthonormal by multiplication from the right."""
    L = jnp.linalg.cholesky(frame.conj().T @ frame)
    return jax.scipy.linalg.solve_triangular(L, jnp.eye(len(L), dtype=L.dtype), lower=True).conj().T


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _GaugeState(Conditional):
    """A `Conditional` whose orbitals are orthonormal, so that the fermions do not change the weight of the links."""

    matter: "GaugeMatter" = field(metadata={"static": True})

    def log_probability(self, x: Array) -> Array:
        r"""$\ln|\Psi_G(\theta)|^2$, not normalized."""
        return self.control.log_probability(x)

    def laplacian(self, theta: Array) -> Array:
        r"""$\sum_s\partial_s^2K(y(s),\theta)/K(\theta,\theta)$ at $s=0$, with a single factorization per species.

        The displacements $s$ of the links along the group, `group.displace`, start at $y(0)=\theta$.

        $F(y)$ are the orbitals of `GaugeMatter.frames`. The orbitals $\tilde W(y)=F(y)R$ keep the normalization $R$ of
        $y=\theta$, where $\tilde W=W$ is orthonormal. For
        $\ln\det W^\dagger\tilde W-\frac12\ln\det\tilde W^\dagger\tilde W$ and $A=W^\dagger\partial\tilde W$ the derivatives are
        $i\,\mathrm{Im}\,\mathrm{tr}A$ and $i\,\mathrm{Im}\,\mathrm{tr}W^\dagger\partial^2\tilde W-\mathrm{tr}A^2-\mathrm{tr}\,\partial\tilde W^\dagger\partial\tilde W+\frac12\mathrm{tr}(A+A^\dagger)^2$.
        They are summed over the species and added to those of $\ln\Psi_G$. Every term of the result is the
        second derivative plus the square of the first.
        """
        lattice = self.matter.lattice
        origin = jnp.zeros((lattice.n_links, lattice.group.dimension), theta.dtype)
        frames = lambda y: self.matter.frames(self.params, y)
        scales = [_orthonormalizer(f) for f in frames(theta)]
        links = lambda s: lattice.group.displace(theta, s)
        orbitals = lambda s: tuple(f @ R for f, R in zip(frames(links(s)), scales, strict=True))
        loops = lambda s: self.control.log_psi(self.control.params, links(s))

        def along(direction):
            def slope(f):
                return lambda y: jax.jvp(f, (y,), (direction,))

            (_, first), (_, second) = jax.jvp(slope(loops), (origin,), (direction,))
            (W, dW), (_, ddW) = jax.jvp(slope(orbitals), (origin,), (direction,))
            for w, d, dd in zip(W, dW, ddW, strict=True):
                A = w.conj().T @ d
                first = first + 1j * jnp.trace(A).imag
                second = second + 1j * jnp.sum(w.conj() * dd).imag - jnp.sum(A * A.T) - jnp.sum(jnp.abs(d) ** 2)
                second = second + jnp.sum(jnp.abs(A + A.conj().T) ** 2) / 2
            return second + first**2

        return jnp.sum(jax.vmap(along)(jnp.eye(origin.size, dtype=theta.dtype).reshape(-1, *origin.shape)))


@dataclass(frozen=True)
class GaugeMatter:
    r"""Variational states of the links and fermions on `lattice`.

    `occupied` has one tuple of sites per species: the sites that are full, with every color, at strong
    coupling. For U(1) they also fix the static charges; for SU(2) a full site is a singlet, and there are none. `degree` is that of the polynomial $g$. The function of the loops is

    $$
    \ln\Psi_G=-\tfrac12\sum_{pp'}\big(\alpha_{pp'}b_pb_{p'}+\alpha'_{pp'}b'_pb'_{p'}\big)
    +\beta\cdot(b,b')_{p,\mathrm{lines}},
    $$

    with $b+ib'$ from `plaquette_traces` and `line_traces`. For SU(2) $b'=0$. On a periodic lattice $\alpha$ depends only on the displacement between the plaquettes, up to its sign.

    Every species is a determinant at fixed angles. Two species that occupy opposite sublattices form a
    Neel state at strong coupling and miss its spin fluctuations; there the energy is well above the exact one.
    """

    lattice: GaugeLattice
    occupied: tuple[tuple[int, ...], ...]
    degree: int = 4

    @cached_property
    def _pairs(self) -> np.ndarray:
        """Number of the parameter that couples two plaquettes."""
        n = len(self.lattice.plaquettes)
        if not self.lattice.periodic:
            low, high = np.sort(np.indices((n, n)), axis=0)
            return low * n + high
        x = np.stack(np.unravel_index(np.arange(n), self.lattice.shape))
        size = np.array(self.lattice.shape)[:, None, None]
        there, back = (x[:, :, None] - x[:, None]) % size, (x[:, None] - x[:, :, None]) % size
        return np.minimum(*(np.ravel_multi_index(tuple(d), self.lattice.shape) for d in (there, back)))

    def log_loops(self, params: dict, theta: Array) -> Array:
        r"""$\ln\Psi_G(\theta)$, real for real parameters."""
        plaquettes, lines = self.lattice.plaquette_traces(theta), self.lattice.line_traces(theta)
        value = 0.0
        for part, p in params.items():
            b, line = getattr(plaquettes, part), getattr(lines, part)
            value += p["plaquette"] * jnp.sum(b) + p["line"] @ line - b @ p["pair"][self._pairs] @ b / 2
        return value

    def frames(self, coefficients: Array, theta: Array) -> tuple[Array, ...]:
        """Occupied orbitals of every species, not normalized."""
        colors = self.lattice.group.colors
        size = self.lattice.n_sites * colors
        hop, identity = self.lattice.hop(theta), jnp.eye(size, dtype=jnp.result_type(theta, 1j))
        starts = (identity[:, (colors * np.array(o)[:, None] + np.arange(colors)).ravel()] for o in self.occupied)
        return tuple(covariant_orbitals(c, hop, s, 4.0) for c, s in zip(coefficients, starts, strict=True))

    def orbitals(self, coefficients: Array, theta: Array) -> tuple[Array, ...]:
        """One orthonormal frame per species."""
        return tuple(f @ _orthonormalizer(f) for f in self.frames(coefficients, theta))

    def state(self, *, hopping: float = 0.2, flux: float = 0.0) -> Conditional:
        r"""A state near strong coupling: $g(h)=1+$ `hopping` $h/4$, and $\beta=$ `flux` for $b_p$."""
        species, n = len(self.occupied), len(self.lattice.plaquettes)
        pair = jnp.zeros(n if self.lattice.periodic else n**2)
        real = {
            "pair": pair,
            "plaquette": jnp.asarray(float(flux)),
            "line": jnp.zeros(2 if self.lattice.periodic else 0),
        }
        loops = {"real": real}
        if self.lattice.group.complex_traces:
            loops["imag"] = jax.tree.map(jnp.zeros_like, real)
        coefficients = jnp.zeros((species, self.degree + 1)).at[:, 0].set(1.0)
        if self.degree:
            coefficients = coefficients.at[:, 1].set(hopping)
        target = Product((SlaterTarget(),) * species)
        return _GaugeState(Amplitude(loops, self.log_loops), target, coefficients, self.orbitals, self)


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

    def densities(self, state: Conditional, theta: Array) -> dict[str, Array]:
        """Energy at fixed angles by terms, whose entries sum to `local`.

        `electric` is one number, `magnetic` has one entry per plaquette, `hopping` per link and `onsite` per site.
        """
        n, c = self.lattice.n_sites, self.lattice.group.colors
        moments = [m["G"].reshape(n, c, n, c) for m in state.moments(theta, theta)]
        i, j = self.lattice.links.T
        U = self.lattice.group.matrix(theta)
        density = jnp.stack([jnp.einsum("xaxa->x", G).real for G in moments])
        return {
            "electric": -self.g2 / 2 * state.laplacian(theta),
            "magnetic": self.magnetic * (1 - self.lattice.plaquette_traces(theta).real),
            "hopping": -2 * self.t * sum(jnp.sum(U * G[i, :, j, :], axis=(-2, -1)).real for G in moments),
            "onsite": jnp.sum((self.mass * self.lattice.signs + self.mu[:, None]) * density, axis=0),
        }

    def local(self, state: Conditional, theta: Array) -> Array:
        """Local energy at `theta`."""
        return sum(jnp.sum(v) for v in self.densities(state, theta).values())
