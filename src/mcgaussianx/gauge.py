r"""U(1) lattice gauge theory with dynamical fermions, in the basis of the link angles.

A state is $|\Psi\rangle=\int d\theta\,\Psi_G(\theta)\,|\theta\rangle\otimes|\Psi_F(\theta)\rangle$ with a function of closed loops
$\Psi_G$ and Slater determinants $\Psi_F(\theta)$. The angles are sampled without truncation and the
fermions are traced exactly. No sign problem arises at any filling, since the weight is $|\Psi_G|^2$.

The occupied orbitals are the columns of $g(h(\theta))D$. Here $h_{xy}(\theta)=e^{i\theta_{xy}}$ is the covariant
hopping matrix, $D$ selects the sites that are occupied at strong coupling, and $g$ is a variational
polynomial. A gauge transformation multiplies $h^nD$ by phases of its rows and columns, so the
state obeys Gauss's law for every $g$. At half filling $g=1$ is the ground state at strong coupling, and
a step function $g$ fills the negative levels of $-h(\theta)$. This is close to the ansatz of Bender, Emonts
and Cirac (arXiv:2304.05916, Eq. 16), which has an independent angle for every pair of levels
$\pm\lambda_i(\theta)$. Here the angle is a function of $\lambda_i(\theta)$, and $h(\theta)$ is not diagonalized.
"""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.vqs.conditional import Amplitude, Conditional, Product, SlaterTarget
from jax import Array

__all__ = ["CompactQED", "GaugeLattice", "GaugeMatter", "covariant_orbitals"]


@dataclass(frozen=True)
class GaugeLattice:
    """Rectangular lattice with one angle per link, `theta` of shape `(n_links,)`.

    Sites count along the last axis first. The angle of a link is the phase of a hop from the second
    to the first site of its row in `links`.
    """

    shape: tuple[int, int]
    periodic: bool = True

    @cached_property
    def _tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        winding = np.zeros((2 if self.periodic else 0, len(links)))
        for axis in range(len(winding)):
            for step in range(self.shape[axis]):
                x = (step, 0) if axis == 0 else (0, step)
                winding[axis, number[(*x, axis)]] = 1
        return np.array(links), np.array(plaquettes, dtype=int).reshape(-1, 4), winding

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
        """The four links of every plaquette, which count with the signs (1, 1, -1, -1)."""
        return self._tables[1]

    @cached_property
    def signs(self) -> np.ndarray:
        """Staggered sign of every site, 1 at the origin."""
        return np.array([(-1) ** sum(x) for x in np.ndindex(self.shape)])

    def flux(self, theta: Array) -> Array:
        """Sum of the angles around every plaquette."""
        return theta[self.plaquettes] @ jnp.array([1, 1, -1, -1], theta.dtype)

    def winding(self, theta: Array) -> Array:
        """Sums of the angles along the two closed lines through the origin; empty for open boundaries."""
        return jnp.asarray(self._tables[2], theta.dtype) @ theta

    def hopping(self, theta: Array) -> Array:
        r"""Hermitian matrix with $h_{x,x+e}=e^{i\theta_{x,x+e}}$."""
        return self.hop(theta)(jnp.eye(self.n_sites, dtype=jnp.result_type(theta, 1j)))

    @cached_property
    def _neighbours(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every site, up to four links: the site at the other end, the link, and the sign of its angle."""
        table = [[] for _ in range(self.n_sites)]
        for link, (i, j) in enumerate(self.links):
            table[i].append((j, link, 1))
            table[j].append((i, link, -1))
        width = max(map(len, table))
        # The sign 0 marks a missing link at an open boundary.
        rows = np.array([row + [(0, 0, 0)] * (width - len(row)) for row in table])
        return rows[..., 0], rows[..., 1], rows[..., 2]

    def hop(self, theta: Array) -> Callable[[Array], Array]:
        """The map `v -> hopping(theta) @ v` for a matrix `v`, which costs four products per site and column."""
        site, link, sign = self._neighbours
        phase = jnp.where(sign == 0, 0, jnp.exp(1j * sign * theta[link]))
        return lambda v: jnp.einsum("xk,xkn->xn", phase, v[site])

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
    """A `Conditional` whose orbitals are orthonormal, so that the fermions do not change the weight of the angles."""

    matter: "GaugeMatter" = field(metadata={"static": True})

    def log_probability(self, x: Array) -> Array:
        r"""$\ln|\Psi_G(\theta)|^2$, not normalized."""
        return self.control.log_probability(x)

    def laplacian(self, theta: Array) -> Array:
        r"""$\sum_l\partial_l^2K(y,\theta)/K(\theta,\theta)$ at $y=\theta$, with a single factorization per species.

        $F(y)$ are the orbitals of `GaugeMatter.frames`. The orbitals $\tilde W(y)=F(y)R$ keep the normalization $R$ of
        $y=\theta$, where $\tilde W=W$ is orthonormal. For
        $\ln\det W^\dagger\tilde W-\frac12\ln\det\tilde W^\dagger\tilde W$ and $A=W^\dagger\partial\tilde W$ the derivatives are
        $i\,\mathrm{Im}\,\mathrm{tr}A$ and $i\,\mathrm{Im}\,\mathrm{tr}W^\dagger\partial^2\tilde W-\mathrm{tr}A^2-\mathrm{tr}\,\partial\tilde W^\dagger\partial\tilde W+\frac12\mathrm{tr}(A+A^\dagger)^2$.
        They are summed over the species and added to those of $\ln\Psi_G$. Every term of the result is the
        second derivative plus the square of the first.
        """
        frames = lambda y: self.matter.frames(self.params, y)
        scales = [_orthonormalizer(f) for f in frames(theta)]
        orbitals = lambda y: tuple(f @ s for f, s in zip(frames(y), scales, strict=True))
        loops = lambda y: self.control.log_psi(self.control.params, y)

        def along(direction):
            def slope(f):
                return lambda y: jax.jvp(f, (y,), (direction,))

            (_, first), (_, second) = jax.jvp(slope(loops), (theta,), (direction,))
            (W, dW), (_, ddW) = jax.jvp(slope(orbitals), (theta,), (direction,))
            for w, d, dd in zip(W, dW, ddW, strict=True):
                A = w.conj().T @ d
                first = first + 1j * jnp.trace(A).imag
                second = second + 1j * jnp.sum(w.conj() * dd).imag - jnp.sum(A * A.T) - jnp.sum(jnp.abs(d) ** 2)
                second = second + jnp.sum(jnp.abs(A + A.conj().T) ** 2) / 2
            return second + first**2

        return jnp.sum(jax.vmap(along)(jnp.eye(len(theta), dtype=theta.dtype)))


@dataclass(frozen=True)
class GaugeMatter:
    r"""Variational states of U(1) links and fermions on `lattice`.

    `occupied` has one tuple of sites per species: the positions of its fermions at strong coupling, which
    also fix the static charges. `degree` is that of the polynomial $g$. The function of the loops is

    $$
    \ln\Psi_G=-\tfrac12\sum_{pp'}\big(\alpha_{pp'}\cos\theta_p\cos\theta_{p'}+\alpha'_{pp'}\sin\theta_p\sin\theta_{p'}\big)
    +\beta\cdot(\cos,\sin)(\theta_p,\theta_{\mathrm{winding}}),
    $$

    where on a periodic lattice $\alpha$ depends only on the displacement between the plaquettes, up to its sign.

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
        flux, winding = self.lattice.flux(theta), self.lattice.winding(theta)
        value = 0.0
        for name, f in (("cos", jnp.cos), ("sin", jnp.sin)):
            pair, plaquette, line = params["pair_" + name], params["flux_" + name], params["winding_" + name]
            b = f(flux)
            value += plaquette * jnp.sum(b) + line @ f(winding) - b @ pair[self._pairs] @ b / 2
        return value

    def frames(self, coefficients: Array, theta: Array) -> tuple[Array, ...]:
        """Occupied orbitals of every species, not normalized."""
        hop, identity = self.lattice.hop(theta), jnp.eye(self.lattice.n_sites, dtype=jnp.result_type(theta, 1j))
        starts = (identity[:, jnp.asarray(o)] for o in self.occupied)
        return tuple(covariant_orbitals(c, hop, s, 4.0) for c, s in zip(coefficients, starts, strict=True))

    def orbitals(self, coefficients: Array, theta: Array) -> tuple[Array, ...]:
        """One orthonormal frame per species."""
        return tuple(f @ _orthonormalizer(f) for f in self.frames(coefficients, theta))

    def state(self, *, hopping: float = 0.2, flux: float = 0.0) -> Conditional:
        r"""A state near strong coupling: $g(h)=1+$ `hopping` $h/4$, and $\beta=$ `flux` for $\cos\theta_p$."""
        species, n = len(self.occupied), len(self.lattice.plaquettes)
        lines = jnp.zeros(2 if self.lattice.periodic else 0)
        loops = {"pair_cos": jnp.zeros(n**2 if not self.lattice.periodic else n), "flux_cos": jnp.asarray(float(flux))}
        loops |= {"pair_sin": jnp.zeros_like(loops["pair_cos"]), "flux_sin": jnp.zeros(())}
        loops |= {"winding_cos": lines, "winding_sin": lines}
        coefficients = jnp.zeros((species, self.degree + 1)).at[:, 0].set(1.0)
        if self.degree:
            coefficients = coefficients.at[:, 1].set(hopping)
        target = Product((SlaterTarget(),) * species)
        return _GaugeState(Amplitude(loops, self.log_loops), target, coefficients, self.orbitals, self)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class CompactQED:
    r"""Kogut-Susskind Hamiltonian of staggered fermions of several species $\alpha$.

    $$
    H=\frac{g^2}{2}\sum_lE_l^2+g_m\sum_p(1-\cos\theta_p)-t\sum_{x,e,\alpha}(\psi^\dagger_{x\alpha}e^{i\theta_{x,e}}\psi_{x+e,\alpha}+\mathrm{h.c.})
    +\sum_{x\alpha}(m(-1)^x+\mu_\alpha)n_{x\alpha}.
    $$

    It is an operator for `gaussianx.operator.local` and `minimize`, for states of `GaugeMatter`.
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
        moments = [m["G"] for m in state.moments(theta, theta)]
        i, j = self.lattice.links.T
        phase = jnp.exp(1j * theta)
        onsite = self.mass * self.lattice.signs + self.mu[:, None]
        return {
            "electric": -self.g2 / 2 * state.laplacian(theta),
            "magnetic": self.magnetic * (1 - jnp.cos(self.lattice.flux(theta))),
            "hopping": -2 * self.t * sum((phase * G[i, j]).real for G in moments),
            "onsite": jnp.sum(onsite * jnp.stack([jnp.diagonal(G).real for G in moments]), axis=0),
        }

    def local(self, state: Conditional, theta: Array) -> Array:
        """Local energy at `theta`."""
        return sum(jnp.sum(v) for v in self.densities(state, theta).values())
