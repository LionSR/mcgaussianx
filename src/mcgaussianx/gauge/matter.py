"""Wavefunctions of links and fermions that obey Gauss's law exactly."""

from collections.abc import Callable
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.vqs.conditional import Amplitude, Conditional, Product, SlaterTarget
from jax import Array

from .lattice import GaugeLattice
from .maps import Identity, LinkMap

__all__ = ["GaugeMatter", "GaugeState", "chebyshev", "covariant_orbitals", "orthonormalizer"]


def chebyshev(hop: Callable, bound: float, start: Array, length: int, pick: Callable) -> Array:
    r"""`pick` of $T_n(h/b)D$ for $n<$ `length`, with the `bound` $b\ge\|h\|$.

    `hop` applies $h$ to a matrix, and `start` is $D$. `GaugeLattice` provides both `hop` and `bound`.
    """

    def step(carry, _):
        before, now = carry
        return (now, 2 / bound * hop(now) - before), pick(now)

    # T_{-1} = T_1
    return jax.lax.scan(step, (hop(start) / bound, start), length=length)[1]


def covariant_orbitals(coefficients: Array, hop: Callable, bound: float, start: Array, columns=slice(None)) -> Array:
    r"""Columns of $\sum_nc_nT_n(h/b)D$, not normalized, with the arguments of `chebyshev`.

    Every $c_n$ is a number, or an array that broadcasts to $D$ and multiplies it entry by entry.
    With `columns`, $D$ is `start[:, columns]`, and $h$ acts on every column of `start` only once.
    """
    total = coefficients[0] * start[:, columns]
    if len(coefficients) == 1:
        return total

    # The sum is formed on the way. Storing all $T_nD$ first takes about twice the time on a GPU.
    def step(carry, c):
        before, now, total = carry
        new = 2 / bound * hop(now) - before
        return (now, new, total + c * new[:, columns]), None

    first = hop(start) / bound
    return jax.lax.scan(step, (start, first, total + coefficients[1] * first[:, columns]), coefficients[2:])[0][2]


def orbitals_from_sites(
    coefficients: Array, hop: Callable, lattice: GaugeLattice, modes: np.ndarray, dtype: Any, columns=slice(None)
) -> Array:
    """`covariant_orbitals` whose starts are the unit vectors of `modes`.

    Every hop changes the sublattice, so half of the entries of $T_n(h/b)D$ are zero. They are left out here.
    """
    size = lattice.n_sites * lattice.group.colors
    if lattice.sublattices is None:
        start = jnp.asarray(np.eye(size)[:, modes], dtype)
        return covariant_orbitals(coefficients, hop, lattice.bound, start, columns)
    rows = color_columns(lattice.sublattices, lattice.group.colors)
    wanted = np.arange(len(modes))[columns]
    parts, order = [], []
    for first in (0, 1):
        own = np.flatnonzero(np.isin(modes, rows[first]))
        picked = np.flatnonzero(np.isin(wanted, own))
        shared = np.searchsorted(own, wanted[picked])
        if np.array_equal(shared, np.arange(len(own))):
            shared = slice(None)  # no copy of `now` at every order

        def term(n, now, side, picked=picked, shared=shared):
            c = jnp.atleast_2d(coefficients[n])
            c = jnp.broadcast_to(c, (len(c), len(wanted)))[:, picked]
            return (c if len(c) == 1 else c[rows[side]]) * now[:, shared]

        now = jnp.asarray(rows[first][:, None] == modes[own], dtype)
        before, sums = None, [term(0, now, first), jnp.zeros((len(rows[0]), len(picked)), dtype)]
        for n in range(1, len(coefficients)):
            new = hop(now, (first + n - 1) % 2) / lattice.bound
            before, now = now, new if n == 1 else 2 * new - before
            # The barrier keeps XLA from computing the sum again in every entry of the matrices that follow.
            sums[n % 2] = jax.lax.optimization_barrier(sums[n % 2] + term(n, now, (first + n) % 2))
        # Even degrees stay on the sublattice of the start. The rows of sublattice 0 come first.
        parts.append(jnp.concatenate(sums if first == 0 else sums[::-1]))
        order.append(picked)
    both = jnp.concatenate(parts, axis=1)
    # From the order by sublattices back to the order of the sites and of `columns`.
    return both[np.argsort(rows.ravel())[:, None], np.argsort(np.concatenate(order))]


@jax.custom_jvp
def _with_derivatives_of(value: Array, expansion: Array) -> Array:
    """`value`, with the derivatives of `expansion`. Without derivatives, the expansion is not computed at all."""
    return value


@_with_derivatives_of.defjvp
def _derivatives_of_expansion(primals, tangents):
    return _with_derivatives_of(*primals), tangents[1]


def solve_and_det(matrix: Array, right: Array) -> tuple[Array, Array, Array]:
    r"""$M^{-1}R$, the phase of $\det M$ and $\ln|\det M|$ from one factorization, with first and second derivatives only.

    With $M=M_0+E$ and $Y=M_0^{-1}E$, the derivatives are those of $(1-Y+Y^2)M_0^{-1}R$ and of the two parts of
    $\ln\det M_0+\mathrm{tr}Y-\frac12\mathrm{tr}Y^2$, at $M_0=M$. Third derivatives are wrong. The second derivatives
    need products of matrices, and no solution of linear equations per direction. For a singular $M$ the phase is zero and
    the others are finite and have no meaning.
    """
    fixed = jax.lax.stop_gradient(matrix)
    factors, pivots = jax.scipy.linalg.lu_factor(fixed)
    singular = jnp.any(jnp.diagonal(factors) == 0)
    factors = jnp.where(singular, jnp.eye(len(fixed), dtype=fixed.dtype), factors)
    diagonal = jnp.diagonal(factors)
    swaps = jnp.sum(pivots != jnp.arange(len(pivots)))
    # The value alone needs neither the inverse nor the products with it.
    direct = jax.scipy.linalg.lu_solve((factors, pivots), jax.lax.stop_gradient(right))
    inverse = jax.scipy.linalg.lu_solve((factors, pivots), jnp.eye(len(fixed), dtype=fixed.dtype))
    Y = inverse @ (matrix - fixed)
    solved = inverse @ right
    change = Y @ solved
    log = _with_derivatives_of(jnp.zeros((), Y.dtype), jnp.trace(Y) - jnp.sum(Y * Y.T) / 2)
    phase = jnp.prod(diagonal / jnp.abs(diagonal)) * jnp.where(singular, 0, 1 - 2 * (swaps % 2))
    if jnp.iscomplexobj(matrix):
        phase = phase * jnp.exp(1j * log.imag)
    solved = _with_derivatives_of(direct, solved - change + Y @ change)
    return solved, phase, jnp.sum(jnp.log(jnp.abs(diagonal))) + log.real


def log_det(gram: Array) -> Array:
    r"""$\ln\det G$ of a positive matrix, with first and second derivatives only, see `solve_and_det`."""
    _, phase, log = solve_and_det(gram, gram[:, :0])
    return jnp.where(phase == 0, jnp.nan, log)


def _polynomial(coefficients: Array, x: Array) -> Array:
    """The polynomial with these coefficients, that of the constant first."""
    return jnp.polyval(coefficients[::-1], x)


def _divided_difference(coefficients: Array, x: Array, y: Array) -> Array:
    """$(q(x)-q(y))/(x-y)$ of the polynomial with these coefficients, without a division."""
    total = 0
    for n in range(1, len(coefficients)):
        total += coefficients[n] * sum(x**k * y ** (n - 1 - k) for k in range(n))
    return total


def _log_det_of_sublattice(g: Array, hop: Callable, lattice: GaugeLattice, side: int, extra: np.ndarray) -> Array:
    r"""$\ln\det F^\dagger F$ with $F=p(H)D$, where $D$ fills the sublattice $A$ and the modes `extra` of the other one.

    The first and second derivatives at the given links are correct, and higher ones are wrong. $H=h/b$ joins only sites of
    different sublattices. With its block $h_A$ from the other sublattice to $A$ and $K=h_Ah_A^\dagger$, the part of
    $F^\dagger F$ on $A$ is a polynomial $q(K)$. In the eigenbasis of $K_0$ at the given links, with eigenvalues $\lambda_i$,
    $K=K_0+E$ and $f=q'/q$,

    $$
    \ln\det q(K)=\sum_i\ln q(\lambda_i)+\sum_if(\lambda_i)E_{ii}+\frac12\sum_{ij}\frac{f(\lambda_i)-f(\lambda_j)}{\lambda_i-\lambda_j}|E_{ij}|^2+\dots
    $$

    One diagonalization and two products of matrices per direction replace the orbitals and their overlaps.

    The other columns $D_b$ multiply this by $\det S$ with the Schur complement $S$ of $q(K)$. With the constant matrix
    $C=D_b-D_AY$, where $Y$ makes $r=D_A^\dagger p(H)^2C$ vanish at the given links, it is
    $S=(p(H)C)^\dagger p(H)C-r^\dagger q(K_0)^{-1}r$ up to second order.
    """
    colors, size = lattice.group.colors, len(g)
    to_powers = np.zeros((size, size))
    for n, row in enumerate(np.eye(size)):
        to_powers[n, : n + 1] = np.polynomial.chebyshev.cheb2poly(row[: n + 1])
    powers = g @ jnp.asarray(to_powers, g.dtype)
    # p(H)^2 on one sublattice is even(K)^2 + K odd(K)^2.
    m, n = np.indices((size, size))
    same = (m + n) % 2 == 0
    q = jnp.zeros(size, g.dtype).at[(m + n)[same] // 2].add(jnp.outer(powers, powers)[same])
    slope = q[1:] * np.arange(1, size)

    dtype = jnp.result_type(g, 1j)
    # Without the barrier XLA computes the links again inside the products, which takes more time than all of the rest.
    h = jax.lax.optimization_barrier(hop(jnp.eye(lattice.n_sites // 2 * colors, dtype=dtype), 1 - side)) / lattice.bound
    fixed = jax.lax.stop_gradient(h)
    values, V = jnp.linalg.eigh(fixed @ fixed.conj().T)
    change = V.conj().T @ (h - fixed)
    half = change @ (fixed.conj().T @ V)
    E = half + half.conj().T
    square = lambda z: z.real**2 + z.imag**2
    x, y = values[:, None], values[None]
    qs, slopes = _polynomial(q, values), _polynomial(slope, values)
    curvature = _divided_difference(slope, x, y) * qs - slopes * _divided_difference(q, x, y)
    f = slopes / qs
    log = jnp.sum(jnp.log(qs)) + 2 * jnp.sum(f * jnp.diagonal(half).real)
    log += jnp.sum(f[:, None] * square(change)) + jnp.sum(curvature / (qs[:, None] * qs) * square(E)) / 2
    if not len(extra):
        return log

    modes = color_columns(lattice.sublattices[side], colors)
    apply = lambda v: covariant_orbitals(g, hop, lattice.bound, v)
    inverse = lambda v: V @ ((V.conj().T @ v) / jax.lax.stop_gradient(qs)[:, None])
    start = jnp.zeros((lattice.n_sites * colors, len(extra)), dtype).at[extra, np.arange(len(extra))].set(1)
    Y = jax.lax.stop_gradient(inverse(apply(apply(start))[modes]))
    F = apply(start.at[modes].set(-Y))
    r = apply(F)[modes]
    return log + log_det(F.conj().T @ F - r.conj().T @ inverse(r))


def color_columns(sites, colors: int) -> np.ndarray:
    """Numbers of all colors of `sites`, along the last axis."""
    sites = np.asarray(sites, int)
    return (colors * sites[..., None] + np.arange(colors)).reshape(*sites.shape[:-1], -1)


def orthonormalizer(frame: Array) -> Array:
    """Matrix that makes the columns of `frame` orthonormal by multiplication from the right."""
    L = jnp.linalg.cholesky(frame.conj().T @ frame)
    return jax.scipy.linalg.solve_triangular(L, jnp.eye(len(L), dtype=L.dtype), lower=True).conj().T


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class GaugeState(Conditional):
    """A `Conditional` whose orbitals are orthonormal, so that the fermions do not change the weight of the links."""

    matter: "GaugeMatter" = field(metadata={"static": True})

    def log_probability(self, x: Array) -> Array:
        r"""$\ln|\Psi_G(\theta)|^2$, not normalized."""
        return self.control.log_probability(x)


@dataclass(frozen=True)
class GaugeMatter:
    r"""Variational states of the links and fermions on `lattice`.

    `occupied` has one tuple of sites per species: the sites that are full, with every color, at strong
    coupling. For U(1) they also fix the static charges; for SU(2) and SU(3) a full site is a singlet, and there are none.
    Without species, `()`, this is a pure gauge theory, and its state is $\Psi_G$, an `Amplitude`. `degree` is that of the polynomial $g$. The function of the loops is

    $$
    \ln\Psi_G=-\tfrac12\sum_{pp'}\big(\alpha_{pp'}b_pb_{p'}+\alpha'_{pp'}b'_pb'_{p'}\big)
    +\beta\cdot(b,b')_{p,\mathrm{lines}},
    $$

    with $b+ib'$ from `plaquette_traces` and `line_traces`. For SU(2) $b'=0$. On a periodic lattice $\alpha$ depends only on the planes of the plaquettes and
    their displacement, up to an exchange of the two.

    Every species is a determinant at fixed angles. Two species that occupy opposite sublattices form a
    Neel state at strong coupling and miss its spin fluctuations; there the energy is well above the exact one.

    With `canted`, two species share one determinant. At strong coupling every site is full with a superposition of
    them, $\cos\varphi|1\rangle+\sin\varphi|2\rangle$ on the sites of the first species in `occupied` and
    $\cos\varphi|1\rangle-\sin\varphi|2\rangle$ on the others: a canted antiferromagnet for different chemical
    potentials. Each species has one polynomial for each of the two sets of sites. These states contain those without
    `canted`, but only the mean of $N_1-N_2$ is fixed, not the number itself.
    """

    lattice: GaugeLattice
    occupied: tuple[tuple[int, ...], ...]
    degree: int = 4
    backflow: LinkMap = Identity()
    """Map of the links that the fermions see: the orbitals are built from $h(U')$. It keeps Gauss's law."""
    dressing: LinkMap = Identity()
    r"""Map of the links whose loops enter $\Psi_G$."""
    canted: bool = False
    """Put two species into one determinant that mixes them."""

    def __post_init__(self):
        sites = sorted(x for o in self.occupied for x in o)
        if self.canted and (len(self.occupied) != 2 or sites != list(range(self.lattice.n_sites))):
            raise ValueError("A canted state needs two species that together occupy every site once.")

    @cached_property
    def _pairs(self) -> np.ndarray:
        """Number of the parameter that couples two plaquettes."""
        n = len(self.lattice.plaquettes)
        if not self.lattice.periodic:
            low, high = np.sort(np.indices((n, n)), axis=0)
            return low * n + high
        plane, *x = np.unravel_index(np.arange(n), (len(self.lattice.planes), *self.lattice.shape))
        x = np.stack(x)
        return self._pair(plane[:, None], plane, x[:, :, None] - x[:, None])

    def _pair(self, p: np.ndarray, q: np.ndarray, d: np.ndarray) -> np.ndarray:
        """Number of the parameter for plaquettes in the planes `p` and `q`, the first displaced by `d` from the second."""
        planes, shape = len(self.lattice.planes), self.lattice.shape
        there, back = (np.ravel_multi_index(tuple(v), shape, mode="wrap") for v in (d, -d))
        return np.minimum(
            (p * planes + q) * self.lattice.n_sites + there, (q * planes + p) * self.lattice.n_sites + back
        )

    def log_loops(self, params: dict, theta: Array) -> Array:
        r"""$\ln\Psi_G(\theta)$, real for real parameters."""
        theta = self.dressing(params["links"], self.lattice, theta)
        plaquettes, lines = self.lattice.plaquette_traces(theta), self.lattice.line_traces(theta)
        value = 0.0
        for part, p in params["loops"].items():
            b, line = getattr(plaquettes, part), getattr(lines, part)
            value += p["plaquette"] * jnp.sum(b) + p["line"] @ line - b @ p["pair"][self._pairs] @ b / 2
        return value

    def enlarged(self, params: dict, smaller: "GaugeMatter") -> dict:
        r"""The parameters `params` of $\Psi_G$ of the same state on a `smaller` periodic lattice, for this one.

        All other parameters, also those of a `GaugeBackflow`, have the same meaning on both lattices. The couplings of
        two plaquettes are kept up to half of the smaller lattice, where two displacements were one and share
        the value. The closed lines through the origin have another length, and their coefficients start at zero.
        """
        if not (self.lattice.periodic and smaller.lattice.periodic):
            raise ValueError("Both lattices must be periodic.")
        new, old = np.array(self.lattice.shape), np.array(smaller.lattice.shape)
        if np.any(new < old):
            raise ValueError("The lattice of `smaller` must fit into this one.")
        planes = len(self.lattice.planes)
        first, second, *d = np.unravel_index(np.arange(planes**2 * new.prod()), (planes, planes, *new))
        d = np.stack(d, -1)
        d = np.minimum(d, new - d) * np.where(d <= new // 2, 1, -1)
        kept = np.all(2 * abs(d) <= old, axis=1)
        shared = np.sum((2 * abs(d) == old) & (new > old), axis=1)
        source = smaller._pair(first, second, d.T)

        def part(p):
            pair = jnp.where(kept, p["pair"][source] / 2.0**shared, 0)
            return p | {"pair": pair, "line": jnp.zeros_like(p["line"])}

        return params | {"loops": {name: part(p) for name, p in params["loops"].items()}}

    def determinants(self, params: dict) -> list[tuple[Array, list[np.ndarray]]]:
        """Coefficients and starts of every determinant.

        The orbitals that start at the columns of `starts[c]` have the polynomial `coefficients[s, c]` for species `s`.
        """
        colors = self.lattice.group.colors
        identity = np.eye(self.lattice.n_sites * colors)
        starts = [identity[:, color_columns(o, colors)] for o in self.occupied]
        if self.canted:
            return [(params["g"], starts)]
        return [(g[None, None], [D]) for g, D in zip(params["g"], starts, strict=True)]

    def frames(self, params: dict, theta: Array) -> tuple[Array, ...]:
        """Occupied orbitals of every determinant, not normalized. The rows are ordered by species, sites, colors."""
        return self._frames(params, self.backflow(params["links"], self.lattice, theta))

    def _frames(self, params: dict, links: Array) -> tuple[Array, ...]:
        hop, dtype = self.lattice.hop(links), jnp.result_type(links, 1j)

        def orbitals(g, D):
            return orbitals_from_sites(g, hop, self.lattice, np.argmax(D, axis=0), dtype)

        return tuple(
            jnp.block([[orbitals(g, D) for g, D in zip(row, starts, strict=True)] for row in coefficients])
            for coefficients, starts in self.determinants(params)
        )

    def log_norm(self, params: dict, links: Array) -> Array:
        r"""$\sum\ln\det F^\dagger F$ over the determinants, whose orbitals are the `frames` for mapped `links`.

        The first and second derivatives are correct. If the full sites contain a whole sublattice, they follow from one
        diagonalization, see `_log_det_of_sublattice`.
        """
        lattice, hop = self.lattice, self.lattice.hop(links)
        full = [self._full_sublattice(o) for o in self.occupied]
        if self.canted or None in full or jnp.iscomplexobj(params["g"]):
            return sum(log_det(F.conj().T @ F) for F in self._frames(params, links))
        fixed, constant = jax.lax.stop_gradient((params, links))
        value = sum(log_det(F.conj().T @ F) for F in self._frames(fixed, constant))
        expansion = 0
        for g, sites, side in zip(params["g"], self.occupied, full, strict=True):
            extra = color_columns(np.setdiff1d(sites, lattice.sublattices[side]), lattice.group.colors)
            expansion += _log_det_of_sublattice(g, hop, lattice, side, extra)
        return _with_derivatives_of(value, expansion)

    def _full_sublattice(self, sites: tuple[int, ...]) -> int | None:
        """The sublattice whose sites are all among `sites`, if there is one."""
        if self.lattice.sublattices is None:
            return None
        return next((k for k, part in enumerate(self.lattice.sublattices) if set(part) <= set(sites)), None)

    def orbitals(self, params: dict, theta: Array) -> tuple[Array, ...]:
        """One orthonormal frame per determinant."""
        return tuple(f @ orthonormalizer(f) for f in self.frames(params, theta))

    def state(
        self, *, hopping: float = 0.2, flux: float = 0.0, cant: float = 0.0, key: Array | None = None
    ) -> GaugeState | Amplitude:
        r"""A state near strong coupling: $g(h)=1+$ `hopping` $h/b$ with the bound $b$ of the lattice, and $\beta=$ `flux` for $b_p$.

        `cant` is the first value of $\pi/4-\varphi$ for a `canted` state. `key` draws the first parameters of the maps of the links, which start as the identity.
        """
        keys = jax.random.split(jax.random.key(0) if key is None else key)
        lattice, species = self.lattice, len(self.occupied)
        pair = jnp.zeros(
            len(lattice.planes) ** 2 * lattice.n_sites if lattice.periodic else len(lattice.plaquettes) ** 2
        )
        real = {
            "pair": pair,
            "plaquette": jnp.asarray(float(flux)),
            "line": jnp.zeros(lattice.dimension if lattice.periodic else 0),
        }
        loops = {"real": real}
        if lattice.group.complex_traces:
            loops["imag"] = jax.tree.map(jnp.zeros_like, real)
        control = Amplitude({"loops": loops, "links": self.dressing.init(keys[0], lattice)}, self.log_loops)
        if not species:
            return control
        coefficients = jnp.zeros((species, self.degree + 1)).at[:, 0].set(1.0)
        if self.degree:
            coefficients = coefficients.at[:, 1].set(hopping)
        if self.canted:
            angle = jnp.pi / 4 - cant
            mixing = jnp.array([[jnp.cos(angle), jnp.cos(angle)], [jnp.sin(angle), -jnp.sin(angle)]])
            coefficients = mixing[:, :, None] * coefficients
        target = Product((SlaterTarget(),) * (1 if self.canted else species))
        params = {"g": coefficients, "links": self.backflow.init(keys[1], lattice)}
        return GaugeState(control, target, params, self.orbitals, self)
