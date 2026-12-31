r"""Orbitals that depend on the links and on the occupations of all sites, with exact gauge symmetry.

`GaugeMatter` has Slater determinants at fixed links, so its fermions are correlated only through the links. Here a
network lets the orbitals depend on the occupations as well,

$$
\langle n|\Psi(U)\rangle=\Psi_G(U)\,\frac{\det\big[W(U,N)\big]_{n}}{\sqrt{\det F(U)^\dagger F(U)}},\qquad
W_x(U,N)=\sum_m\big(c_m+\delta_m(x)\big)\big[T_m(h'/b)D\big]_x,\qquad h'_{xy}=(1+a_{xy})\,U_{xy},
$$

where $F$ are the orbitals without the network. The corrections $\delta_m(x)$ and $a_{xy}=a_{yx}^*$ are outputs of a convolutional
network of quantities that no gauge transformation changes: the number $N_{x\alpha}$ of fermions of species $\alpha$ on
site $x$, summed over colors, and the traces of closed loops. The occupation of a single color is not among them.
The operator $N_{x\alpha}$ commutes with every gauge transformation, so the state is a sum over sectors of fixed $N$ of
projected covariant determinants, and Gauss's law holds exactly for U(1), SU(2) and SU(3).

The orbitals depend on what is measured, so Wick's theorem does not apply and the fermions are sampled together with
the links. This is the backflow of Luo and Clark (arXiv:1807.10770) with covariant orbitals. Chen, Luo, Hu and
Clark (arXiv:2212.06835) use backflow for the phase of a compact QED state in the basis of the electric field.

A determinant whose orbitals start at a fixed set of full sites is not translation invariant when fermions are added to
half filling. With `moving`, and without `hops` (below), the state is a superposition of determinants with other full
sites $A$ for them,

$$
\det[W]_n\to\sum_A\varphi_A\det\big[W_{\mathrm{fixed}}\,|\,W_A\big]_n .
$$

Most sets differ from a common core by a few sites. After one factorization of the core every term is a determinant of
the size of the exchanged columns. With `starts` the sets of all full sites are given one by one. An example is a set and the same
set moved by one site: with staggered fermions of small mass, filled even sites and filled odd sites are two vacua of
nearly the same energy, and a small lattice tunnels between them.

Where all fermions of a site have moved together to a neighbor, one determinant is much too small for SU(3), since each
of them moves independently. With `hops` the state is

$$
\det[W]_n\to\sum_{|S|\le h}\prod_{l\in S}\eta_l\varphi_l(U,N)\,\det\big[W\ \text{with the columns of }y_l\text{ replaced by those of }x_l\big]_n,
$$

where $S$ runs over the sets of at most $h$ links $l$ from a full site $y_l$ to an empty site $x_l$ of the start, no two
of them with a common site. The sign $\eta_l$ is the staggered sign of the link to the power of the number of colors,
and $\varphi_l$ is `params["hops"]` at $(N_{x_l},N_{y_l})$ plus an output of the network. All terms follow from one
factorization of $W$: a small determinant for every link, and a few traces for all pairs of links together. The sum is
linear in the determinants, as Gauss's law requires: a product of ratios of determinants over the links would not be.
The number of places with a large correction grows with the volume $V$, so on large lattices $h$ has to grow too, at a
cost of $V^h$. With `moving`, $S$ also takes hops from each of these sites to every empty site, with the free amplitudes
`params["jumps"]` in place of $\eta_l\varphi_l$.

With `charges` there are static charges in the fundamental representation at given sites. A static charge is a fermion
that cannot leave its site, so it is one more row of the determinant,

$$
W_{(x,a),k}=\sum_c\sum_m\big(q_{mc}+\delta_m(x)\big)\big[T_m(h'/b)D_c\big]_{(x,a),k},
$$

with other coefficients $q$ than those of the dynamical fermions. For every pair of charges one more full site is among
the starts $D_c$, that of one of the two charges. If both of its orbitals end at the two charges, they give the string
$\epsilon W(x\to y)$ between them. If a dynamical fermion takes the place of a charge, the string is broken. One
determinant contains both, and the state is a superposition of several with their own coefficients.

The staggered signs of the hopping put half a flux quantum on every plaquette, so that in $h^2$ the two paths across a
plaquette cancel. The magnetic energy prefers their sum. The rows and starts of charges therefore have a second set of
polynomials, of $h'$ without these signs.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.gaussian.fock_slater import bits_to_indices, single_hop_sign
from gaussianx.gaussian.pfaffian import det_smooth
from gaussianx.vqs.conditional import Amplitude
from gaussianx.vqs.occupations import log_slater
from jax import Array

from .maps import check_network, convolve, random_kernel, real_parts
from .matter import GaugeMatter, GaugeState, color_columns, orbitals_from_sites, solve_and_det

__all__ = ["GaugeBackflow"]


def _parity(order: list[int]) -> int:
    """Sign of the permutation that sorts `order`."""
    return (-1) ** sum(a > b for i, a in enumerate(order) for b in order[i + 1 :])


class _Exchanges(NamedTuple):
    """Sets of full sites that differ from a core by equally many sites."""

    numbers: np.ndarray
    """Which of the sets these are."""
    removed: np.ndarray
    """Modes of the core that are not in the set, one row per set."""
    added: np.ndarray
    """Modes of the other sites that are in the set, counted from the first of them."""
    signs: np.ndarray
    """Sign from the order of the columns."""


def _scale(A: Array) -> Array:
    """Largest modulus in `A` as a constant, or one if `A` is zero or empty."""
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(A), initial=0))
    return jnp.where(scale > 0, scale, 1)


def _small_det(M: Array) -> Array:
    """Determinants of matrices `(..., n, n)`, with derivatives that hold at any rank.

    From two to six rows they are sums of products. The second derivatives from a factorization can be wrong by several
    orders of magnitude where several singular values are small, which happens for a few samples in 10^5.
    """
    n = M.shape[-1]
    if n == 2:
        return M[..., 0, 0] * M[..., 1, 1] - M[..., 0, 1] * M[..., 1, 0]
    if n == 3:
        a, b, c = (M[..., k] for k in range(3))
        return jnp.sum(a * jnp.cross(b, c), axis=-1)
    if not 4 <= n <= 6:
        return det_smooth(M)
    # Laplace expansion along the first columns. The size of both blocks is two or three.
    k = n // 2
    rows = np.array(list(combinations(range(n), k)))
    others = np.array([np.setdiff1d(range(n), r) for r in rows])
    signs = (-1.0) ** (rows - np.arange(k)).sum(1)
    return (_small_det(M[..., rows, :k]) * _small_det(M[..., others, k:])) @ signs.astype(M.real.dtype)


def _adjugate(M: Array) -> Array:
    r"""The matrices $\det(M)M^{-1}$ of matrices with two or three rows."""
    if M.shape[-1] == 2:
        return jnp.trace(M, axis1=-2, axis2=-1)[..., None, None] * jnp.eye(2, dtype=M.dtype) - M
    a, b, c = (M[..., k, :] for k in range(3))
    return jnp.stack((jnp.cross(b, c), jnp.cross(c, a), jnp.cross(a, b)), axis=-1)


def _pairs_of_minors(blocks: Array, weights: Array, y: np.ndarray, x: np.ndarray) -> Array:
    r"""$\sum_{l<l'}w_lw_{l'}\det\begin{pmatrix}B_{y_lx_l}&B_{y_lx_{l'}}\\B_{y_{l'}x_l}&B_{y_{l'}x_{l'}}\end{pmatrix}$ for `blocks` $B_{yx}$ of two or three rows.

    For three rows, with the adjugate $\bar a=\det(a)a^{-1}$,

    $$
    \det\begin{pmatrix}a&b\\c&d\end{pmatrix}=\det a\det d-\mathrm{tr}\,\bar ab\bar dc+\mathrm{tr}\,\bar cd\bar ba-\det b\det c,
    $$

    and for two rows it is $\det a\det d-\mathrm{tr}\,\bar ab\bar dc+\det b\det c$. The sum over both links is then the trace of
    the square of a matrix between the $x$. A pair with a common $x$ or $y$ has equal rows or columns and adds zero.
    """
    size = blocks.shape[1]
    # The links of every x in one row, so that the sum over them is part of a matrix product. A short row ends with links
    # of weight zero.
    links = [np.flatnonzero(x == k) for k in range(size)]
    longest = max(map(len, links))
    table = np.array([np.pad(row, (0, longest - len(row)), constant_values=len(x)) for row in links])
    w, y = jnp.append(weights, 0)[table], np.append(y, 0)[table]
    minors, adjugates = _small_det(blocks), _adjugate(blocks)
    own = np.arange(size)[:, None]
    first = jnp.einsum("xk,xkia,xkuaj->xiuj", w, adjugates[y, own], blocks[y], optimize=[(0, 1), (0, 1)])
    third = jnp.einsum("xk,xku->xu", w, minors[y])
    crossed = jnp.sum(third * third.T)
    total = jnp.sum(w * minors[y, own]) ** 2 - jnp.sum(first * first.transpose(2, 3, 0, 1))
    if blocks.shape[-1] == 2:
        return (total + crossed) / 2
    second = jnp.einsum("xk,xkaj,xkuia->xjui", w, blocks[y, own], adjugates[y], optimize=[(0, 1), (0, 1)])
    return (total + jnp.sum(second * second.transpose(2, 3, 0, 1)) - crossed) / 2


def _log_superposition(core: Array, others: Array, weights: Array, exchanges: list[_Exchanges]) -> Array:
    r"""$\ln\sum_A\varphi_A\det W_A$, where the columns of $W_A$ are those of `core` and `others` in the set $A$.

    With $B$ the columns of `core` and constant columns that make it square, $B^{-1}W_A$ is the unit matrix apart from
    the columns that are not in the core. Every determinant is therefore that of $B$ times one of the size of these
    columns, for any constant columns.
    """
    size, constant = core.shape[1], len(core) - core.shape[1]
    # With random columns B is invertible whenever the columns of the core are independent.
    fill = np.random.default_rng(0).normal(size=(2, len(core), constant))
    B = jnp.concatenate((core, _scale(core) * jnp.asarray(fill[0] + 1j * fill[1], core.dtype)), axis=1)
    # If the columns of the core are linearly dependent, the phase and the whole sum are zero, although other sets can
    # contribute. This has measure zero, unless the polynomials are too short to connect the core to the occupied modes.
    solved, phase, log = solve_and_det(B, others)
    inside, rest = solved[:size], solved[size:]
    # Determinants of small entries would underflow in single precision.
    scale = _scale(rest)
    rest /= scale
    total = 0
    for e in exchanges:
        rows = inside[e.removed[:, :, None], e.added[:, None]]
        last = jnp.moveaxis(rest[:, e.added], 1, 0)
        # The derivatives of `jnp.linalg.det` are wrong for singular terms, next to which others can be large.
        total += (weights[e.numbers] * e.signs) @ _small_det(jnp.concatenate((rows, last), axis=1))
    return jnp.log(phase * total) + log + constant * jnp.log(scale)


def _log_mean_minor(gram: Array, size: int, exchanges: list[_Exchanges]) -> Array:
    r"""Logarithm of the mean of $\det G_{AA}$ over the sets $A$. The first `size` modes of the positive matrix $G$ are the core.

    Exchanging the roles of input and output for the core gives a matrix whose minors on the exchanged modes are
    $\det G_{AA}/\det G_{CC}$.
    """
    top, side = gram[:size, :size], gram[:size, size:]
    solved, phase, log = solve_and_det(top, jnp.concatenate((jnp.eye(size, dtype=top.dtype), side), axis=1))
    log = jnp.where(phase == 0, jnp.nan, log)  # the other results have no meaning then
    inverse, inside = solved[:, :size], solved[:, size:]
    exchanged = jnp.block([[inverse, -inside], [inside.conj().T, gram[size:, size:] - side.conj().T @ inside]])
    logs = []
    for e in exchanges:
        modes = np.concatenate((e.removed, size + e.added), axis=1)
        logs.append(jnp.linalg.slogdet(exchanged[modes[:, :, None], modes[:, None]])[1])
    logs = jnp.concatenate(logs)
    return log + jax.nn.logsumexp(logs) - jnp.log(len(logs))


def _distinct(starts: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """The different modes at which the columns of all `starts` begin, and where that of each column is among them."""
    return np.unique(np.argmax(np.concatenate(starts, axis=1), axis=0), return_inverse=True)


@dataclass(frozen=True)
class GaugeBackflow:
    """Backflow for the determinants of `matter`, from `layers` convolutions with `width` channels.

    `state(traced)` continues a state of `matter` and, without the options below, starts equal to it. A configuration is
    a dictionary with the fields `links` and `on`; the occupations are ordered by species, then sites, then colors, as in
    `KogutSusskind.sampled`.

    `moving` are sites of the only species in `matter.occupied`. Without `hops`, the state is then a superposition over
    all sets of `len(moving)` sites, taken from `moving` and the empty sites, with one free amplitude per set in
    `params["moving"]`, real and imaginary parts. The wavefunction is linear in them. The number of sets is a binomial
    coefficient, so this is meant for a few added baryons.

    `starts` gives the sets of all full sites directly, instead of `moving`. The sites that are in every set are fixed,
    and the amplitudes of the sets are again in `params["moving"]`.

    `hops` is the largest number $h$ of hops of whole sites in one term, 0, 1 or 2. `params["hops"]` are the amplitudes
    of a link for every $(N_x,N_y)$, zero at the start, and the network adds to them. With `hops`, `moving` gives no
    superposition over sets. Instead, each of these sites also hops to every empty site, with the amplitudes
    `params["jumps"]` of shape `(2, moving, empty)`, zero at the start and without an addition from the network. An
    added baryon needs this: all its neighbors are full.

    `charges` are the sites of static charges of SU(2), an even number, and consecutive entries form a pair. The
    configuration then has the field `charge`, occupations of two colors per charge, one of them full.
    """

    matter: GaugeMatter
    width: int = 16
    layers: int = 2
    kernel: int = 3
    links: str = "link"
    on: str = "fermion"
    moving: tuple[int, ...] = ()
    starts: tuple[tuple[int, ...], ...] = ()
    hops: int = 0
    charges: tuple[int, ...] = ()
    determinants: int = 4
    """Number of determinants with `charges`."""
    charge: str = "charge"

    def __post_init__(self):
        check_network("GaugeBackflow", self.matter.lattice, self.kernel)
        if self.moving and (len(self.matter.occupied) != 1 or not set(self.moving) <= set(self.matter.occupied[0])):
            raise ValueError("`moving` needs a single species and sites that it occupies.")
        if self.starts and (
            self.moving
            or len(self.matter.occupied) != 1
            or len({frozenset(A) for A in self.starts}) != len(self.starts)
            or any(len(A) != len(set(A)) or len(A) != len(self.matter.occupied[0]) for A in self.starts)
            or not set().union(*self.starts) <= set(range(self.matter.lattice.n_sites))
        ):
            raise ValueError(
                "`starts` needs a single species, no `moving`, and different sets of as many sites as are full."
            )
        if self._superposed and self.matter.lattice.group.colors == 1:
            raise ValueError("`moving` and `starts` need SU(N): for U(1) the full sites fix the static charges.")
        if self.hops not in (0, 1, 2):
            raise ValueError("`hops` is 0, 1 or 2.")
        if self.hops and (
            self.starts or self.charges or len(self.matter.occupied) != 1 or self.matter.lattice.group.colors == 1
        ):
            raise ValueError("`hops` needs SU(N), a single species, and no `starts` or `charges`.")
        if self.charges and (
            self._superposed
            or len(self.matter.occupied) != 1
            or len(self.charges) % 2
            or self.matter.lattice.group.colors != 2
        ):
            raise ValueError("`charges` needs SU(2), a single species, no `moving` or `starts`, and pairs of charges.")
        if len(set(self.charges)) != len(self.charges) or not set(self.charges) <= set(
            range(self.matter.lattice.n_sites)
        ):
            raise ValueError("`charges` needs different sites of the lattice.")

    @property
    def _superposed(self) -> bool:
        return bool(self.starts or (self.moving and not self.hops))

    @cached_property
    def _sets(self) -> tuple[list[int], list[int], list[_Exchanges]]:
        """The core, the other sites, and how the sets of full sites differ from the core."""
        full = self.matter.occupied[0]
        if self.starts:
            sets = [set(A) for A in self.starts]
        else:
            fixed = set(full) - set(self.moving)
            free = [x for x in range(self.matter.lattice.n_sites) if x not in fixed]
            sets = [fixed | set(A) for A in combinations(free, len(self.moving))]
        # The core has at most as many sites as are full, so that its columns are linearly independent.
        count = Counter(x for A in sets for x in A)
        core = sorted(x for x, k in count.most_common(len(full)) if 2 * k > len(sets))
        others = sorted(set(count) - set(core))
        common = set.intersection(*sets)
        groups = {}
        for number, A in enumerate(sets):
            removed = [k for k, x in enumerate(core) if x not in A]
            added = [k for k, x in enumerate(others) if x in A]
            # The columns after the exchange, and their order in the definition: sites of all sets first, then the others.
            order = core.copy()
            for k, x in zip(removed, added, strict=False):
                order[k] = others[x]
            order += [others[x] for x in added[len(removed) :]]
            place = {x: k for k, x in enumerate(sorted(common) + sorted(A - common))}
            groups.setdefault(len(added), []).append((number, removed, added, _parity([place[x] for x in order])))
        colors, exchanges = self.matter.lattice.group.colors, []
        # A permutation of sites permutes blocks of `colors` columns.
        for group in groups.values():
            numbers, removed, added, signs = (np.array(v) for v in zip(*group, strict=True))
            modes = (color_columns(v, colors) for v in (removed, added))
            exchanges.append(_Exchanges(numbers, *modes, signs**colors))
        return core, others, exchanges

    @property
    def _superpositions(self) -> int:
        """Number of determinants with their own amplitude."""
        return sum(len(e.numbers) for e in self._sets[2])

    @property
    def _rows(self) -> int:
        """Kinds of rows with their own corrections: the species, and the static charges."""
        return len(self.matter.occupied) + bool(self.charges)

    @property
    def _outputs(self) -> int:
        """Per site and kind of row: corrections of all coefficients and of the hops along every axis, real and imaginary.

        With `hops` as many more, for the amplitudes of the links.
        """
        return 2 * self._rows * (self.matter.degree + 1 + self.matter.lattice.dimension * (1 + bool(self.hops)))

    def init(self, key: Array) -> dict:
        """Random hidden layers and zero output, so that the corrections start at zero."""
        lattice = self.matter.lattice
        loops = len(lattice.planes) + lattice.dimension  # plaquettes and closed lines
        inputs = self._rows + 1 + loops * (1 + lattice.group.complex_traces)
        sizes = [inputs, *[self.width] * self.layers]
        hidden = [
            {
                "kernel": random_kernel(k, lattice, b, a, self.kernel),
                "bias": jnp.zeros(b),
            }
            for k, a, b in zip(jax.random.split(key, self.layers), sizes[:-1], sizes[1:], strict=True)
        ]
        return {"hidden": hidden, "out": jnp.zeros((self._outputs, sizes[-1], *(self.kernel,) * lattice.dimension))}

    def corrections(self, params: dict, links: Array, numbers: Array) -> tuple[Array, Array, Array]:
        r"""$\delta_m(x)$ of shape `(rows, degree + 1, sites)` and $a_l$ of shape `(rows, links)`, see `_rows`.

        `numbers` are those of the fermions, of shape `(species, sites)`.
        The last result is added to the amplitudes `params["hops"]` of the links. Its shape is `(rows, links)` with `hops`
        and `(rows, 0)` without.
        """
        lattice = self.matter.lattice
        number = numbers * 2 / lattice.group.colors - 1
        traces = jnp.concatenate(
            (lattice.plaquette_traces(links).reshape(-1, lattice.n_sites), lattice.lines_through(links))
        )
        if self.charges:
            number = jnp.concatenate((number, jnp.zeros((1, lattice.n_sites)).at[0, np.array(self.charges)].set(1)))
        image = jnp.concatenate((number, lattice.signs[None], *real_parts(lattice, traces)), dtype=links.dtype)
        image = image.reshape(-1, *lattice.shape)
        for depth, layer in enumerate(params["hidden"]):
            new = jnp.tanh(convolve(layer["kernel"], image, layer["bias"]))
            image = image + new if depth else new
        real, imag = convolve(params["out"], image).reshape(2, self._rows, -1, lattice.n_sites)
        out = real + 1j * imag
        orders = self.matter.degree + 1
        delta, amplitudes, site_hops = jnp.split(out, [orders, orders + lattice.dimension], axis=1)
        return delta, amplitudes.reshape(self._rows, -1), site_hops.reshape(self._rows, -1)

    def log_psi(self, params: dict, c: dict) -> Array:
        """Logarithm of the amplitude of links and occupations."""
        matter, lattice = self.matter, self.matter.lattice
        theta, n = c[self.links], c[self.on]
        links = matter.backflow(params["target"]["links"], lattice, theta)
        value = matter.log_loops(params["control"], theta)
        if self.hops:
            value -= matter.log_norm(params["target"], links) / 2
            return value + self._log_hops(n, *self._orbitals_of_hops(params, theta, links, self._numbers(n)))
        row, _ = self._rows_of_orbitals(params, theta, links, self._numbers(n))
        if self._superposed:
            return value + self._log_moving(params, links, n, row)
        if self.charges:
            return value + self._log_charged(params, links, c, row)
        value -= matter.log_norm(params["target"], links) / 2
        first = 0
        size = lattice.n_sites * lattice.group.colors
        for coefficients, starts in matter.determinants(params["target"]):
            species = len(coefficients)
            W = jnp.concatenate([row(first + s, g, starts) for s, g in enumerate(coefficients)])
            value += log_slater(W, n[first * size : (first + species) * size])
            first += species
        return value

    def _numbers(self, n: Array) -> Array:
        """The number of fermions of every species on every site."""
        return n.reshape(len(self.matter.occupied), self.matter.lattice.n_sites, -1).sum(-1)

    def _rows_of_orbitals(self, params: dict, theta: Array, links: Array, numbers: Array) -> tuple[Callable, Array]:
        """A function for the orbitals of one kind of rows, and the additions of the network to `params["hops"]`."""
        lattice = self.matter.lattice
        delta, amplitudes, site_hops = self.corrections(params["network"], theta, numbers)

        def row(s, coefficients, starts, signs=1):
            """Orbitals of one species that start at each of `starts`. `signs` multiply the hops along all links."""
            hop = lattice.hop(links, signs * (1 + amplitudes[s]))
            start, shared = _distinct(starts)
            columns = jnp.repeat(coefficients, np.array([D.shape[1] for D in starts]), axis=0)
            corrections = jnp.repeat(delta[s], lattice.group.colors, axis=1)
            all_coefficients = columns.T[:, None] + corrections[..., None]
            return orbitals_from_sites(all_coefficients, hop, lattice, start, delta.dtype, shared)

        return row, site_hops

    @cached_property
    def _tables_of_hops(self) -> tuple[np.ndarray, ...]:
        """The full and the empty sites, and for the hops along links the link, the empty site x and the full site y."""
        lattice = self.matter.lattice
        full = np.array(self.matter.occupied[0])
        empty = np.setdiff1d(np.arange(lattice.n_sites), full)
        # On two sites in one direction two links join the same sites.
        directed = [(k, *ends) for k, link in enumerate(lattice.links.tolist()) for ends in (link, link[::-1])]
        link, x, y = np.array([(k, x, y) for k, x, y in directed if x in empty and y in full]).T
        return full, empty, link, x, y

    def _orbitals_of_hops(self, params: dict, theta: Array, links: Array, numbers: Array) -> tuple[Array, Array]:
        """The orbitals on all modes that start at the full sites and then at the empty ones, and the amplitudes of all hops.

        They depend on the fermions only through their `numbers` on the sites.
        """
        lattice, colors = self.matter.lattice, self.matter.lattice.group.colors
        full, empty, link, x, y = self._tables_of_hops
        row, site_hops = self._rows_of_orbitals(params, theta, links, numbers)
        table = params["hops"][0] + 1j * params["hops"][1]
        signs = jnp.asarray(lattice.signs_of_hops[link] ** colors, theta.dtype)
        weights = signs * (table[numbers[0, x], numbers[0, y]] + site_hops[0, link])
        if self.moving:
            weights = jnp.concatenate((weights, (params["jumps"][0] + 1j * params["jumps"][1]).ravel()))
        start = np.eye(lattice.n_sites * colors)[:, color_columns(np.concatenate((full, empty)), colors)]
        W = row(0, params["target"]["g"][:1], [start])
        # Close to a zero of the first determinant large terms cancel, see `_log_moving`. In single precision the kinetic
        # energy is wrong by order one where this determinant is 400 times smaller than usual, and a few such samples stop
        # a minimization.
        return W.astype(jnp.result_type(W, jnp.complex128)), weights

    def _log_hops(self, n: Array, W: Array, weights: Array) -> Array:
        """The sum over sets of hops of whole sites, for orbitals that are not normalized."""
        size = self.matter.lattice.group.colors * len(self.matter.occupied[0])
        W = W[bits_to_indices(n, size)]
        solved, phase, log = solve_and_det(W[:, :size], W[:, size:])
        return log + jnp.log(phase * self._sum_of_hops(solved, weights))

    def _sum_of_hops(self, solved: Array, weights: Array) -> Array:
        """The sum over sets of hops, divided by the determinant without them.

        `solved` are the orbitals of the empty sites as combinations of those of the full sites.
        """
        colors = self.matter.lattice.group.colors
        full, empty, _, x, y = self._tables_of_hops
        if self.moving:
            y = np.concatenate((y, np.repeat(self.moving, len(empty))))
            x = np.concatenate((x, np.tile(empty, len(self.moving))))
        # For every hop, the place of y among the full sites and that of x among the empty sites.
        of_y, of_x = (np.argmax(sites[:, None] == places, axis=0) for sites, places in ((full, y), (empty, x)))
        blocks = solved.reshape(len(full), colors, len(empty), colors).swapaxes(1, 2)
        total = 1 + jnp.sum(weights * _small_det(blocks[of_y, of_x]))
        if self.hops == 2 and min(len(full), len(empty)) > 1:  # otherwise any two links have a common site
            total += _pairs_of_minors(blocks, weights, of_y, of_x)
        return total

    def hopped(self, params: dict, c: dict, to: Array, origin: Array) -> Array | None:
        r"""$\psi(y)/\psi(c)$ for every $y$ with one fermion of `c` moved from the mode `origin` to `to`, along links.

        The result has a meaning only where `origin` is occupied and `to` is empty. All moves from one site to another, whatever the colors,
        give the same numbers of fermions on the sites, and therefore the same orbitals. Of these orbitals on the occupied
        modes of `c`, let $M$ be the columns that start at the full sites and $R$ those that start at the empty sites. A
        move replaces one row $r$ of $(M,R)$ by $(w,v)$, so that $\det M$ changes by the factor $\rho=wM^{-1}e_r$, and
        $S=M^{-1}R$ by $M^{-1}e_r(v-wS)/\rho$. Without `hops` there is no such method, and the result is None.
        """
        if not self.hops:
            return None
        lattice, colors = self.matter.lattice, self.matter.lattice.group.colors
        theta, n = c[self.links], c[self.on]
        links = self.matter.backflow(params["target"]["links"], lattice, theta)
        numbers, size = self._numbers(n), colors * len(self.matter.occupied[0])
        occupied = bits_to_indices(n, size)
        here = self._log_hops(n, *self._orbitals_of_hops(params, theta, links, numbers))

        ends = np.unique(np.concatenate((lattice.links, lattice.links[:, ::-1])), axis=0)
        end_of = np.zeros((lattice.n_sites,) * 2, int)
        end_of[tuple(ends.T)] = np.arange(len(ends))

        def factorize(end):
            x, y = end
            W, weights = self._orbitals_of_hops(params, theta, links, numbers.at[0, x].add(1).at[0, y].add(-1))
            # The rows of the fermions on y, one per color. That of an empty color is not used.
            rows = jnp.searchsorted(occupied, colors * y + jnp.arange(colors))
            unit = (jnp.arange(size)[:, None] == rows).astype(W.dtype)
            M = W[occupied]
            solved, phase, log = solve_and_det(M[:, :size], jnp.concatenate((M[:, size:], unit), axis=1))
            solved, unit = solved[:, :-colors], solved[:, -colors:]
            same = self._sum_of_hops(solved, weights)
            return W.reshape(-1, colors, W.shape[1])[x], weights, solved, unit, same, phase, log

        # In batches, since all orbitals or all changed matrices at once would take most of the memory of a local energy.
        W, weights, solved, unit, same, phase, log = jax.lax.map(factorize, jnp.asarray(ends), batch_size=64)

        def ratio(move):
            i, j = move
            k = ends_of[i // colors, j // colors]
            w, u, S = W[k, i % colors], unit[k, :, j % colors], solved[k]
            factor = w[:size] @ u
            change = jnp.outer(u, w[size:] - w[:size] @ S)
            # In a change of rank one every minor is linear, so the sum over hops at S + z change is a + bz, and the result
            # is factor * (a + b / factor). Where the factor nearly vanishes, z = 1 / factor would lose all digits, so z
            # is limited to where both terms are equally large. `same` is a, which all colors share.
            z = (1 + jnp.max(jnp.abs(S))) / jnp.maximum(jnp.max(jnp.abs(change)), 1e-30)
            z = jnp.where(jnp.abs(factor) * z > 1, 1 / jnp.where(factor == 0, 1, factor), z)
            z = jax.lax.stop_gradient(z)  # the result does not depend on it
            value = phase[k] * (factor * same[k] + (self._sum_of_hops(S + z * change, weights[k]) - same[k]) / z)
            return single_hop_sign(n, j, i) * value * jnp.exp(log[k] - here)

        ends_of = jnp.asarray(end_of)
        return jax.lax.map(ratio, (to, origin), batch_size=256)

    def _log_moving(self, params: dict, links: Array, n: Array, row: Callable) -> Array:
        r"""The superposition of determinants, divided by the root of the mean of $\det F_A^\dagger F_A$.

        This factor is gauge invariant and does not depend on $\varphi$, so that the state is linear in $\varphi$.
        """
        lattice, colors = self.matter.lattice, self.matter.lattice.group.colors
        core, others, exchanges = self._sets
        weights = params["moving"][0] + 1j * params["moving"][1]
        g = params["target"]["g"][:1]
        modes = color_columns(core + others, colors)
        start = np.eye(lattice.n_sites * colors)[:, modes]
        size = colors * len(core)

        occupied = bits_to_indices(n, colors * len(self.matter.occupied[0]))
        W = row(0, g, [start])[occupied]
        F = orbitals_from_sites(g[0], lattice.hop(links), lattice, modes, W.dtype)
        gram = F.conj().T @ F
        # Close to a zero of the determinant of the core, large terms cancel. Single precision is too little for that,
        # so these sums use double precision if it is enabled.
        W, gram, weights = (v.astype(jnp.result_type(v, jnp.complex128)) for v in (W, gram, weights))
        value = _log_superposition(W[:, :size], W[:, size:], weights, exchanges)
        return value - _log_mean_minor(gram, size, exchanges) / 2

    def _log_charged(self, params: dict, links: Array, c: dict, row: Callable) -> Array:
        r"""The determinants with the rows of the static charges, divided by the root of the mean of $\det F^\dagger F$.

        $F$ has the orbitals without the network, on all dynamical modes and those of the charges. It counts states
        without exactly one color per charge too, so this factor is not the norm of the fermions, but it is gauge invariant.
        """
        lattice, occupied = self.matter.lattice, self.matter.occupied[0]
        colors, count = lattice.group.colors, self.determinants
        identity = np.eye(lattice.n_sites * colors)
        # Every other determinant starts at the second charge of each pair, so that both ends of a string are alike.
        sites = [x for k in range(count) for x in (occupied, self.charges[k % 2 :: 2])]
        starts = [identity[:, color_columns(x, colors)] for x in sites]
        modes = color_columns(self.charges, colors)

        def plain(light, heavy, signs):
            """Both kinds of rows without the network. They have the same hops, so $h$ acts only once."""
            start, shared = _distinct(starts)
            widths = np.array([D.shape[1] for D in starts])
            columns = jnp.concatenate([jnp.repeat(q, widths, axis=0) for q in (light, heavy)])
            dtype = jnp.result_type(links, 1j)
            hop = lattice.hop(links, signs)
            both = orbitals_from_sites(columns.T[:, None], hop, lattice, start, dtype, np.tile(shared, 2))
            light, heavy = jnp.split(both, 2, axis=1)
            return jnp.concatenate((light, heavy[modes]))

        W = F = 0
        all_signs = jnp.asarray(np.stack((np.ones(lattice.n_links), lattice.signs_of_hops)), links.dtype)
        for q, signs in zip(params["charges"], all_signs, strict=True):
            light, heavy = q.reshape(2, 2 * count, -1)
            W += jnp.concatenate((row(0, light, starts, signs), row(1, heavy, starts, signs)[modes]))
            F += plain(light, heavy, signs)
        W, F = (jnp.moveaxis(v.reshape(len(v), count, -1), 1, 0) for v in (W, F))
        bits = jnp.concatenate((c[self.on], c[self.charge]))
        W = W[:, bits_to_indices(bits, W.shape[-1])]
        # The largest determinant becomes one. A logarithm of each would have no derivative where one of them vanishes.
        scale = jax.lax.stop_gradient(jnp.max(jnp.linalg.slogdet(W)[1])) / W.shape[-1]
        scale = jnp.where(jnp.isfinite(scale), scale, 0)
        weights = params["weights"][0] + 1j * params["weights"][1]
        norms = jnp.linalg.slogdet(F.conj().mT @ F)[1]
        norm = jax.nn.logsumexp(norms) - jnp.log(count)
        return jnp.log(weights @ det_smooth(W * jnp.exp(-scale))) + W.shape[-1] * scale - norm / 2

    def _string(self, g: Array) -> Array:
        """Coefficients of the vacuum times the shortest strings between the charges of each pair, for one determinant."""
        lattice = self.matter.lattice
        a, b = (
            np.array(np.unravel_index(self.charges, lattice.shape)).reshape(lattice.dimension, -1, 2).transpose(2, 0, 1)
        )
        steps = np.abs(a - b)
        if lattice.periodic:
            steps = np.minimum(steps, np.array(lattice.shape)[:, None] - steps)
        lengths = np.unique(steps.sum(0))
        if max(lengths) >= len(g):
            raise ValueError("The degree of the polynomial must reach the distance of the charges.")
        # Without the signs of the hops, in which shortest paths would cancel. T_n(h/b) contains 2^(n-1) (h/b)^n.
        heavy = np.zeros(len(g))
        heavy[0] = 1
        heavy[lengths] = lattice.bound**lengths / 2.0 ** (lengths - 1)
        return jnp.zeros((2, 2, 1, 2, len(g)), g.dtype).at[0, 0, :, 0].set(g).at[1, 1, :, 1].set(heavy)

    def state(self, traced: GaugeState, key: Array | None = None, string: bool = False) -> Amplitude:
        """The state `traced` of `matter` with sampled fermions and a network that is still zero.

        With `starts`, or `moving` without `hops`, the first amplitudes have random phases, and the state is not equal to
        `traced`.

        With `charges` the state starts near a broken string, where fermions screen the charges, or with `string` near
        the vacuum times an unbroken string. The minimization did not find an unbroken string from the first start, and a
        mixture of both starts kept a high energy, so compare the energies of the two.
        """
        if traced.matter != self.matter:
            raise ValueError("`traced` must be a state of `matter`.")
        key = jax.random.key(0) if key is None else key
        network = self.init(key)
        params = {"control": traced.control.params, "target": traced.params, "network": network}
        if self._superposed:
            # Random phases, since a symmetric start would stay in its symmetry sector.
            phase = 2 * jnp.pi * jax.random.uniform(jax.random.fold_in(key, 100), self._superpositions)
            params["moving"] = jnp.array([jnp.cos(phase), jnp.sin(phase)])
        if self.hops:
            colors = self.matter.lattice.group.colors
            params["hops"] = jnp.zeros((2, colors + 1, colors + 1))
            if self.moving:
                empty = self.matter.lattice.n_sites - len(self.matter.occupied[0])
                params["jumps"] = jnp.zeros((2, len(self.moving), empty))
        if self.charges:
            # Near the polynomial of the vacuum. Equal rows for a charge and a fermion on its site would exclude each other.
            g = traced.params["g"][0]
            keys = jax.random.split(jax.random.fold_in(key, 100))
            # Axes: hops with and without the staggered signs, rows of fermions and of charges, determinants, starts at
            # the full sites and at the charges, degrees.
            noise = jax.random.normal(keys[0], (2, 2, self.determinants, 2, len(g)), g.dtype)
            q = (g * (1 + noise / 2) / 2).at[:, 0, :, 0].set(jnp.stack((g, 0 * g))[:, None])
            params["charges"] = self._string(g) + g * noise / 20 if string else q
            phase = 2 * jnp.pi * jax.random.uniform(keys[1], self.determinants)
            params["weights"] = jnp.array([jnp.cos(phase), jnp.sin(phase)])
        return Amplitude(params, self.log_psi)
