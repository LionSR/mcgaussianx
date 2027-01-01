r"""Local updates of a classical field coupled to fermions, without diagonalizing for every proposal.

One proposal changes $h$ only on a few sites $S$, by a Hermitian block $\Delta$. With the Green's
function $G(z)=(z-h)^{-1}$ the change of the fermionic weight is a contour integral around the spectrum,

$$
\ln\frac{Z'}{Z}=-\frac{\beta}{2\pi i}\oint dz\,f(z)\,\ln\det\left[1-G_{SS}(z)\Delta\right],
$$

with the Fermi function $f$, whose poles stay outside. The trapezoidal rule on the contour of Hale,
Higham and Trefethen (SIAM J. Numer. Anal. 46, 2505 (2008)) converges exponentially, with a number of
nodes that grows as the logarithm of $\beta$ times the bandwidth. A proposal then needs only
$G_{SS}$ at the nodes, and an accepted one is a low-rank update of $G$. A sweep over $N$ sites costs
$O(N^3)$ instead of $O(N^4)$, and consists of matrix products.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.special import ellipj, ellipkm1

from .moves import Move
from .sampling import CHAINS

__all__ = ["Contour", "LocalSweep", "contour"]


class Contour(NamedTuple):
    r"""Nodes in the upper half plane, relative to the chemical potential, and weights $w$ of $\mathrm{Im}\sum_n w_n\ln D(z_n)$."""

    nodes: Array
    weights: Array
    beta: Array | float
    """Inverse temperature for which the weights hold."""
    radius: Array | float
    r"""Bound on $|\epsilon-\mu|$ inside the contour."""


def _fermi(z: np.ndarray, beta: float) -> np.ndarray:
    decay = np.exp(-beta * np.abs(z.real) - 1j * beta * np.sign(z.real) * z.imag)
    return np.where(z.real > 0, decay, 1) / (1 + decay)


def _quadrature(beta: float, radius: float, half: int) -> tuple[np.ndarray, np.ndarray]:
    """`2 * half` nodes on a contour between the levels in [-radius, radius] and the Matsubara frequencies."""
    # In w = z^2 + m the squared levels fill [m, M] and the poles lie at w <= 0.
    m = (np.pi / beta) ** 2
    M = radius**2 + m
    r = np.sqrt(M / m)
    k, k1 = (r - 1) / (r + 1), 4 * r / (r + 1) ** 2  # modulus, and squared complementary modulus
    K, K1 = ellipkm1(k1), ellipkm1(k**2)
    t = -K + (np.arange(half) + 0.5) * 2 * K / half
    # Jacobi functions of t + i K1 / 2 by the addition formulas.
    s, c, d, _ = ellipj(t, k**2)
    s1, c1, d1, _ = ellipj(K1 / 2, k1)
    q = c1**2 + (k * s * s1) ** 2
    sn = (s * d1 + 1j * c * d * s1 * c1) / q
    cn = (c * c1 - 1j * s * d * s1 * d1) / q
    dn = (d * c1 * d1 - 1j * k**2 * s * c * s1) / q
    w = np.sqrt(m * M) * (1 / k + sn) / (1 / k - sn)
    dw = np.sqrt(m * M) * 2 / k * cn * dn / (1 / k - sn) ** 2 * 2 * K / half
    z = np.sqrt(w - m)
    z = np.where(z.imag < 0, -z, z)
    dz = dw / (2 * z)
    # The other root of z^2 is moved to the upper half plane by complex conjugation.
    nodes = np.concatenate((z, -z.conj()))
    return nodes, -beta / np.pi * _fermi(nodes, beta) * np.concatenate((dz, dz.conj()))


def contour(beta: float, radius: float, tolerance: float = 1e-7, *, nodes: int | None = None) -> Contour:
    r"""Quadrature for levels with $|\epsilon-\mu|\le$ `radius`, accurate to `tolerance` when one level moves anywhere in it.

    `radius` must bound the levels for every field that a chain can visit. Pass `nodes` to fix their
    number, so that contours of several temperatures can be stacked; the tolerance is still checked.
    """
    levels = np.linspace(-radius, radius, 41)
    exact = np.logaddexp(0, -beta * levels)
    exact = exact[:, None] - exact
    for half in range(4, 129, 2) if nodes is None else [nodes // 2]:
        z, w = _quadrature(beta, 1.001 * radius, half)
        ratio = (z[:, None, None] - levels[:, None]) / (z[:, None, None] - levels)
        error = np.max(np.abs(np.einsum("n,nab->ab", w, np.log(ratio)).imag - exact))
        if error < tolerance:
            return Contour(jnp.asarray(z), jnp.asarray(w), beta, radius)
    if nodes is not None:
        raise ValueError(f"{nodes} nodes give an error of {error:.1e}, more than {tolerance:.1e}.")
    raise ValueError(f"No contour reaches {tolerance:.1e} for beta * radius = {beta * radius:.3g}.")


def _eigh(delta: Array) -> tuple[Array, Array]:
    """Levels and modes of a Hermitian block, in closed form for one and two sites.

    A GPU spends more time in a call of its solver library than in all other steps of a proposal.
    """
    if len(delta) == 1:
        return delta[0].real, jnp.ones_like(delta)
    if len(delta) > 2:
        return jnp.linalg.eigh(delta)
    a, b, c = delta[0, 0].real, delta[0, 1], delta[1, 1].real
    angle = jnp.arctan2(2 * jnp.abs(b), a - c) / 2
    phase = jnp.exp(-1j * jnp.angle(b)) if jnp.iscomplexobj(b) else jnp.where(b < 0, -1, 1).astype(b.dtype)
    cos, sin = jnp.cos(angle), jnp.sin(angle)
    half = jnp.hypot((a - c) / 2, jnp.abs(b))
    modes = jnp.array([[cos, -sin], [sin * phase, cos * phase]])
    return (a + c) / 2 + jnp.array([half, -half]), modes


def _log_det_and_solve(g: Array, delta: Array) -> tuple[Array, Array]:
    r"""$\ln\det(1-g\Delta)$ and $\Delta(1-g\Delta)^{-1}$ for blocks `g` at all nodes.

    The logarithm is a sum over the eigenvalues of $\Delta$, added one at a time. Each of these
    rank-one changes moves the levels in one direction, so that its phase stays within $(-\pi,\pi)$ and
    the principal logarithm is the continuous one. The pivots of the elimination are the ratios of
    the determinants before and after each change. They vanish only if a level lies on the contour.
    """
    d, Q = _eigh(delta)
    modes = Q.conj().T
    a = jnp.eye(len(d)) - (modes @ g @ Q) * d
    rows = jnp.concatenate((a, jnp.broadcast_to(modes, a.shape)), axis=2)
    log_det = jnp.zeros(len(g), a.dtype)
    for j in range(len(d)):
        pivot = rows[:, j, j]
        log_det = log_det + jnp.log(pivot)
        row = rows[:, j] / pivot[:, None]
        rows = (rows - rows[:, :, j, None] * row[:, None]).at[:, j].set(row)
    return log_det, (Q * d) @ rows[:, :, len(d) :]


def _product(G: Array, columns: Array, middle: Array, rows: Array, accepted: Array) -> Array:
    """`G + columns @ middle @ rows`, with the arguments of `_short_product`."""
    return G + (columns @ middle) @ rows


def _short_product(G: Array, columns: Array, middle: Array, rows: Array, accepted: Array) -> Array:
    """`G + columns @ middle @ rows`, where the rejected proposals have zero rows and columns in `middle`.

    The product runs over a quarter, a half or all of the proposals, depending on the largest number of accepted ones
    in any chain of the batch.
    """
    proposals = len(accepted)
    k = middle.shape[1] // proposals
    order = jnp.argsort(~accepted)  # accepted proposals first

    def product(size: int) -> Array:
        kept = (order[:size, None] * k + jnp.arange(k)).ravel()
        return _product(G, columns[:, :, kept], middle[:, kept][:, :, kept], rows[:, kept], accepted)

    sizes = -(-proposals // 4), -(-proposals // 2), proposals
    largest = jax.lax.pmax(jnp.sum(accepted), CHAINS)
    return jax.lax.switch(jnp.searchsorted(jnp.array(sizes), largest), [partial(product, n) for n in sizes])


def delayed(attempt: Callable, carry: tuple, inputs: tuple, delays: tuple[int, ...], update: Callable = _product):
    """Scan `attempt` over `inputs`, with products of large matrices in place of many updates of low rank.

    The last entry of `carry` is a matrix `G` with one leading axis, and the first one of `inputs` holds the rows and
    columns `place` that an attempt needs, all different within a group. `attempt(carry, (place, ...))` may only read
    `G[:, :, place]` and `G[:, place]` and may change `G` by `G[:, :, place] @ M @ G[:, place]`. It returns the new
    carry and whether it accepted. `G` is updated after every `delays[0]` attempts, a multiple of `delays[1]`, and so on.
    """
    if not delays:
        return jax.lax.scan(attempt, carry, inputs)

    def group(carry, inputs):
        *others, G = carry
        places, *rest = inputs
        # All changes of the group lie in the rows and columns B, so that G' = G + G[:, B] M G[B, :].
        # The block [[G_BB, 1], [1, 0]] obeys the same update as G and turns its last corner into M.
        B = places.ravel()
        columns, rows = G[:, :, B], G[:, B]
        b = len(B)
        block = bordered(columns[:, B])
        inputs = jnp.arange(b).reshape(places.shape), *rest
        (*others, block), accepted = delayed(attempt, (*others, block), inputs, delays[1:])
        return (*others, update(G, columns, block[:, b:, b:], rows, accepted)), accepted

    inputs = jax.tree.map(lambda a: a.reshape(-1, delays[0], *a.shape[1:]), inputs)
    carry, accepted = jax.lax.scan(group, carry, inputs)
    return carry, accepted.reshape(-1, *accepted.shape[2:])


def bordered(block: Array) -> Array:
    """The matrices `[[block, 1], [1, 0]]`, whose last corner collects the updates of `delayed`."""
    one = jnp.broadcast_to(jnp.eye(block.shape[-1], dtype=block.dtype), block.shape)
    return jnp.block([[block, one], [one, jnp.zeros_like(one)]])


def _delays(n: int, k: int) -> tuple[int, int]:
    """Numbers of proposals between two updates that need the least memory traffic.

    For a matrix of size `n`, proposals that change `k` sites, and the numbers b > a, a proposal reads and writes
    4 (k a)^2 + 4 (k b)^2 / a + n^2 / b entries. The numbers are rounded to powers of two.
    """
    b = (n**2 / 8 * (k / 2) ** (1 / 3)) ** (3 / 7) / k
    a = (b**2 / 2) ** (1 / 3)
    b, a = (2 ** max(0, round(np.log2(m))) for m in (b, a))
    return b, min(a, b)


@dataclass(frozen=True, eq=False)
class LocalSweep:
    r"""`repeat` sweeps of a field of a `ClassicalField`, with low-rank updates.

    A sweep visits the entries in order and leaves out each one with probability 1/8. The omissions do not
    depend on the configuration, so the target distribution stays invariant. Without them, `flip` would
    alternate between two configurations where every proposal is accepted.

    The leading axis of the field `on` counts its entries. A change of entry $e$ may alter $h(x)$
    only within rows and columns `sites[e]`, for instance one site for an ion, the two ends of a link, or
    both spin orbitals of a local moment. `move` is any move without gradient, applied to one entry. The
    state must have a `contour`.

    Before the first of the `repeat` sweeps $G$ is computed by matrix inversion, which takes longer than a sweep. Its
    rounding errors grow from sweep to sweep, see the `drift` of the chains. `delay` holds one or several decreasing
    numbers, each a multiple of the next. After every `delay[0]` entries $G$ is updated by one matrix product. Until
    then only its block for these entries is updated, in the same way after every `delay[1]` entries. By
    default there are two numbers that fit the size of the matrix.
    """

    move: Move
    sites: Any
    on: str | None = None
    repeat: int = 1
    delay: tuple[int, ...] | None = None

    def replace(self, x: Any, value: Any) -> Any:
        """The configuration `x` with a new value of the field."""
        return value if self.on is None else {**x, self.on: value}

    def validate(self, state: Any, x: Any) -> None:
        """Raise an error if `sites`, or the contour of the state, do not fit the configuration `x`."""
        if getattr(state, "contour", None) is None:
            raise ValueError("LocalSweep needs a state with a contour, see ClassicalField.with_contour.")
        value = x if self.on is None else x[self.on]
        sites = np.asarray(self.sites)
        if sites.ndim != 2 or len(sites) != len(value) or any(len(set(s)) < len(s) for s in sites.tolist()):
            raise ValueError("`sites` needs one row of different sites for every entry of the field.")
        if not np.isclose(state.contour.beta, state.beta, rtol=1e-5):
            raise ValueError("The contour belongs to another temperature. Call with_contour after changing beta.")
        h = np.asarray(state.hopping(state.params, x))
        if np.max(np.abs(np.linalg.eigvalsh(h) - state.mu)) > state.contour.radius * (1 + 1e-5):
            raise ValueError("A level lies outside the contour. Pass a larger radius to with_contour.")
        local = np.asarray(self._changes_are_local(state, x))
        if not local.all():
            entry = local.argmin()
            raise ValueError(f"Entry {entry} changes the Hamiltonian outside sites {sites[entry].tolist()}.")

    @partial(jax.jit, static_argnames="self")
    def _changes_are_local(self, state: Any, x: Any) -> Array:
        """Whether one proposal for each entry changes the Hamiltonian only within its `sites`."""
        value = x if self.on is None else x[self.on]
        h = state.hopping(state.params, x)

        def check(inputs):
            entry, S = inputs
            piece, _ = self.move.propose(jax.random.key(entry), value[entry][None], self.move.scale, None)
            new = state.hopping(state.params, self.replace(x, value.at[entry].set(piece[0])))
            return jnp.max(jnp.abs(new - h).at[S[:, None], S].set(0)) <= 1e-6

        return jax.lax.map(check, (jnp.arange(len(value)), jnp.asarray(self.sites)))

    def advance(self, state: Any, scale: Array, x: Any, log_p: Array, key: Array):
        """Sweep one chain; return the position, its log-probability and the acceptance.

        Call it under a `jax.vmap` over the chains with the axis name `CHAINS`, as `Metropolis` does.
        """
        sites = jnp.asarray(self.sites)
        n_entries = len(sites)
        nodes = state.contour.nodes + state.mu

        def attempt(carry, inputs):
            x, gain, G = carry
            place, e, active, key = inputs
            S = sites[e]
            propose_key, accept_key = jax.random.split(key)
            value = x if self.on is None else x[self.on]
            piece, correction = self.move.propose(propose_key, value[e][None], scale, None)
            new = self.replace(x, value.at[e].set(piece[0]))
            delta = (state.hopping(state.params, new) - state.hopping(state.params, x))[S][:, S]
            delta = (delta + delta.conj().T) / 2
            columns, rows = G[:, :, place], G[:, place]
            log_det, middle = _log_det_and_solve(rows[:, :, place], delta)
            fermions = state.species * jnp.sum((state.contour.weights * log_det).imag)
            field = state.beta * (state.potential(state.params, x) - state.potential(state.params, new))
            change = fermions + field
            accept = active & (-jax.random.exponential(accept_key, (), log_p.dtype) < change + correction)
            G = G + jnp.where(accept, columns @ middle, 0) @ rows
            x = jax.tree.map(lambda a, b: jnp.where(accept, a, b), new, x)
            return (x, jnp.where(accept, gain + change, gain), G), accept

        h = state.hopping(state.params, x)
        delays = self.delay or _delays(len(h), sites.shape[1])
        # Indices from `n_entries` on fill up the last group. They are never active.
        order = jnp.arange(-(-n_entries // delays[0]) * delays[0])

        def sweep(carry, key):
            choice, key = jax.random.split(key)
            active = (order < n_entries) & jax.random.bernoulli(choice, 7 / 8, order.shape)
            entries = order % n_entries
            inputs = sites[entries], entries, active, jax.random.split(key, len(order))
            carry, accepted = delayed(attempt, carry, inputs, delays, _short_product)
            return carry, (jnp.sum(accepted), jnp.sum(active))

        # The eigenvectors of `eigh` on a GPU are orthogonal only to 1e-3 in single precision,
        # so G is not computed from them. The inverse is a thousand times more accurate.
        G = jnp.linalg.inv(nodes[:, None, None] * jnp.eye(len(h)) - h)
        keys = jax.random.split(key, self.repeat)
        # The accepted changes are summed from zero and added to `log_p` at the end. In single precision, adding each
        # small change to the large `log_p` would lose digits.
        start = x, jnp.zeros_like(log_p), G
        # The default on recent GPUs keeps only 10 bits of the factors in single precision, too few for `repeat` sweeps.
        with jax.default_matmul_precision("highest"):
            (x, gain, _), (accepted, proposed) = jax.lax.scan(sweep, start, keys)
        return x, log_p + gain, jnp.sum(accepted) / jnp.maximum(1, jnp.sum(proposed)).astype(log_p.dtype)
