"""Second derivatives of a gauge state along the links, for the electric energy."""

from collections.abc import Callable
from functools import lru_cache

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.geometry import forward_laplacian
from gaussianx.vqs.conditional import Amplitude, Between
from jax import Array

from .lattice import GaugeLattice
from .maps import Identity
from .matter import GaugeState, chebyshev, orthonormalizer
from .peps import peps_of

__all__ = ["laplacian"]


def laplacian(state: Amplitude | GaugeState | Between, theta: Array, lattice: GaugeLattice) -> Array:
    r"""$\langle\Psi'(\theta)|\sum_s\partial_s^2\Psi(y(s))\rangle/\langle\Psi'(\theta)|\Psi(\theta)\rangle$ at $s=0$.

    The displacements $s$ of the links along the group, `group.displace`, start at $y(0)=\theta$. The bra $\Psi'$
    is the state itself, or that of a `Between`. An `Amplitude` is a function of the links without fermions.
    That of a `GaussianPEPS` has its own derivatives of low rank.

    $F(y)$ are the orbitals of `GaugeMatter.frames`. The orbitals $\tilde W(y)=F(y)R$ keep the normalization $R$ of
    $y=\theta$, where $\tilde W=W$ is orthonormal, and $W'$ are the orbitals of the bra. The logarithm of the overlap is
    $\ln\det W'^\dagger\tilde W-\frac12\ln\det\tilde W^\dagger\tilde W$. With $X=(W'^\dagger W)^{-1}W'^\dagger$ and
    $A=W^\dagger\partial\tilde W$ its derivatives are $\mathrm{tr}X\partial\tilde W-\mathrm{Re\,tr}A$ and
    $\mathrm{tr}X\partial^2\tilde W-\mathrm{tr}(X\partial\tilde W)^2-\mathrm{Re\,tr}W^\dagger\partial^2\tilde W+\mathrm{Re\,tr}A^2-(\|\partial\tilde W\|^2-\|A\|^2)$.
    They are summed over the determinants and added to those of $\ln\Psi_G$. Every term of the result is the
    second derivative plus the square of the first.
    """
    bra, ket = (state.bra, state.ket) if isinstance(state, Between) else (state, state)
    group = lattice.group
    shape = lattice.n_links, group.dimension
    size = shape[0] * shape[1]
    links = ket if isinstance(ket, Amplitude) else ket.control
    peps = peps_of(links)
    if peps is not None:
        first, second = peps.derivatives(links.params, theta)
    else:
        loops = lambda s: links.log_psi(links.params, group.displace(theta, s.reshape(shape)))
        _, first, second = forward_laplacian(loops, jnp.zeros(size, theta.dtype), jnp.ones(size, theta.dtype))
    if not isinstance(ket, Amplitude):
        # Without a map, one link changes one block of the hopping matrix, and the derivatives have low rank.
        fermions = _local if isinstance(ket.matter.backflow, Identity) else _dense
        for one, two in fermions(bra, ket, theta):
            first, second = first + one, second + two
    return second + jnp.sum(first**2)


def _two_derivatives(f: Callable, x: Array, v: Array) -> tuple:
    """The first and second derivatives of `f` at `x` along `v`."""
    return jax.jvp(lambda y: jax.jvp(f, (y,), (v,))[1], (x,), (v,))


def _dense(bra: GaugeState, ket: GaugeState, theta: Array, batch: int = 16) -> list[tuple[Array, Array]]:
    """The first derivatives and the sum of the second ones, per determinant, for any dependence on the links.

    All directions at once would need the orbitals of a sample once per link, so `batch` of them are treated together.
    """
    matter, group = ket.matter, ket.matter.lattice.group
    shape = matter.lattice.n_links, group.dimension
    size = shape[0] * shape[1]
    scales = [orthonormalizer(f) for f in matter.frames(ket.params, theta)]

    def orbitals(s):
        frames = matter.frames(ket.params, group.displace(theta, s.reshape(shape)))
        return tuple(f @ R for f, R in zip(frames, scales, strict=True))

    own = orbitals(jnp.zeros(size, theta.dtype))
    left = [_left_inverse(w, v) for w, v in zip(bra.map(bra.params, theta), own, strict=True)]

    def along(directions):
        count = len(directions)
        moved = lambda e: orbitals(e @ directions)
        _, *derivatives = forward_laplacian(moved, jnp.zeros(count, theta.dtype), jnp.ones(count, theta.dtype))
        values = []
        for X, W, d, dd in zip(left, own, *derivatives, strict=True):
            A, B = W.conj().T @ d, X @ d
            one = jnp.trace(B, axis1=1, axis2=2) - jnp.trace(A, axis1=1, axis2=2).real
            two = jnp.sum(X * dd.T) - jnp.sum(B * B.mT) - jnp.sum(W.conj() * dd).real - jnp.sum(jnp.abs(d) ** 2)
            values.append((one, two + jnp.sum(jnp.abs(A + A.conj().mT) ** 2) / 2))
        return values

    # Rows of zeros fill the last batch and add nothing.
    batch = min(batch, size)
    count = -(-size // batch)
    values = jax.lax.map(along, jnp.eye(count * batch, size, dtype=theta.dtype).reshape(count, batch, size))
    return [(one.ravel()[:size], jnp.sum(two)) for one, two in values]


def _left_inverse(bra: Array, orbitals: Array) -> Array:
    """$X$ of `laplacian`, with $X$ `orbitals` $=1$."""
    return jnp.linalg.solve(bra.conj().T @ orbitals, bra.conj().T)


def _local(bra: GaugeState, ket: GaugeState, theta: Array) -> list[tuple[Array, Array]]:
    r"""The same as `_dense` for orbitals that are a polynomial of the bare hopping matrix.

    A displacement of a link changes $H=h/b$ by a matrix $\partial H$ between its two sites. The polynomial changes by
    $\sum a_{pq}T_p(H)\,\partial H\,T_q(H)$ and $2\sum b_{pqr}T_p\,\partial H\,T_q\,\partial H\,T_r$, so every trace needs only
    the blocks at the two sites of products such as $T_qD\,X\,T_p$. All links together cost as much as a few products
    of matrices of the size of the lattice.

    The rows of a determinant belong to species and its columns to starts, and every pair has its own polynomial. The
    last factor $T_q$ of a product therefore carries the index of a start, the first one that of a species.
    """
    matter, lattice, group = ket.matter, ket.matter.lattice, ket.matter.lattice.group
    ends, sites, colors = lattice.links, lattice.n_sites, group.colors
    links, size = len(ends), ket.params["g"].shape[-1]
    order = size - 1
    signs = jnp.asarray(lattice.signs_of_hops, theta.dtype)[:, None, None, None]
    slope, curvature = (v * signs for v in _hopping_derivatives(lattice, theta))
    hop = lattice.hop(theta)

    def at_ends(v):
        return v.reshape(sites, colors, -1)[ends].reshape(links, 2 * colors, -1)

    def between_ends(v):
        square = v.reshape(sites, colors, sites, colors)[ends[:, :, None], :, ends[:, None, :]]
        return square.transpose(0, 1, 3, 2, 4).reshape(links, 2 * colors, 2 * colors)

    def powers(matrices):
        """$T_p$ applied to every matrix, at the ends of the links."""
        return jnp.concatenate([chebyshev(hop, lattice.bound, v, size, at_ends) for v in matrices])

    identity = jnp.eye(sites * colors, dtype=slope.dtype)
    T = chebyshev(hop, lattice.bound, identity, 2 * order + 1, between_ends)
    p, q = np.indices((order + 1, order + 1))
    products = (T[p + q] + T[abs(p - q)]) / 2  # T_p T_q
    T = T[: order + 1]
    outer = lambda u, v: jnp.einsum("plin,qljn->pqlij", u, v.conj())
    trace = lambda u, v: jnp.einsum("lsij,lji->ls", u, v)

    values = []
    determinants = zip(
        matter.determinants(ket.params), matter.frames(ket.params, theta), bra.map(bra.params, theta), strict=True
    )
    for (g, starts), frame, bra_orbitals in determinants:
        species = len(g)
        first, second = (jnp.asarray(c, theta.dtype) for c in _divided_differences(order))
        a = jnp.einsum("scn,npq->spcq", g, first).reshape(species * size, -1)
        b = jnp.einsum("scn,npqr->spqcr", g, second).reshape(species * size, size, -1)
        bare = jnp.kron(np.eye(species)[:, :, None, None, None], products)

        scale = orthonormalizer(frame)
        W = frame @ scale
        rows = np.cumsum([D.shape[1] for D in starts])[:-1]
        right = powers([D @ R for D, R in zip(starts, jnp.split(scale, rows), strict=True)])
        left, own = (powers(jnp.split(v, species)) for v in (_left_inverse(bra_orbitals, W).conj().T, W))

        def traces(blocks, a=a, b=b):
            r"""$\mathrm{tr}Y\partial\tilde W$ and $\mathrm{tr}Y\partial^2\tilde W-\mathrm{tr}(Y\partial\tilde W)^2$ from the blocks of $T_qD\,Y\,T_p$."""
            once = jnp.einsum("pq,qplij->lij", a, blocks)
            twice = jnp.einsum("pqr,rplij->qlij", b, blocks)
            step = jnp.einsum("pq,lsij,qrljk->prlsik", a, slope, blocks, optimize=True)
            two = trace(curvature, once) - jnp.einsum("prlsik,rplski->ls", step, step)
            return trace(slope, once), two + 2 * jnp.einsum(
                "lsij,qljk,lskm,qlmi->ls", slope, T, slope, twice, optimize=True
            )

        one, two = traces(outer(right, left))
        norm_one, norm_two = traces(outer(right, own))
        change = jnp.einsum("rt,tqlij->rqlij", a, outer(right, right))
        change = jnp.einsum("pq,rqlij->prlij", a.conj(), change)
        outside = bare - outer(own, own)
        outside = jnp.einsum("lsij,prljk,lskm,prlmi->ls", slope, outside, slope, change, optimize=True)
        values.append(((one - norm_one.real).ravel(), jnp.sum(two - norm_two.real - outside.real)))
    return values


def _hopping_derivatives(lattice: GaugeLattice, theta: Array) -> tuple[Array, Array]:
    """First and second derivatives of `h / lattice.bound` between the two sites of every link, along the group."""
    group = lattice.group
    origin = jnp.zeros((group.dimension,), theta.dtype)

    def blocks(link):
        U = lambda s: group.matrix(group.displace(link, s)) / lattice.bound
        first, second = jax.vmap(lambda v: _two_derivatives(U, origin, v))(jnp.eye(origin.size, dtype=origin.dtype))
        zero = jnp.zeros_like(first)
        return [jnp.block([[zero, k], [jnp.matrix_transpose(k.conj()), zero]]) for k in (first, second)]

    return tuple(jax.vmap(blocks)(theta))


@lru_cache
def _divided_differences(degree: int) -> tuple[np.ndarray, np.ndarray]:
    """`a[n, p, q]` and `b[n, p, q, r]` of `_local` for the Chebyshev polynomial `T_n`.

    They are the first and second divided differences of `T_n`, as polynomials of two and three variables.
    """
    size = degree + 1
    powers, chebyshev = np.zeros((size, size)), np.zeros((size, size))
    for n, row in enumerate(np.eye(size)):
        powers[n, : n + 1] = np.polynomial.chebyshev.cheb2poly(row[: n + 1])
        chebyshev[n, : n + 1] = np.polynomial.chebyshev.poly2cheb(row[: n + 1])
    # (x^n - y^n) / (x - y) is the sum of x^p y^q with p + q = n - 1, and the next one has p + q + r = n - 2.
    n, p, q, r = np.indices((size,) * 4)
    first, second = (p + q == n - 1)[..., 0].astype(float), (p + q + r == n - 2).astype(float)
    return (
        np.einsum("nm,mpq,pa,qb->nab", powers, first, chebyshev, chebyshev, optimize=True),
        np.einsum("nm,mpqr,pa,qb,rc->nabc", powers, second, chebyshev, chebyshev, chebyshev, optimize=True),
    )
