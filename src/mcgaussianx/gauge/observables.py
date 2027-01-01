r"""Correlations of traced fermions at fixed links, from the one-body matrix of a state.

`one_body` returns $G_{xa,yb}=\langle c_{xa}^\dagger c_{yb}\rangle$ for every species. The state is a determinant at fixed links, so all
other correlations follow from it by Wick's theorem. Average them over the sampled links. For sampled fermions,
use the occupations themselves.
"""

import jax.numpy as jnp
from gaussianx.vqs.conditional import Between, Conditional
from jax import Array

from .lattice import GaugeLattice

__all__ = ["color_charge", "mesons", "one_body", "spin_correlations", "structure_factor"]


def one_body(state: Conditional | Between, theta: Array) -> Array:
    """The matrix G of shape `(species, sites, colors, sites, colors)`, without the blocks between two species."""
    lattice = (state.ket if isinstance(state, Between) else state).matter.lattice
    n, c = lattice.n_sites, lattice.group.colors
    # A determinant of several species has one diagonal block for each.
    blocks = [m["G"].reshape(-1, n * c, len(m["G"]) // (n * c), n * c) for m in state.moments(theta, theta)]
    return jnp.stack([G[s, :, s].reshape(n, c, n, c) for G in blocks for s in range(len(G))])


def mesons(lattice: GaugeLattice, theta: Array, G: Array, length: int) -> Array:
    r"""$\sum_{ab}\langle c_{xa}^\dagger U^{ab}_{x\to y}c_{yb}\rangle$ for every species, axis and site $x$, with $y$ at `length` steps along the axis.

    $U_{x\to y}$ is the product of the links in between. The result does not change under gauge transformations.
    """
    values = []
    for axis, U in enumerate(lattice.strings(theta, length)):
        y = lattice.shifted(axis, length)
        x = jnp.arange(lattice.n_sites)
        values.append(jnp.einsum("xab,sxab->sx", U, G[:, x, :, y, :].swapaxes(0, 1)))
    return jnp.stack(values, axis=1)


def structure_factor(G: Array, weights: Array) -> Array:
    r"""$\frac1N\sum_{xy}w_xw_y\big(\langle n_xn_y\rangle-\langle n_x\rangle\langle n_y\rangle\big)$ at fixed links, for every species.

    The variance of $\sum_xw_x\langle n_x\rangle$ between the links, divided by $N$, is missing. Add it for the full quantum state.
    """
    density = jnp.einsum("sxaxa->sx", G).real
    exchange = jnp.einsum("x,y,sxayb,sybxa->s", weights, weights, G, G, optimize=True).real
    return (density @ weights**2 - exchange) / len(weights)


def spin_correlations(G: Array) -> Array:
    r"""$\sum_{\alpha\beta}\langle S^\beta_\alpha(x)S^\alpha_\beta(y)\rangle$ at fixed links, a matrix of the sites `x` and `y`.

    $S^\beta_\alpha(x)=\sum_ac_{xa\alpha}^\dagger c_{xa\beta}-\frac{\delta_{\alpha\beta}}{n}\sum_\gamma\sum_ac_{xa\gamma}^\dagger c_{xa\gamma}$ generates the rotations of the $n$ species,
    which must be independent of each other in the state. For two species the sum is $2\,\mathbf S_x\cdot\mathbf S_y$.
    """
    species, sites = len(G), G.shape[1]
    density = jnp.einsum("sxaxa->sx", G).real
    # Wick's theorem: <c+_xa c_xb c+_yb c_ya> with species s and r of the two lines.
    exchange = jnp.einsum("sxayb,rybxa->srxy", G, G, optimize=True).real
    direct = jnp.einsum("sx,sy->xy", density, density) - jnp.einsum("x,y->xy", density.sum(0), density.sum(0)) / species
    local = jnp.eye(sites) * density.sum(0)
    # The trace over species removes 1/species of the correlations of the total density.
    return direct + species * local - exchange.sum((0, 1)) - (local - jnp.einsum("ssxy->xy", exchange)) / species


def color_charge(G: Array) -> Array:
    r"""$\langle\sum_a(S_x^a)^2\rangle$ with $S_x^a=\frac12c_x^\dagger\sigma^ac_x$ for SU(2), for every species and site.

    It is 3/4 for one fermion on the site and zero for none and for two, which form a singlet.
    """
    P = jnp.einsum("sxaxb->sxab", G)
    if P.shape[-1] != 2:
        raise ValueError("The color charge is defined here for two colors.")
    n = jnp.trace(P, axis1=2, axis2=3)
    return 3 / 4 * (n + jnp.einsum("sxab,sxba->sx", P, P) - n**2).real
