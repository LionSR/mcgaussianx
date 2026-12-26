"""Gaussian tensor networks with configuration-dependent tensors."""

from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from gaussianx.gaussian.network import GaussianNetwork, square_lattice_network
from gaussianx.gaussian.pfaffian import pf_small
from jax import Array

from .base import Model, complex_log, init_network


def _site_matrices(entries: Array, m: int) -> Array:
    """Antisymmetric matrices from their independent entries."""
    i, j = np.triu_indices(m, 1)
    Z = jnp.zeros((*entries.shape[:-1], m, m), entries.dtype)
    return Z.at[..., i, j].set(entries).at[..., j, i].set(-entries)


@dataclass(frozen=True, eq=False)
class NeuralGaussianPEPS(Model):
    r"""Gaussian projected entangled-pair state with configuration-dependent local tensors.

    $$
    \langle n|\psi\rangle=\langle n|\langle\Omega|\bigotimes_s|Z_s(n)\rangle
    $$

    The network maps occupations of shape `(batch, n_physical * n_sites)` to the independent
    entries of the pairing matrices, shape `(batch, n_sites, m * (m - 1) / 2)` with $m$
    modes per site. The state is Gaussian only for constant $Z_s$. Since a network
    acting locally on the lattice fixes a number of parameters that does not depend on
    its size, `replace(model, contraction=...)` evaluates the same parameters on a
    larger lattice. Defined for even particle numbers.
    """

    contraction: GaussianNetwork
    network: Any

    @classmethod
    def square(
        cls, shape: tuple[int, int], n_virtual: int, network: Any, *, n_physical: int = 2, delay: int = 1, **options
    ) -> "NeuralGaussianPEPS":
        """Fermions on a square lattice with `n_virtual` modes per bond.

        The occupations are those of the first physical mode on all sites, then of the second, and so on:
        down and up for spin-1/2 fermions. With `n_physical=4` these are the physical and the auxiliary
        down mode, and the same for up, as in `NeuralThermofield`.

        `delay` and the other options are those of `gaussianx.gaussian.network.GaussianNetwork`, except that
        `delay` is 1 by default.
        """
        n = shape[0] * shape[1]
        order = np.arange(n_physical * n).reshape(n_physical, n).T
        return cls(
            square_lattice_network(shape, n_virtual, n_physical=n_physical, order=order, delay=delay, **options),
            network,
        )

    def init(self, rngs, x, **_) -> dict:
        """Initialize the network."""
        return {"params": init_network(self.network, rngs, x)}

    def _log_value(self, params: dict, x: Array) -> Array:
        plan = self.contraction
        m = plan.n_physical + plan.n_virtual
        Z = _site_matrices(self.network.apply({"params": params}, x), m)
        n = x.astype(jnp.int32).reshape(len(x), plan.n_physical, plan.n_sites).swapaxes(1, 2)
        return complex_log(*plan.slog_amplitude(Z, n))


@dataclass(frozen=True, eq=False)
class NeuralGaussianPEPO(Model):
    r"""Density matrix of a neural Gaussian PEPS whose auxiliary modes are summed exactly.

    $$
    \rho(x,y)=\sum_a\psi(x,a)\,\psi^*(y,a)
    $$

    Here $\psi$ is a `NeuralGaussianPEPS` with the modes (down, auxiliary down, up, auxiliary up)
    on every site, whose tensors $Z_s(x)$ depend on the physical occupations only. The sum runs over
    all $4^n$ auxiliary occupations of the $n$ sites, of any particle number. By the Pfaffian form of the
    Cauchy-Binet formula it is one Pfaffian, in which a bond joins every auxiliary mode of the ket to that of
    the bra. The four auxiliary modes of a site are eliminated first, which leaves a network with twice the
    virtual modes. The matrix is positive for every choice of parameters, and it is not normalized.

    A contraction that needs more than `delay` delayed modes sets single entries to zero, which breaks the sum
    and can break positivity. For trained tensors the default had no such zeros up to 10x10 sites. `delay=1` is
    about three times faster and had none up to 8x8 sites, but at 10x10 sites it lost most entries with $x$ far
    from $y$. It also fails for structured tensors, for example if they do not couple the two spins.

    The elimination divides by $1+k_s k_s'^*$ on every site, where $k_s$ and $k_s'$ pair the two auxiliary modes
    in $\psi(x,\cdot)$ and $\psi(y,\cdot)$. The result is NaN if this factor is exactly zero, which cannot happen at
    $x=y$ with equal parameters.

    The model maps `(x, y)`, shape `(batch, 4 * n_sites)`, to $\log\rho(x,y)$. Both halves list the down and then
    the up occupations. The sum holds as written if $x$ and $y$ have up electron numbers of equal parity.
    Otherwise the term of $a$ carries the fermionic sign $(-1)^{N_\downarrow(a)}$. The network maps
    `x`, shape `(batch, 2 * n_sites)`, to the entries of the matrices $Z_s$, shape `(batch, n_sites, m * (m - 1) / 2)`
    with $m=4+4N_v$.
    """

    contraction: GaussianNetwork
    network: Any

    @classmethod
    def square(
        cls, shape: tuple[int, int], n_virtual: int, network: Any, *, delay: int = 6, **options
    ) -> "NeuralGaussianPEPO":
        """Density matrix on a square lattice; `n_virtual` counts the modes per bond of the purified state."""
        double = NeuralGaussianPEPS.square(shape, 2 * n_virtual, network, n_physical=4, delay=delay, **options)
        return cls(double.contraction, network)

    def init(self, rngs, x, **_) -> dict:
        """Initialize the network."""
        return {"params": init_network(self.network, rngs, x[..., : x.shape[-1] // 2])}

    def _log_value(self, params: dict, x: Array) -> Array:
        return self.log_overlap(params, params, x)

    def log_overlap(self, ket: dict, bra: dict, x: Array) -> Array:
        r"""Return $\log\sum_a\psi_\theta(x,a)\psi^*_{\theta'}(y,a)$ with parameters `ket` and `bra`.

        At $x=y$ and $\theta=\theta'$ the first derivative is the mean of the log-derivative of $\psi$ over the
        auxiliary occupations at fixed $x$, and the mixed second derivative is its covariance. Their averages
        over $x$ give the metric of the purified state.
        """
        plan, batch = self.contraction, len(x)
        # A bond of the purified state has nv modes, and a site matrix 4 physical and 4 * nv virtual ones.
        n, nv = plan.n_sites, plan.n_virtual // 8
        m = 4 + 4 * nv
        Z_ket = _site_matrices(self.network.apply({"params": ket}, x[:, : 2 * n]), m)
        Z_bra = _site_matrices(self.network.apply({"params": bra}, x[:, 2 * n :]), m)
        # The bra enters as -F conj(Z) F with F = -1 on the left and down legs, that is on one end of every
        # bond. The bond matrix B then stays the same, since -F B F = B.
        flip = np.concatenate((np.ones(4), np.repeat([-1, 1, -1, 1], nv)))
        Z_bra = -flip[:, None] * Z_bra.conj() * flip
        W = jnp.zeros((batch, n, 2 * m, 2 * m), jnp.result_type(Z_ket, Z_bra))
        W = W.at[..., :m, :m].set(Z_ket).at[..., m:, m:].set(Z_bra)
        # Modes 0 to 3 of either layer are down, auxiliary down, up and auxiliary up. A bond joins the
        # auxiliary modes of the ket to those of the bra.
        aux = np.array([1, 3, m + 1, m + 3])
        W = W.at[..., aux[:2], aux[2:]].add(1).at[..., aux[2:], aux[:2]].add(-1)
        # The other modes: the physical ones, then on every leg those of the ket and those of the bra.
        virtual = (4 + np.arange(4 * nv).reshape(4, 1, nv) + np.array([0, m])[:, None]).reshape(-1)
        keep = np.concatenate(([0, 2, m, m + 2], virtual))
        A = W[..., aux[:, None], aux]
        pf = pf_small(A)
        # The inverse of an antisymmetric 4x4 matrix is its dual divided by its Pfaffian.
        i, j = np.triu_indices(4, 1)
        dual = _site_matrices(A[..., i, j][..., ::-1] * np.array([-1, 1, -1, -1, 1, -1]), 4)
        mixed = W[..., aux[:, None], keep]
        S = W[..., keep[:, None], keep] + mixed.swapaxes(-1, -2) @ (dual @ mixed) / pf[..., None, None]
        occupations = x.astype(jnp.int32).reshape(batch, 4, n).swapaxes(1, 2)
        phase, logabs = plan.slog_amplitude(S, occupations)
        # `n` cancels the sign of the auxiliary Pfaffians -(1 + k conj(k')), where k and k' pair the auxiliary
        # modes of the ket and of the bra. `crossings` is the sign of listing the two layers together on every leg.
        bra_electrons = occupations[..., 2:].sum((1, 2))
        active = plan.active[:, 4:]
        layer = np.tile(np.repeat([0, 1], nv), 4)
        after = np.broadcast_to(layer, active.shape)[active]
        crossings = int(np.sum(np.cumsum(after) * (after == 0)))
        odd = (n + crossings + bra_electrons * (bra_electrons - 1) // 2) % 2
        phase = phase * jnp.prod(pf / jnp.abs(pf), axis=1) * jnp.where(odd == 1, -1, 1)
        return complex_log(phase, logabs + jnp.sum(jnp.log(jnp.abs(pf)), axis=1))
