r"""Complex periodic Gaussian states of U(1) gauge fields without fermions, and their evolution in real time.

These are the states of Bender, Emonts, Zohar and Cirac (arXiv:2006.10038). On a periodic $L_1\times L_2$ lattice
without closed electric lines around the torus, the physical variables are the plaquette angles $\theta_p$ and the
conjugate integers $m_p$. The electric field of a link is a constant plus the difference of the heights
$x_p=\epsilon_p-m_p$ on its two sides, and $\epsilon$ is fixed by static charges. The state is a complex Gaussian of the heights,

$$
\psi(m)=\exp\Big(-\frac\pi2\sum_{k\ne0}\frac{|x_k|^2}{\gamma_k}\Big),\qquad
\gamma_k=\gamma_{-k}\in\mathbb C,\quad\mathrm{Re}\,\gamma_k>0,\qquad x_k=\frac1{\sqrt{L_1L_2}}\sum_pe^{ikp}x_p.
$$

Norm, energy and metric are moments of a sum over integers. `Heights` is the sum over $m$ and converges fast when
$q_k=|\gamma_k|^2/\mathrm{Re}\,\gamma_k$ is small, as at strong coupling. `Windings` is its Poisson transform, a sum over
integers $N_p$ with $\sum_pN_p=0$, and converges fast when $q_k$ is large, as at weak coupling and soon after a quench.
Both hold a fixed list of configurations, enumerated or sampled. Since energy and metric come from the same list, the
projected equations of motion conserve the energy of the list, whatever it leaves out.
"""

from dataclasses import dataclass, field
from functools import cached_property, lru_cache
from itertools import combinations
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.quadrature import QuadratureGrid
from jax import Array

from ..moves import shift
from ..sampling import Block, Metropolis
from ..statistics import estimate

__all__ = ["Heights", "PeriodicGaussian", "PlaquetteModes", "Windings", "log_wilson_loop", "split_field"]


@dataclass(frozen=True)
class PlaquetteModes:
    """Independent momenta of a periodic lattice of plaquettes: one of every pair $k$, $-k$, and not $k=0$."""

    shape: tuple[int, int]

    @cached_property
    def _tables(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        index = np.arange(np.prod(self.shape)).reshape(self.shape)
        mirror = np.roll(index[::-1, ::-1], (1, 1), (0, 1)).ravel()
        first = np.flatnonzero((index.ravel() <= mirror) & (index.ravel() > 0))
        number = np.zeros(index.size, int)
        number[first] = number[mirror[first]] = np.arange(len(first)) + 1
        return first, np.where(mirror[first] == first, 1.0, 2.0), number.reshape(self.shape)

    @property
    def multiplicity(self) -> np.ndarray:
        """Two for a momentum with a distinct partner, one otherwise."""
        return self._tables[1]

    @property
    def laplacian(self) -> np.ndarray:
        r"""$4-2\cos k_1-2\cos k_2$ at the independent momenta."""
        a, b = (2 - 2 * np.cos(2 * np.pi * np.arange(n) / n) for n in self.shape)
        return (a[:, None] + b).ravel()[self._tables[0]]

    def grid(self, values: Array) -> Array:
        """A symmetric function of the momenta on the grid of `fft2`, with zero at $k=0$."""
        return jnp.concatenate((jnp.zeros_like(values[:1]), values))[self._tables[2]]

    def power(self, x: Array) -> Array:
        r"""$|x_k|^2$ at the independent momenta, times the multiplicity."""
        spectrum = jnp.fft.fft2(x, norm="ortho").reshape(*x.shape[:-2], -1)[..., self._tables[0]]
        return (spectrum.real**2 + spectrum.imag**2) * self.multiplicity

    def correlate(self, x: Array, values: Array, loop: Array) -> Array:
        r"""$\sum_{pp'}x_pK_{pp'}c_{p'-t}$ for all translations $t$ of `loop`, with $K$ given by its Fourier `values`."""
        spectrum = jnp.fft.fft2(x) * jnp.conj(jnp.fft.fft2(loop)) * self.grid(values)
        return jnp.fft.ifft2(spectrum)


class Moments(NamedTuple):
    r"""Moments of the heights: $w_k\langle|x_k|^2\rangle$ with the multiplicity $w$, and the metric of $\gamma$."""

    power: Array
    metric: Array


def _mean_and_covariance(weights: Array, power: Array) -> tuple[Array, Array]:
    mean = weights @ power
    centred = power - mean
    return mean, centred.T @ (weights[:, None] * centred)


@lru_cache
def _sampler(shape: tuple[int, int]) -> Metropolis:
    """Moves of one height, of a whole row or column, and of a rectangle at the origin, all by one.

    A row of equal heights is a pair of closed electric lines around the torus, which is likely next to a string between
    charges but many single moves away. The rectangles are the loops of `log_wilson_loop`. The compiled chains are
    tied to this object, so there is one per shape.
    """
    sites = shape[0] * shape[1]
    index = np.indices(shape)
    lines = [index[axis] == n for axis in (0, 1) for n in range(shape[axis])]
    sides = [range(1, max(n // 2, 1) + 1) for n in shape]
    rectangles = [(index[0] < a) & (index[1] < b) for a in sides[0] for b in sides[1]]
    single = Block(shift(np.eye(sites).reshape(-1, *shape)), repeat=sites)
    return Metropolis([single, *(Block(shift(np.array(v, float)), repeat=len(v)) for v in (lines, rectangles))])


def _enumerate(shape: tuple[int, int], signs: list[tuple[int, int]], translations: bool) -> tuple[Array, Array]:
    """Configurations with the given numbers of entries 1 and -1, and how many each of them stands for."""
    volume, rows, counts = shape[0] * shape[1], [], []
    sites = np.arange(volume)
    for plus, minus in signs:
        # With translations, one entry of the more frequent sign stays at the origin.
        fixed = translations and plus + minus > 0
        major, minor = max(plus, minus), min(plus, minus)
        first = [(0, *c) for c in combinations(sites[1:], major - 1)] if fixed else list(combinations(sites, major))
        a = np.array(first, int).reshape(len(first), major)
        second = list(combinations(sites, minor))
        b = np.array(second, int).reshape(len(second), minor)
        i, j = (v.ravel() for v in np.indices((len(a), len(b))))
        apart = ~(a[i][:, :, None] == b[j][:, None, :]).any((1, 2))
        a, b = a[i[apart]], b[j[apart]]
        n = np.zeros((len(a), volume))
        np.put_along_axis(n, a, 1 if plus >= minus else -1, axis=1)
        np.put_along_axis(n, b, -1 if plus >= minus else 1, axis=1)
        rows.append(n)
        counts.append(np.full(len(n), volume / major if fixed else 1.0))
    return np.concatenate(rows).reshape(-1, *shape), np.concatenate(counts)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Heights:
    r"""Integers `m` of shape `(configurations, L1, L2)`, each with the logarithm of the number that it stands for.

    For a sample from an unnormalized distribution $w$ this logarithm is $-\ln w$.
    """

    m: Array
    log_count: Array

    @classmethod
    def enumerate(cls, shape: tuple[int, int], order: int, *, translations: bool = True) -> "Heights":
        """All configurations of 0, 1 and -1 with at most `order` nonzero entries.

        With `translations`, one configuration stands for its translations, which is right without charges only.
        """
        m, counts = _enumerate(shape, [(a, n - a) for n in range(order + 1) for a in range(n + 1)], translations)
        return cls(jnp.asarray(m), jnp.log(counts))

    @classmethod
    def sample(cls, state: "PeriodicGaussian", key: Array, *, chains: int, draws: int, thin: int = 4) -> "Heights":
        """Configurations drawn from `state` by a Markov chain, for states where no short list is enough.

        States near `state` can use the same list, since `log_count` corrects the weights.
        """
        sampler = _sampler(state.modes.shape)
        start = jnp.zeros((chains, *state.modes.shape), state.epsilon.dtype)
        run = sampler.warmup(state, sampler.init(key, state, start), 200)
        _, m = sampler.run(state, run, draws, thin=thin)
        m = m.reshape(-1, *state.modes.shape)
        return cls(m, -jax.vmap(state.log_probability)(m))

    def extended(self, state: "PeriodicGaussian", sample: "Heights") -> "Heights":
        r"""Return this enumerated list together with the configurations of `sample` that it lacks.

        `sample` must come from `state`. The list is summed exactly, and the chain supplies the rest: the fraction of
        its configurations inside the list fixes the weight of those outside. The noise is then only that of the rest,
        while a sample alone has few configurations that matter when excitations are rare. The list must contain all
        configurations of 0, 1 and -1 up to its order, without the use of translations.
        """
        order = lambda m: jnp.sum(jnp.abs(m), (1, 2))
        # Adding one integer to all heights gives the same state, and chains wander between such copies.
        m = sample.m - jnp.round(jnp.median(sample.m, axis=(1, 2), keepdims=True))
        inside = (order(m) <= jnp.max(order(self.m))) & (jnp.max(jnp.abs(m), (1, 2)) <= 1)
        log_norm = jax.scipy.special.logsumexp(self.log_count + state.log_probability(self.m))
        outside = jnp.where(inside, -jnp.inf, sample.log_count + log_norm - jnp.log(jnp.sum(inside)))
        return Heights(jnp.concatenate((self.m, m)), jnp.concatenate((self.log_count, outside)))

    def weights(self, state: "PeriodicGaussian") -> Array:
        """Normalized probabilities of the configurations."""
        return jax.nn.softmax(self.log_count + state.log_probability(self.m))

    def moments(self, state: "PeriodicGaussian") -> Moments:
        """Fluctuations of the heights, and the metric."""
        power = state.modes.power(state.epsilon - self.m)
        mean, covariance = _mean_and_covariance(self.weights(state), power)
        # psi is holomorphic in u = 1 / gamma, and the derivative of ln psi is -pi/2 times the power.
        slope = -1 / state.gamma**2
        return Moments(mean, jnp.pi**2 / 4 * covariance * slope.conj()[:, None] * slope)

    def loops(self, state: "PeriodicGaussian", loop: Array) -> Array:
        r"""Expectation value of the cosine of the flux through every translation of `loop`.

        The sum is dominated by heights near half the loop. Configurations that are complete for the norm, or
        drawn from the state, rarely contain them for large loops, which then come out too small. For real $\gamma$, use
        `log_wilson_loop`.
        """
        kernel = 1 / state.gamma.conj()
        overlap = state.modes.correlate(state.epsilon - self.m, kernel, loop)
        own = state.modes.correlate(loop, kernel, loop)[0, 0]
        return jnp.tensordot(self.weights(state), jnp.exp(-jnp.pi * (overlap + own / 2)).real, 1)

    def height(self, state: "PeriodicGaussian") -> Array:
        r"""Mean of the heights $x_p$."""
        return state.epsilon - jnp.tensordot(self.weights(state), self.m, 1)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class Windings:
    r"""Integers `n` of shape `(configurations, L1, L2)` that add up to zero, with the same `log_count` as `Heights`."""

    n: Array
    log_count: Array

    @classmethod
    def enumerate(cls, shape: tuple[int, int], pairs: int, *, translations: bool = True) -> "Windings":
        """All configurations with at most `pairs` pairs of 1 and -1. See `Heights.enumerate`."""
        n, counts = _enumerate(shape, [(a, a) for a in range(pairs + 1)], translations)
        return cls(jnp.asarray(n), jnp.log(counts))

    def _log_weights(self, state: "PeriodicGaussian") -> Array:
        return self.log_count - jnp.pi * state.modes.power(self.n) @ state.q

    def weights(self, state: "PeriodicGaussian") -> Array:
        """Normalized weights of the configurations, with signs if there are charges."""
        log_w = self._log_weights(state)
        w = jnp.exp(log_w - jax.lax.stop_gradient(jnp.max(log_w)))
        w = w * jnp.cos(2 * jnp.pi * jnp.tensordot(self.n, state.epsilon, 2))
        return w / jnp.sum(w)

    def moments(self, state: "PeriodicGaussian") -> Moments:
        """Fluctuations of the heights, and the metric."""
        gamma, q, w = state.gamma, state.q, state.modes.multiplicity
        mean, covariance = _mean_and_covariance(self.weights(state), state.modes.power(self.n))
        # The logarithm of the norm depends on gamma* and gamma through q = 2 gamma* gamma / (gamma* + gamma).
        slope = gamma.conj() ** 2 / (2 * gamma.real**2)
        diagonal = w / (8 * gamma.real**2) - jnp.pi * mean * jnp.abs(gamma) ** 2 / (2 * gamma.real**3)
        metric = jnp.pi**2 * covariance * slope.conj()[:, None] * slope + jnp.diag(diagonal)
        return Moments(w * q / (2 * jnp.pi) - q**2 * mean, metric)

    def loops(self, state: "PeriodicGaussian", loop: Array) -> Array:
        """Expectation value of the cosine of the flux through every translation of `loop`."""
        modes, gamma = state.modes, state.gamma
        ones = jnp.ones_like(gamma.real)
        # The zero mode of n vanishes, so the correlation with the loop needs no k = 0.
        parity = jnp.cos(jnp.pi * modes.correlate(self.n, ones, loop).real)
        tilt = jnp.cosh(jnp.pi * modes.correlate(self.n, gamma.imag / gamma.real, loop).real)
        own = modes.correlate(loop, 1 / gamma.real, loop)[0, 0].real
        return jnp.exp(-jnp.pi / 4 * own) * jnp.tensordot(self.weights(state), parity * tilt, 1)

    def height(self, state: "PeriodicGaussian") -> Array:
        r"""Mean of the heights $x_p$, up to a constant."""
        phase = 2 * jnp.pi * jnp.tensordot(self.n, state.epsilon, 2)
        cosine = jnp.cos(phase)
        w = jnp.exp(self._log_weights(state))
        mean = jnp.tensordot(w * jnp.sin(phase), self.n, 1) / jnp.sum(w * cosine)
        return jnp.fft.ifft2(state.modes.grid(state.q) * jnp.fft.fft2(mean)).real


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class PeriodicGaussian:
    r"""The state with one complex $\gamma_k$ per independent momentum of `modes`, and the offsets $\epsilon_p$."""

    modes: PlaquetteModes = field(metadata={"static": True})
    gamma: Array
    epsilon: Array

    @property
    def q(self) -> Array:
        r"""$|\gamma_k|^2/\mathrm{Re}\,\gamma_k$, the inverse width of the distribution of the heights."""
        return self.gamma.real + self.gamma.imag**2 / self.gamma.real

    def log_probability(self, m: Array) -> Array:
        """Logarithm of the probability of the integers `m` in the electric basis, up to a constant."""
        return -jnp.pi * self.modes.power(self.epsilon - m) @ (1 / self.q)

    def energy(self, configurations: Heights | Windings, g2: Array) -> Array:
        r"""Energy of $\frac{g^2}2\sum E^2+\frac1{g^2}\sum_p(1-\cos\theta_p)$, without that of the Coulomb field."""
        plaquette = jnp.zeros(self.modes.shape).at[0, 0].set(1.0)
        electric = g2 / 2 * jnp.sum(self.modes.laplacian * configurations.moments(self).power)
        return electric + jnp.sum(1 - configurations.loops(self, plaquette)) / g2

    def force(self, configurations: Heights | Windings, g2: Array) -> tuple[Array, Array]:
        r"""The energy and $G^{-1}\partial E/\partial\gamma^*$.

        Imaginary time follows $\dot\gamma=-G^{-1}\partial_{\gamma^*}E$ and real time $\dot\gamma=-iG^{-1}\partial_{\gamma^*}E$.
        """
        energy = lambda gamma: PeriodicGaussian(self.modes, gamma, self.epsilon).energy(configurations, g2)
        value, slope = jax.value_and_grad(energy)(self.gamma)
        return value, jnp.linalg.solve(configurations.moments(self).metric, slope.conj() / 2)

    def electric_field(self, configurations: Heights | Windings) -> Array:
        """Mean field of the links along both axes, of shape `(2, L1, L2)`, without the Coulomb field."""
        x = configurations.height(self)
        return jnp.stack((x - jnp.roll(x, 1, 1), jnp.roll(x, 1, 0) - x))


def split_field(electric: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    r"""Split integer fields of the links, of shape `(2, L1, L2)`, into offsets $\epsilon$ and the Coulomb field.

    `electric` is any configuration that obeys Gauss's law for the wanted charges, such as a string between them.
    The Coulomb field holds the longitudinal and the constant part. Both are static.
    """
    shape = electric.shape[1:]
    k = np.meshgrid(*(2 * np.pi * np.fft.fftfreq(n) for n in shape), indexing="ij")
    ahead = np.exp(1j * np.array(k)) - 1
    square = np.sum(np.abs(ahead) ** 2, axis=0)
    square[0, 0] = 1
    spectrum = np.fft.fft2(electric)
    # The transverse part is the curl (d_2 epsilon, -d_1 epsilon) with backward derivatives d = -conj(ahead).
    potential = (ahead[0] * spectrum[1] - ahead[1] * spectrum[0]) / square
    curl = np.stack((-ahead[1].conj() * potential, ahead[0].conj() * potential))
    return np.fft.ifft2(potential).real, np.fft.ifft2(spectrum - curl).real


def log_wilson_loop(
    state: PeriodicGaussian, loop: Array, key: Array, *, nodes: int = 32, chains: int = 128, draws: int = 64
) -> tuple[Array, Array]:
    r"""Logarithm of the expectation value of the flux through `loop` $c$, and its statistical error, for real $\gamma$.

    A shift of the heights gives $W=e^{-\pi cKc/4}Z(\epsilon+c/2)/Z(\epsilon)$ with $K_k=1/\gamma_k$, where $Z(\epsilon)$ is the
    norm for the offsets $\epsilon$. The logarithm of the ratio is the integral of $-2\pi\langle c\,K(\epsilon+\lambda c-m)\rangle$ over
    $\lambda$ from 0 to 1/2, and every value comes from chains of its own state. The points of the quadrature are dense near
    1/2, where the heights change from 0 to $c$.
    """
    if jnp.any(state.gamma.imag != 0):
        raise ValueError("The integral over the offsets needs real gamma.")
    kernel, sampler = 1 / state.gamma.real, _sampler(state.modes.shape)
    correlate = lambda x: state.modes.correlate(x, kernel, loop)[0, 0].real
    grid = QuadratureGrid.gauss_legendre(nodes)
    ends, weights = (1 - (1 - grid.nodes) ** 2) / 2, grid.weights * (1 - grid.nodes)
    total, variance = -jnp.pi / 4 * correlate(loop), 0.0
    for end, weight, k in zip(ends, weights, jax.random.split(key, nodes), strict=True):
        moved = PeriodicGaussian(state.modes, state.gamma, state.epsilon + end * loop)
        start = jnp.zeros((chains, *state.modes.shape), state.epsilon.dtype)
        # Near the end of the integral the heights 0 and c are about equally likely.
        if end > 0.45:
            start = start.at[::2].set(loop)
        run = sampler.warmup(moved, sampler.init(k, moved, start), 100)
        _, m = sampler.run(moved, run, draws)
        slope = estimate(-2 * jnp.pi * jax.vmap(jax.vmap(correlate))(moved.epsilon - m))
        total, variance = total + weight * slope.mean, variance + (weight * slope.error) ** 2
    return total, jnp.sqrt(variance)
