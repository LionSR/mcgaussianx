r"""Flow of a density matrix to the minimum of its Rényi-2 free energy, from samples.

$$F_2=\frac{\mathrm{tr}\,\rho H}{\mathrm{tr}\,\rho}+\frac1\beta\ln\frac{\mathrm{tr}\,\rho^2}{(\mathrm{tr}\,\rho)^2}$$

The density matrix is $\rho(x,y)=\sum_a\psi(x,a)\,\psi^*(y,a)$ with real parameters in $\psi$. The flow needs the
elements of $\rho$ but neither $\ln\rho$ nor the purity: `renyi_flow` returns the velocity of the parameters from
samples of $\rho(x,x)$ and of $|\rho(x,y)|^2$, and `log_ratio` the change of $\ln\mathrm{tr}\,\rho^2$ between
neighboring states.
"""

from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from scipy.special import expit

from .optimize import ravel_real
from .statistics import Estimate

__all__ = ["RenyiFlow", "log_ratio", "renyi_flow"]


class RenyiFlow(NamedTuple):
    """Velocity of the parameters, and estimates for the state before the step."""

    velocity: Any
    gradient: Any
    """Gradient of the free energy."""
    energy: Array
    error: Array
    """Statistical error of the energy for independent samples."""
    speed: Array
    """Length of the velocity in the metric. Take steps of at most about `min(0.1, 0.05 / speed)`."""


@partial(jax.jit, static_argnames=("log_overlap", "connected", "draws", "iterations", "chunk"))
def renyi_flow(
    log_overlap: Callable[[Any, Any, Array], Array],
    params: Any,
    connected: Callable[[Array], tuple[Array, Array]],
    diagonal: Array,
    pairs: Array,
    key: Array,
    *,
    beta: float | Array,
    draws: int | None = 2,
    weights: tuple[Array, Array] | None = None,
    shift: float | Array = 1e-4,
    iterations: int = 40,
    chunk: int = 64,
) -> RenyiFlow:
    r"""Return $\dot\theta=-\frac12 S^{-1}\,\partial_\theta F_2$ with the metric $S$ of the purified state $\psi(x,a)$.

    Its fixed point is the state of lowest $F_2$ in the family, so errors of earlier steps do not add up.

    Parameters
    ----------
    log_overlap
        `log_overlap(ket, bra, rows)` is $\ln\sum_a\psi_\mathrm{ket}(x,a)\,\psi^*_\mathrm{bra}(y,a)$ for rows $(x,y)$,
        for instance `NeuralGaussianPEPO.log_overlap`.
    connected
        `connected(x)` returns the states $y$ and the elements $H(x,y)$, padded with zero elements.
    diagonal, pairs
        Configurations $x$ that follow $\rho(x,x)$, and concatenated rows $(x,y)$ that follow $|\rho(x,y)|^2$,
        with the samples along the first axis. Sweep long enough
        between two steps: with samples that lag behind the state the flow can run away.
    draws
        The gradient of a local energy is a sum over all connected states. It is replaced by this number of states
        drawn with the probability $|H(x,y)\,\rho(y,x)|$, without bias. `None` takes the whole sum.
    weights
        Weights of `diagonal` and of `pairs` if they follow other distributions; they need no normalization.
    shift
        Regularization relative to the metric along the gradient.
    iterations
        Largest number of conjugate-gradient iterations.
    chunk
        Number of matrix elements evaluated together.
    """
    theta, unravel = ravel_real(params)

    def overlap(ket, bra, rows):
        return log_overlap(unravel(ket), unravel(bra), rows)

    def log_abs(t, row):
        return overlap(t, t, row[None])[0].real

    def batched(f, x):
        return jax.lax.map(f, x, batch_size=chunk)

    def draw(inputs):
        x, k = inputs
        row = jnp.concatenate((x, x))
        y, h = connected(x)
        y = y.astype(x.dtype)
        rows = jnp.concatenate((y, jnp.broadcast_to(x, y.shape)), 1)
        values = batched(lambda r: overlap(theta, theta, r[None])[0], rows)
        ratio = jnp.where(h == 0, 0, h * jnp.exp(values - overlap(theta, theta, row[None])))
        energy = jnp.sum(ratio.real)
        # The logarithm of a vanishing element has no gradient, and the diagonal one cancels.
        factor = jnp.where(jnp.all(y == x, 1), 0, ratio)
        if draws is not None:
            size = jnp.abs(factor)
            chosen = jax.random.categorical(k, jnp.log(size), shape=(draws,))
            total = jnp.sum(size)
            factor = jnp.where(total > 0, factor[chosen] / jnp.where(total > 0, size[chosen], 1) * total / draws, 0)
            rows = rows[chosen]
        return energy, factor, jnp.where((factor == 0)[:, None], row, rows)

    def differentiate(inputs):
        x, factor, rows = inputs
        score = jax.grad(log_abs)(theta, jnp.concatenate((x, x)))
        change = jax.grad(lambda t: jnp.sum((factor * overlap(t, t, rows)).real))(theta)
        return change - jnp.sum(factor.real) * score, score

    w, w_pairs = (a / jnp.sum(a) for a in weights or (jnp.ones(len(diagonal)), jnp.ones(len(pairs))))
    # Every configuration evaluates all its connected states, so fewer configurations run at once.
    few = max(1, chunk // jax.eval_shape(connected, diagonal[0])[1].shape[0])
    energies, factors, rows = jax.lax.map(draw, (diagonal, jax.random.split(key, len(diagonal))), batch_size=few)
    slopes, scores = jax.lax.map(differentiate, (diagonal, factors, rows), batch_size=max(1, chunk // factors.shape[1]))
    energy = w @ energies
    pair_scores = batched(partial(jax.grad(log_abs), theta), pairs)
    # The samples follow rho(x,x), so the energy also changes through their distribution.
    gradient = w @ (slopes + (energies - energy)[:, None] * scores) + 2 / beta * (w_pairs @ pair_scores - w @ scores)

    def metric(v):
        """The metric applied to `v`: the covariance of the logarithmic derivatives of the purified state."""

        def product(x):
            row = jnp.concatenate((x, x))[None]

            def along(ket):
                return jax.jvp(lambda bra: overlap(ket, bra, row)[0].real, (theta,), (v,))[1]

            return jax.value_and_grad(along)(theta)

        slope, second = batched(product, diagonal)
        # The matrix is Hermitian, so the gradient of its diagonal with respect to the ket alone is half the score.
        return w @ second + (w * (slope - w @ slope)) @ scores / 2

    c = shift * (gradient @ metric(gradient)) / (gradient @ gradient)
    velocity, _ = jax.scipy.sparse.linalg.cg(lambda v: metric(v) + c * v, -gradient / 2, tol=1e-3, maxiter=iterations)
    error = jnp.sqrt(w**2 @ (energies - energy) ** 2)
    speed = jnp.sqrt(jnp.maximum(velocity @ metric(velocity), 0))
    return RenyiFlow(unravel(velocity), unravel(gradient), energy, error, speed)


def log_ratio(forward: Any, backward: Any, *, resamples: int = 200, seed: int = 0) -> Estimate:
    r"""$\ln(Z_1/Z_0)$ of two unnormalized distributions $p_0$ and $p_1$ by Bennett's acceptance ratio.

    `forward` holds $\ln p_1(x)-\ln p_0(x)$ for samples of $p_0$ and `backward` $\ln p_0(x)-\ln p_1(x)$ for samples
    of $p_1$, both of the same shape `(chain, draw)`. The error is the spread over resampled chains.

    For a density matrix, $p(x,y)=|\rho(x,y)|^2$ gives the change of $\ln\mathrm{tr}\,\rho^2$, and $p(x)=\rho(x,x)$ that of
    $\ln\mathrm{tr}\,\rho$. The spread of the logarithms grows with the difference of the two states, not with the purity.
    A long path is a sum of short steps.
    """
    a, b = np.asarray(forward, float), np.asarray(backward, float)
    if a.shape != b.shape or a.ndim != 2 or len(a) < 2:
        raise ValueError("Both arguments need the same shape (chain, draw) with at least two chains.")

    def solve(a, b):
        low, high = min(a.min(), -b.max()), max(a.max(), -b.min())
        for _ in range(60):
            middle = (low + high) / 2
            excess = np.mean(expit(a - middle)) - np.mean(expit(b + middle))
            low, high = (middle, high) if excess > 0 else (low, middle)
        return (low + high) / 2

    rng = np.random.default_rng(seed)
    chains = len(a)
    spread = [solve(a[rng.integers(0, chains, chains)], b[rng.integers(0, chains, chains)]) for _ in range(resamples)]
    return Estimate(float(solve(a, b)), float(np.std(spread, ddof=1)))
