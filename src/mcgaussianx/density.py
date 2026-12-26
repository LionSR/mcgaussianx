"""Properties of a density matrix from samples of its diagonal."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .statistics import Estimate

__all__ = ["purity"]


def purity(log_density: Callable[[Array], Array], x: Array, *, chunk: int = 4096) -> Estimate:
    r"""Purity of a density matrix from pairs of independent samples of its diagonal.

    $$
    \frac{\mathrm{tr}\,\rho^2}{(\mathrm{tr}\,\rho)^2}
    =\left\langle\frac{|\rho(x,y)|^2}{\rho(x,x)\,\rho(y,y)}\right\rangle_{x,y\sim\rho(x,x)}
    $$

    `log_density` maps rows $(x,y)$ to $\log\rho(x,y)$, as `NeuralGaussianPEPO` does, and need not be normalized.
    `x` has the shape `(chain, draw, modes)` and follows $\rho(x,x)$. Every two chains form a pair at each draw.

    For a positive $\rho$ no term exceeds one, so the variance is finite. The mean is dominated by a fraction of the
    pairs of about the purity itself, so the number of pairs needed grows exponentially with the size of the system
    at fixed temperature.

    The error comes from the spread between the chains. It therefore includes the autocorrelation within a chain,
    but it needs many chains. `ess` is the number of pairs that contribute, $(\sum g)^2/\sum g^2$ for terms $g$;
    neither number is reliable if it is small.
    """
    chains, draws = x.shape[:2]
    if chains < 3:
        raise ValueError("The error needs at least three independent chains.")
    first, second = jnp.triu_indices(chains, 1)

    @jax.jit
    def one_draw(x):
        def log_abs(a, b):
            return log_density(jnp.concatenate((a, b))[None])[0].real

        diagonal = jax.lax.map(lambda a: log_abs(a, a), x, batch_size=chunk)

        def term(pair):
            i, j = pair
            return jnp.exp(2 * log_abs(x[i], x[j]) - diagonal[i] - diagonal[j])

        g = jax.lax.map(term, (first, second), batch_size=chunk)
        return jnp.zeros(chains).at[first].add(g).at[second].add(g), jnp.sum(g**2)

    per_chain, squares = (np.asarray(v) for v in zip(*(one_draw(x[:, d]) for d in range(draws)), strict=True))
    means = per_chain.sum(0) / (draws * (chains - 1))
    # Every chain enters the terms twice, as x and as y.
    error = 2 * means.std(ddof=1) / np.sqrt(chains)
    total = per_chain.sum() / 2
    return Estimate(float(means.mean()), float(error), float(total**2 / squares.sum()))
