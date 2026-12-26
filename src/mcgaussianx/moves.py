r"""Proposals of Metropolis updates.

A `Move` changes one field of a configuration, an array of any shape. Its function
`propose(key, value, scale, log_density)` returns the new value and the Hastings
correction $\ln q(x|x')-\ln q(x'|x)$, which is zero for symmetric proposals.
`log_density(value)` is the target as a function of this field, for moves that use its
gradient. Moves with a `target` acceptance have their `scale` tuned during warmup.

Any function with this signature is a move, so an application can add its own.
"""

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["Move", "exchange", "flip", "hamiltonian", "independent", "reflect", "shift", "sphere", "translate"]


@dataclass(frozen=True, eq=False)
class Move:
    """A proposal, its initial step size, and the acceptance at which warmup should arrive."""

    propose: Callable[[Array, Any, Array, Callable[[Any], Array]], tuple[Any, Array | float]]
    scale: float = 1.0
    target: float | None = None
    limit: float = float("inf")
    """Largest useful step size, beyond which a proposal already covers a compact space."""
    check: Callable[[Any], None] = lambda value: None
    """Raise an error if a starting value does not suit the move."""


def _entry(key: Array, x: Array) -> tuple[Array, ...]:
    """Index of one random entry."""
    return jnp.unravel_index(jax.random.randint(key, (), 0, x.size), x.shape)


def flip(values: tuple[float, float] = (-1, 1)) -> Move:
    """Change one random entry to the other of two values, such as Ising spins, occupations or Z2 links."""
    total = sum(values)

    def propose(key, x, scale, log_density):
        where = _entry(key, x)
        return x.at[where].set(jnp.asarray(total, x.dtype) - x[where]), 0.0

    def check(x):
        if not jnp.all((x == values[0]) | (x == values[1])):
            raise ValueError(f"flip{values} was given a field with other values. Pass the two values of the field.")

    return Move(propose, check=check)


def exchange(pairs: Array) -> Move:
    """Swap the entries of one random pair along the last axis, which conserves their sum.

    Rows along the other axes, such as two spin species, are swapped together. Only pairs that differ in some row are
    proposed, and the correction is the logarithm of the ratio of their numbers before and after.
    """
    pairs = np.asarray(pairs)

    def different(x):
        return jnp.any((x[..., pairs[:, 0]] != x[..., pairs[:, 1]]).reshape(-1, len(pairs)), axis=0)

    def propose(key, x, scale, log_density):
        before = different(x)
        count = jnp.sum(before)
        # If no pair differs, this is some pair, and the swap changes nothing.
        chosen = jnp.argmax(jnp.cumsum(before) > jax.random.randint(key, (), 0, jnp.maximum(count, 1)))
        i, j = jnp.asarray(pairs)[chosen]
        new = x.at[..., i].set(x[..., j]).at[..., j].set(x[..., i])
        return new, jnp.log(jnp.maximum(count, 1) / jnp.maximum(jnp.sum(different(new)), 1))

    return Move(propose)


def translate(scale: float = 1.0, *, period: float | None = None, single: bool = False) -> Move:
    """Add Gaussian noise to all entries, or to a `single` random one. A `period` makes them angles."""

    def propose(key, x, scale, log_density):
        choice, noise = jax.random.split(key)
        if single:
            where = _entry(choice, x)
            moved = x.at[where].add(scale * jax.random.normal(noise, (), x.dtype))
        else:
            moved = x + scale * jax.random.normal(noise, x.shape, x.dtype)
        return (moved if period is None else moved % period), 0.0

    return Move(propose, scale, 0.44 if single else 0.3, float("inf") if period is None else period)


def shift(directions: Array, scale: float | None = None, *, period: float | None = None) -> Move:
    """Add a random row of `directions`, which have the shape of the field, times a random number.

    The number is Gaussian with the step size `scale`, or, without a `scale`, 1 or -1. The second form
    makes jumps between regions that small moves do not connect, such as sectors of magnetic flux.
    With a `scale` and a `period`, the largest entry of a row should be 1, because the step size stops at the period.
    """
    rows = np.asarray(directions)

    def propose(key, x, size, log_density):
        choice, noise = jax.random.split(key)
        row = jnp.asarray(rows, x.dtype)[jax.random.randint(choice, (), 0, len(rows))]
        factor = (
            jax.random.rademacher(noise, (), x.dtype) if scale is None else size * jax.random.normal(noise, (), x.dtype)
        )
        moved = x + factor * row
        return (moved if period is None else moved % period), 0.0

    if scale is None:
        return Move(propose)
    return Move(propose, scale, 0.44, float("inf") if period is None else period)


def reflect(sets: Array) -> Move:
    """Change the sign of all entries in a set, for each row of `sets` with probability one half.

    The rows are masks over the first axes of the field. Examples are the spins of a cluster, and the links of a
    line around the torus in a gauge theory with the center element -1, which local moves do not connect.
    """
    rows = np.asarray(sets, bool).astype(int)

    def propose(key, x, scale, log_density):
        chosen = jax.random.bernoulli(key, shape=(len(rows),))
        odd = jnp.tensordot(chosen, rows, 1) % 2 == 1  # entries in an odd number of chosen sets
        return jnp.where(jnp.expand_dims(odd, tuple(range(odd.ndim, x.ndim))), -x, x), 0.0

    return Move(propose)


def sphere(scale: float = 0.5) -> Move:
    r"""Move one random unit vector, stored along the last axis, isotropically on its sphere.

    This serves classical spins on $S^2$ and SU(2) links, which are unit quaternions on
    $S^3$. Haar measure is the uniform measure there. The proposal density depends only
    on the angle between old and new vector, so it is symmetric.
    """

    def propose(key, x, scale, log_density):
        choice, noise = jax.random.split(key)
        rows = x.reshape(-1, x.shape[-1])
        i = jax.random.randint(choice, (), 0, len(rows))
        new = rows[i] + scale * jax.random.normal(noise, rows[i].shape, x.dtype)
        return rows.at[i].set(new / jnp.linalg.norm(new)).reshape(x.shape), 0.0

    return Move(propose, scale, 0.44, 100.0)


def hamiltonian(scale: float = 0.1, *, steps: int = 10, period: float | None = None) -> Move:
    """Hamiltonian Monte Carlo of all entries, with `steps` leapfrog steps along the gradient.

    Every trajectory draws its step size between half of `scale` and `scale`, because one fixed
    length can return a nearly harmonic coordinate to its start.
    """

    def propose(key, x, scale, log_density):
        gradient = jax.grad(log_density)
        length, noise = jax.random.split(key)
        size = scale * jax.random.uniform(length, (), x.dtype, 0.5, 1)
        momentum, force = jax.random.normal(noise, x.shape, x.dtype), gradient(x)

        def leap(carry, _):
            q, p, force = carry
            q = q + size * p
            force = gradient(q)
            return (q, p + size * force, force), None

        (q, p, force), _ = jax.lax.scan(leap, (x, momentum + size / 2 * force, force), length=steps)
        p = p - size / 2 * force
        return (q if period is None else q % period), (jnp.sum(momentum**2) - jnp.sum(p**2)) / 2

    return Move(propose, scale, 0.75)


def independent(sample: Callable[[Array], Any], log_prob: Callable[[Any], Array]) -> Move:
    """Propose configurations of a reference distribution, whatever the current one is.

    These can leave a region that local moves cannot. The chain forgets its start only after
    about `max(target / reference)` proposals, however high the acceptance, so combine
    this move with local ones.
    """

    def propose(key, x, scale, log_density):
        new = jax.tree.map(lambda a, b: a.astype(b.dtype), sample(key), x)
        return new, log_prob(x) - log_prob(new)

    return Move(propose)
