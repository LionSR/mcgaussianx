r"""Markov chains and exact samples of configurations with several kinds of variables.

A configuration is a PyTree, for instance `{"spin": s, "phonon": x, "link": theta}`. Fields
keep their own shape and type. `Metropolis` updates them in turn by a sequence of `Block`s,
each accepted or rejected on its own, which leaves the joint distribution invariant.
`Independent` has the same interface for states that can be sampled directly.

    sampler = Metropolis([Block(flip(), "spin", repeat=16), Block(translate(0.5), "phonon")])
    chains = sampler.init(key, state, x0)          # x0 has one configuration per chain
    chains = sampler.warmup(state, chains, 200)    # tunes the step sizes, then freezes them
    chains, x = sampler.run(state, chains, 1000)   # x has the axes (chain, draw, ...)

`state` is any PyTree with a method `log_probability(x)` for one configuration, among them
the states of `gaussianx.vqs.conditional`. Its arrays may change between calls. The functions
it contains and `observe` are part of the compiled program, so define them once, outside loops:
a new `lambda` compiles again.

If JAX sees several devices, for example the GPUs of one node, the chains and samples are divided equally among them,
see `over_samples`. The random numbers and the results are those of one device, up to rounding.
"""

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.extend.core import jaxpr_as_fun
from jax.interpreters.partial_eval import partial_eval_jaxpr_nounits

from .moves import Move

__all__ = ["Block", "Chains", "Independent", "Metropolis"]

CHAINS = "chains"  # name of the batch axis inside `advance`, for reductions over the chains of one device


class Chains(NamedTuple):
    """Positions of all chains, step sizes and acceptance rates of all blocks, and the random key."""

    x: Any
    scales: tuple[Array, ...]
    acceptance: tuple[Array, ...]
    """Fraction of accepted proposals in the last call, one number per block."""
    drift: Array
    """Largest difference, at the end of the last call, between the accumulated and a new log-probability."""
    key: Array


@dataclass(frozen=True, eq=False)
class Block:
    """`repeat` successive proposals of a `move` on one field, or on the whole configuration."""

    move: Move
    on: str | None = None
    repeat: int = 1

    def replace(self, x: Any, value: Any) -> Any:
        """The configuration `x` with a new value of the field."""
        return value if self.on is None else {**x, self.on: value}

    def validate(self, state: Any, x: Any) -> None:
        """Any state with `log_probability` will do."""

    def advance(self, state: Any, scale: Array, x: Any, log_p: Array, key: Array):
        """Apply the block to one chain; return the position, its log-probability and the acceptance."""
        start = x if self.on is None else x[self.on]

        def log_density(value):
            return state.log_probability(self.replace(x, value))

        if self.on is not None:
            log_density = _specialize(lambda s, v: s[0].log_probability(self.replace(s[1], v)), (state, x), start)

        def attempt(carry, key):
            value, log_p = carry
            propose_key, accept_key = jax.random.split(key)
            new, correction = self.move.propose(propose_key, value, scale, log_density)
            log_new = log_density(new)
            # A comparison with an undefined probability is false, so such proposals are rejected.
            accept = -jax.random.exponential(accept_key, (), log_p.dtype) < log_new - log_p + correction
            value = jax.tree.map(lambda a, b: jnp.where(accept, a, b), new, value)
            return (value, jnp.where(accept, log_new, log_p)), accept

        (value, log_p), accepted = jax.lax.scan(attempt, (start, log_p), jax.random.split(key, self.repeat))
        return self.replace(x, value), log_p, jnp.mean(accepted, dtype=log_p.dtype)


def _specialize(f: Callable, fixed: Any, y: Any) -> Callable:
    """`f(fixed, .)` with everything that depends only on `fixed` computed now, for arguments like `y`.

    The determinants of a move of the fermions, for example, need the hopping matrix of the links only once.
    """
    closed, shape = jax.make_jaxpr(f, return_shape=True)(fixed, y)
    leaves, out = jax.tree.leaves(fixed), jax.tree.structure(shape)
    unknown = [False] * len(leaves) + [True] * len(jax.tree.leaves(y))
    known, rest, _, _ = partial_eval_jaxpr_nounits(closed, unknown, instantiate=True)
    saved = jaxpr_as_fun(known)(*leaves)
    return lambda y: jax.tree.unflatten(out, jaxpr_as_fun(rest)(*saved, *jax.tree.leaves(y)))


def _positions(state: Any, x: Any) -> Any:
    return x


def over_samples(f: Callable, *xs: Any, chunk: int | None = None, axis_name: str | None = None) -> Any:
    """`jax.vmap(f)(*xs)` on all local devices, with at most `chunk` samples at a time on each of them.

    A number of samples that is not a multiple of the number of devices stays on one device. Without a `chunk`, `f`
    may use collective operations over the samples of its device by their `axis_name`.
    """

    def batch(*xs):
        if chunk is None:
            return jax.vmap(f, axis_name=axis_name)(*xs)
        return jax.lax.map(lambda x: f(*x), xs, batch_size=chunk)

    devices = jax.local_devices()
    n = len(jax.tree.leaves(xs)[0])
    # Inside the `shard_map` of a caller the devices are taken.
    if len(devices) == 1 or n % len(devices) or jax.sharding.get_abstract_mesh().manual_axes:
        return batch(*xs)
    mesh, spec = jax.sharding.Mesh(np.array(devices), ("samples",)), jax.sharding.PartitionSpec("samples")
    # Every device runs its own loops, so no value is the same on all of them by construction.
    shared = jax.shard_map(batch, mesh=mesh, in_specs=spec, out_specs=spec, check_vma=False)
    # Outside `jit`, a `shard_map` compiles every single operation of `f` by itself.
    return jax.jit(shared)(*xs)


def observed(observe: Callable, state: Any, x: Any, chunk: int | None) -> Any:
    """`observe` for a batch of configurations, see `over_samples`."""
    return over_samples(partial(observe, state), x, chunk=chunk)


def _warn_of_drift(chains: Chains) -> None:
    """Rounding errors stay far below 0.1; a larger drift means that the updates used wrong weights."""
    if not isinstance(chains.drift, jax.core.Tracer) and not chains.drift < 0.1:
        warnings.warn(
            f"The accumulated log-probability is off by {chains.drift:.2g}, so these samples are wrong. "
            "Check that the contour fits the temperature and bounds all levels.",
            RuntimeWarning,
            stacklevel=3,
        )


@dataclass(frozen=True, eq=False)
class Metropolis:
    """Metropolis updates of the fields of a configuration, block after block. One pass is a sweep."""

    blocks: Sequence[Block]

    def __post_init__(self):
        object.__setattr__(self, "blocks", tuple(self.blocks))

    def init(self, key: Array, state: Any, x: Any) -> Chains:
        """Start chains at the configurations `x`, whose leading axis counts the chains."""
        try:
            log_p = over_samples(state.log_probability, x)
        except (TypeError, ValueError, IndexError) as error:
            raise ValueError(
                "x must hold one configuration per chain, with the chains along the first axis."
            ) from error
        if not jnp.all(jnp.isfinite(log_p)):
            raise ValueError("Every chain must start at a configuration of finite, nonzero probability.")
        for block in self.blocks:
            block.move.check(x if block.on is None else x[block.on])
            block.validate(state, jax.tree.map(lambda v: v[0], x))
        scales = tuple(jnp.asarray(b.move.scale, log_p.dtype) for b in self.blocks)
        return Chains(x, scales, tuple(jnp.zeros_like(s) for s in scales), jnp.zeros((), log_p.dtype), key)

    def _sweep(self, state: Any, scales: tuple, x: Any, log_p: Array, key: Array):
        rates = []
        for block, scale, k in zip(self.blocks, scales, jax.random.split(key, len(self.blocks)), strict=True):
            advance = partial(block.advance, state, scale)
            x, log_p, rate = over_samples(advance, x, log_p, jax.random.split(k, len(log_p)), axis_name=CHAINS)
            rates.append(jnp.mean(rate))
        return x, log_p, tuple(rates)

    def _tune(self, scales: tuple, rates: tuple, gain: float | Array) -> tuple:
        """Step sizes moved towards the target acceptances."""
        return tuple(
            s if b.move.target is None else jnp.minimum(s * jnp.exp(gain * (r - b.move.target)), b.move.limit)
            for b, s, r in zip(self.blocks, scales, rates, strict=True)
        )

    def adapt(self, chains: Chains, gain: float = 0.5) -> Chains:
        """Tune the step sizes once by the last acceptances, for a state that is being optimized."""
        return chains._replace(scales=self._tune(chains.scales, chains.acceptance, gain))

    def _finish(self, state: Any, x: Any, log_p: Array, scales: tuple, rates: tuple, key: Array) -> Chains:
        drift = jnp.max(jnp.abs(over_samples(state.log_probability, x) - log_p))
        return Chains(x, scales, tuple(jnp.mean(r) for r in rates), drift, key)

    def warmup(self, state: Any, chains: Chains, sweeps: int) -> Chains:
        """Discard `sweeps` sweeps while tuning the step sizes, by decreasing amounts, to the target acceptances."""
        chains = self._warmup(state, chains, sweeps)
        _warn_of_drift(chains)
        return chains

    @partial(jax.jit, static_argnames=("self", "sweeps"))
    def _warmup(self, state: Any, chains: Chains, sweeps: int) -> Chains:
        key, start = jax.random.split(chains.key)

        def step(carry, inputs):
            x, log_p, scales = carry
            t, k = inputs
            x, log_p, rates = self._sweep(state, scales, x, log_p, k)
            return (x, log_p, self._tune(scales, rates, 2 / (1 + t) ** 0.6)), rates

        carry = chains.x, over_samples(state.log_probability, chains.x), chains.scales
        inputs = jnp.arange(sweeps), jax.random.split(start, sweeps)
        (x, log_p, scales), rates = jax.lax.scan(step, carry, inputs)
        return self._finish(state, x, log_p, scales, rates, key)

    def run(
        self,
        state: Any,
        chains: Chains,
        draws: int,
        *,
        thin: int = 1,
        observe: Callable[[Any, Any], Any] = _positions,
        chunk: int | None = None,
    ) -> tuple[Chains, Any]:
        """Return the advanced chains and `observe(state, x)` after every `thin` sweeps.

        The results have the leading axes `(chain, draw)`. By default they are the
        configurations; observing a few numbers instead saves memory. The probability of the
        present positions is evaluated anew, so `state` may differ from the previous call.
        `chunk` chains are observed at a time, which bounds the memory.
        """
        chains, values = self._run(state, chains, draws, thin, observe, chunk)
        _warn_of_drift(chains)
        return chains, values

    @partial(jax.jit, static_argnames=("self", "draws", "thin", "observe", "chunk"))
    def _run(
        self, state: Any, chains: Chains, draws: int, thin: int, observe: Callable, chunk: int | None
    ) -> tuple[Chains, Any]:
        key, start = jax.random.split(chains.key)

        def sweep(carry, k):
            x, log_p, rates = self._sweep(state, chains.scales, *carry, k)
            return (x, log_p), rates

        def draw(carry, k):
            carry, rates = jax.lax.scan(sweep, carry, jax.random.split(k, thin))
            return carry, (observed(observe, state, carry[0], chunk), rates)

        carry = chains.x, over_samples(state.log_probability, chains.x)
        (x, log_p), (values, rates) = jax.lax.scan(draw, carry, jax.random.split(start, draws))
        values = jax.tree.map(lambda v: jnp.swapaxes(v, 0, 1), values)
        return self._finish(state, x, log_p, chains.scales, rates, key), values


@dataclass(frozen=True, eq=False)
class Independent:
    """Direct samples of a state that has a method `sample(key)`, with the interface of `Metropolis`."""

    n_chains: int = 1024

    def init(self, key: Array, state: Any, x: Any = None) -> Chains:
        """Independent samples need no starting configurations."""
        return Chains(None, (), (), jnp.zeros(()), key)

    def warmup(self, state: Any, chains: Chains, sweeps: int) -> Chains:
        """Nothing to tune or to forget."""
        return chains

    def adapt(self, chains: Chains, gain: float = 0.5) -> Chains:
        """Nothing to tune."""
        return chains

    @partial(jax.jit, static_argnames=("self", "draws", "thin", "observe", "chunk"))
    def run(
        self,
        state: Any,
        chains: Chains,
        draws: int,
        *,
        thin: int = 1,
        observe: Callable[[Any, Any], Any] = _positions,
        chunk: int | None = None,
    ) -> tuple[Chains, Any]:
        """Return `observe(state, x)` of new samples with the leading axes `(chain, draw)`. `chunk` samples are observed at a time."""
        key, start = jax.random.split(chains.key)

        def draw(_, k):
            x = jax.vmap(state.sample)(jax.random.split(k, self.n_chains))
            return None, observed(observe, state, x, chunk)

        _, values = jax.lax.scan(draw, None, jax.random.split(start, draws))
        return chains._replace(key=key), jax.tree.map(lambda v: jnp.swapaxes(v, 0, 1), values)
