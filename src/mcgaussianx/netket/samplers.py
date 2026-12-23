r"""Perfect and Markov-chain samplers of lattice occupations for NetKet.

- `perfect_sampler`: independent samples of a determinant, of a rotated determinant, or of a
  state in `gaussianx.vqs.conditional`, among them normalizing flows.
- `lattice_sampler`: a Markov chain for any other wavefunction. Its proposals are local
  moves and, with a `reference`, whole configurations drawn from a simpler ket. The
  Metropolis test corrects for the difference between the two states.
- `thermofield_sampler`: a Markov chain for purified thermal states.
"""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from gaussianx.vqs.occupations import log_amplitude, sample
from jax import Array
from netket.jax.sharding import shard_along_axis
from netket.sampler import Sampler, SamplerState
from netket.sampler.rules import MetropolisRule
from netket.utils import struct

from .operators import fermions


class ThermofieldRule(MetropolisRule):
    r"""Exchange two sites of a purified state $(x,\tilde y)$ in one or both spins and in one or both layers.

    Exchanging the same sites in both layers keeps the acceptance high at high
    temperature, where the two configurations are nearly equal. A small share of the
    proposals exchanges the layers. Every proposal is its own inverse and conserves each population.
    """

    edges: Array
    populations: tuple[int, int] = struct.field(pytree_node=False)

    def __init__(self, edges, populations):
        self.edges = jnp.asarray(edges)
        self.populations = tuple(populations)

    def random_state(rule, sampler, machine, parameters, state, key):
        n = sampler.hilbert.size // 4
        keys = jax.random.split(key, (2, sampler.n_batches))
        place = lambda k, number: jax.random.permutation(k, jnp.arange(n) < number)
        down, up = (jax.vmap(place, (0, None))(k, m) for k, m in zip(keys, rule.populations, strict=True))
        return jnp.concatenate((down, down, up, up), -1).astype(sampler.dtype)

    def transition(rule, sampler, machine, parameters, state, key, x):
        def propose(key, x):
            ks = jax.random.split(key, 4)
            layers = x.reshape(2, 2, -1)  # spin, layer, site
            i, j = rule.edges[jax.random.randint(ks[0], (), 0, len(rule.edges))]
            choice = jnp.array([[True, False], [False, True], [True, True]])
            spin, layer = choice[jax.random.randint(ks[1], (2,), 0, 3)]
            chosen = (spin[:, None] & layer)[:, :, None]
            order = jnp.arange(layers.shape[-1]).at[i].set(j).at[j].set(i)
            moved = jnp.where(chosen, layers[:, :, order], layers)
            return jnp.where(jax.random.uniform(ks[2]) < 0.03, layers[:, ::-1], moved).ravel()

        return jax.vmap(propose)(jax.random.split(key, len(x)), x), None


class SiteExchangeRule(MetropolisRule):
    """Exchange the occupations of both spins between the two sites of an edge."""

    edges: Array

    def __init__(self, edges):
        self.edges = jnp.asarray(edges)

    def transition(rule, sampler, machine, parameters, state, key, x):
        i, j = rule.edges[jax.random.randint(key, (len(x),), 0, len(rule.edges))].T
        row, spins = jnp.arange(len(x)), x.reshape(len(x), 2, -1)
        moved = spins.at[row, :, i].set(spins[row, :, j]).at[row, :, j].set(spins[row, :, i])
        return moved.reshape(x.shape), None


class ReferenceRule(MetropolisRule):
    r"""Propose configurations drawn from a normalized ket $\phi$, independent of the current one.

    The Hastings correction is $|\phi(x)|^2/|\phi(x')|^2$, so the chain keeps its target
    for every $\phi$ that vanishes nowhere on it. The number of steps to forget the start
    is about the largest ratio of the target to $|\phi|^2$, which can be large even at a
    high acceptance. Combine this rule with local moves.
    """

    ket: Any

    def __init__(self, ket):
        self.ket = ket

    def transition(rule, sampler, machine, parameters, state, key, x):
        proposed, log_p = sample(rule.ket, key, len(x))
        return proposed.astype(x.dtype), 2 * log_amplitude(rule.ket, x).real - log_p


class PerfectState(SamplerState):
    """The random key; independent samples need no other memory."""

    key: Array

    def __init__(self, key):
        self.key = key
        super().__init__()


class PerfectSampler(Sampler):
    """Independent samples from a model with a method `sample(params, key, n_samples)`."""

    @property
    def is_exact(self) -> bool:
        return True

    def _init_state(self, model, variables, key):
        return PerfectState(key)

    def _reset(self, model, variables, state):
        return state

    @partial(jax.jit, static_argnames=("model", "chain_length", "return_log_probabilities"))
    def _sample_chain(self, model, variables, state, chain_length, return_log_probabilities=False):
        new, key = jax.random.split(state.key)
        x = model.sample(variables["params"], key, self.n_batches * chain_length).astype(self.dtype)
        x = shard_along_axis(x.reshape(self.n_batches, chain_length, -1), axis=0)
        state = state.replace(key=new)
        if return_log_probabilities:
            return (x, self.machine_pow * model.apply(variables, x).real), state
        return x, state


def perfect_sampler(hilbert: Any, *, machine_pow: int = 2) -> Any:
    """Sampler of independent configurations of a model that has a method `sample`.

    These are a `KetModel` of a determinant or a rotated determinant, and a `KernelModel`,
    with `machine_pow=1`, of a state in `gaussianx.vqs.conditional` that has `sample`.
    """
    return PerfectSampler(hilbert, machine_pow=machine_pow, dtype=None)


def lattice_sampler(
    n_sites: int, down: int, up: int, edges: Any, *, reference: Any = None, share: float = 0.1, **options
) -> Any:
    """Metropolis sampler that hops one electron or exchanges two sites, with equal probability.

    With a normalized `reference` ket, for instance the determinant from which an optimization
    starts, a fraction `share` of the proposals are new samples of it. They can leave a region
    that local moves cannot. The space is `fermions(n_sites, down, up)`;
    `edges` lists the pairs of sites, and `options` go to NetKet's `MetropolisSampler`.
    """
    hilbert, edges, rules = fermions(n_sites, down, up), np.asarray(edges), nk.sampler.rules
    moves, weights = [rules.FermionHopRule(hilbert, clusters=edges), SiteExchangeRule(edges)], [0.5, 0.5]
    if reference is not None:
        moves.append(ReferenceRule(reference))
        weights = [(1 - share) / 2, (1 - share) / 2, share]
    return nk.sampler.MetropolisSampler(hilbert, rules.MultipleRules(moves, weights), **options)


def thermofield_sampler(n_sites: int, down: int, up: int, edges: Any, **options) -> Any:
    """Metropolis sampler of purified states with `down` and `up` fermions in each layer.

    Its space is `fermions(2 * n_sites, 2 * down, 2 * up)`, as `NeuralThermofield` expects.
    `edges` lists the pairs of sites to exchange; `options` go to NetKet's `MetropolisSampler`.
    """
    rule = ThermofieldRule(edges, (down, up))
    return nk.sampler.MetropolisSampler(fermions(2 * n_sites, 2 * down, 2 * up), rule, **options)
