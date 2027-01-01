"""Wavefunctions of continuous fields, such as the links of a gauge theory, in NetKet's drivers."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from math import prod
from typing import Any

import jax
import jax.numpy as jnp
import netket as nk
from gaussianx.vqs.conditional import Amplitude
from jax import Array
from netket.experimental.hilbert import ContinuousHilbert
from netket.sampler import Sampler, SamplerState
from netket.utils import struct
from netket.utils.dispatch import dispatch

from ..sampling import Chains, Metropolis


class FieldSpace(ContinuousHilbert):
    """Configurations that are real arrays of a given `shape`, flattened as NetKet expects."""

    def __init__(self, shape: tuple[int, ...]):
        self.shape = tuple(shape)
        super().__init__((float("inf"),) * prod(self.shape))

    @property
    def size(self) -> int:
        return len(self.domain)

    @property
    def _attrs(self) -> tuple:
        return (self.shape,)


@dispatch
def random_state(hilbert: FieldSpace, key, size: int, *, dtype):
    """Arrays of the right shape, from which NetKet infers types. The chains start at the `start` of `FieldSampler`."""
    return jax.random.normal(key, (size, hilbert.size), dtype)


@dataclass(frozen=True)
class FieldModel:
    """The model of `log_psi(params, x)`, a function of one configuration."""

    log_psi: Callable[[Any, Array], Array]
    shape: tuple[int, ...]

    def apply(self, variables: dict, x: Array, **_) -> Array:
        return jax.vmap(partial(self.log_psi, variables["params"]))(x.reshape(-1, *self.shape)).reshape(x.shape[:-1])


class FieldOperator(nk.operator.ContinuousOperator):
    """An operator with a method `local(state, x)`, such as `KogutSusskind`, for the wavefunction `log_psi`."""

    operator: Any
    log_psi: Callable = struct.field(pytree_node=False)

    def __init__(self, hilbert: FieldSpace, operator: Any, log_psi: Callable):
        self.operator, self.log_psi = operator, log_psi
        super().__init__(hilbert)

    @property
    def is_hermitian(self) -> bool:
        return self.operator.hermitian

    @property
    def _attrs(self) -> tuple:
        return (self.hilbert, id(self.operator), self.log_psi)

    def _expect_kernel(self, logpsi: Callable, variables: dict, x: Array) -> Array:
        # `logpsi` is the same function for a batch. The operator may know its derivatives, which needs `log_psi` itself.
        state = Amplitude(variables["params"], self.log_psi)
        return jax.vmap(partial(self.operator.local, state))(x.reshape(-1, *self.hilbert.shape))


class ChainState(SamplerState):
    """The `Chains` of `Metropolis`."""

    chains: Chains

    def __init__(self, chains: Chains):
        self.chains = chains
        super().__init__()


class FieldSampler(Sampler):
    """`Metropolis` as a NetKet sampler. Its step sizes are tuned once before every new set of samples."""

    metropolis: Metropolis = struct.field(pytree_node=False)
    thin: int = struct.field(pytree_node=False)
    start: Array

    def __init__(self, hilbert: FieldSpace, metropolis: Metropolis, start: Array, *, thin: int = 1):
        self.metropolis, self.start, self.thin = metropolis, start, thin
        super().__init__(hilbert, dtype=start.dtype)

    @property
    def n_chains(self) -> int:
        return len(self.start)

    def _init_state(self, model: FieldModel, variables: dict, key: Array) -> ChainState:
        # Raw key data, which Flax can serialize.
        ket = Amplitude(variables["params"], model.log_psi)
        chains = self.metropolis.init(jax.random.key_data(key), ket, self.start)
        # Acceptances at their targets, so that the first reset leaves the step sizes alone.
        rates = tuple(
            jnp.full_like(s, block.move.target or 0)
            for block, s in zip(self.metropolis.blocks, chains.scales, strict=True)
        )
        return ChainState(chains._replace(acceptance=rates))

    def _reset(self, model: FieldModel, variables: dict, state: ChainState) -> ChainState:
        return ChainState(self.metropolis.adapt(state.chains))

    def _sample_chain(self, model, variables, state, chain_length, return_log_probabilities=False):
        ket = Amplitude(variables["params"], model.log_psi)
        chains, x = self.metropolis.run(ket, state.chains, chain_length, thin=self.thin)
        flat = x.reshape(*x.shape[:2], -1)
        if return_log_probabilities:
            return (flat, jax.vmap(jax.vmap(ket.log_probability))(x)), ChainState(chains)
        return flat, ChainState(chains)


def field_state(
    state: Amplitude, operator: Any, metropolis: Metropolis, start: Array, *, thin: int = 1, **options
) -> tuple[nk.vqs.MCState, FieldOperator]:
    """NetKet's `MCState` and operator for a wavefunction of continuous fields.

    The chains begin at the configurations `start`, with the chains along the first axis. `thin` sweeps separate two
    samples, and `options`, such as `n_samples` and `chunk_size`, go to `MCState`. Both results are meant for
    the drivers of NetKet, such as `VMC_SR`.
    """
    space = FieldSpace(start.shape[1:])
    sampler = FieldSampler(space, metropolis, start, thin=thin)
    model = FieldModel(state.log_psi, space.shape)
    variables = {"params": state.params}
    return nk.vqs.MCState(sampler, model, variables=variables, **options), FieldOperator(space, operator, state.log_psi)
