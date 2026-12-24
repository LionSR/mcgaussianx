r"""Sample both registers of a state instead of tracing one of them.

A `Conditional` of `gaussianx` samples a configuration $x$ and traces a register that is Gaussian for every $x$. If that
register interacts, or if the wavefunction has a factor that correlates it, it is no longer Gaussian. `sample_both`
then gives the amplitude of the joint configuration $(x,n)$ with the same parameters,

$$
\psi(x,n)=\psi_c(x)\,\langle n|\phi(x)\rangle\,e^{f(x,n)},
$$

with an optional factor $f$, for instance a neural network. A configuration is a dictionary of fields, and
every field has its own move. The operators are those of `gaussianx.operator.local`; `hopping` adds fermions whose
hopping amplitudes depend on the other fields. Without the factor, the mean of the local energy over $n$ at fixed $x$
is the value from Wick's theorem, so trace the register whenever it is Gaussian: that has less noise.
"""

from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.gaussian.fock_slater import bits_to_indices
from gaussianx.gaussian.pfaffian import slogpf
from gaussianx.operator.local import Hopping
from gaussianx.vqs.conditional import Amplitude, Conditional, PairTarget, Product, SlaterTarget, kernel_ratio
from gaussianx.vqs.occupations import log_slater
from jax import Array

__all__ = ["hopping", "sample_both"]


def _registers(target: Any) -> tuple[type, ...]:
    """Types of the registers of a target, all of which must have amplitudes of occupations."""
    registers = target.registers if isinstance(target, Product) else (target,)
    for r in registers:
        if not isinstance(r, SlaterTarget | PairTarget):
            raise TypeError(f"There is no amplitude of occupations for a {type(r).__name__}.")
    return tuple(type(r) for r in registers)


def _log_pairs(F: Array, n: Array, pairs: int) -> Array:
    r"""$\ln\langle n|\exp(\frac12\sum F_{ij}c_i^\dagger c_j^\dagger)|0\rangle$."""
    occupied = bits_to_indices(n, 2 * pairs)
    sign, logabs = slogpf(F[occupied[:, None], occupied[None, :]])
    return logabs + jnp.log(sign + 0j)


@dataclass(frozen=True)
class _Joint:
    """Amplitude of both registers. Equal arguments give equal functions, so nothing is compiled twice."""

    control: Callable
    map: Callable
    registers: tuple[type, ...]
    on: str
    x: str | None
    factor: Callable | None
    pairs: int | None

    def __call__(self, params: dict, c: dict) -> Array:
        x = {k: v for k, v in c.items() if k != self.on} if self.x is None else c[self.x]
        value = self.control(params["control"], x)
        # Orbitals of a Slater determinant or matrix of a paired state, one per register.
        matrices = self.map(params["target"], x)
        matrices = matrices if isinstance(matrices, tuple) else (matrices,)
        parts = jnp.split(c[self.on].astype(int), np.cumsum([len(m) for m in matrices])[:-1])
        for kind, m, n in zip(self.registers, matrices, parts, strict=True):
            value += log_slater(m, n) if kind is SlaterTarget else _log_pairs(m, n, self.pairs)
        return value if self.factor is None else value + self.factor(params["factor"], c)


def sample_both(
    state: Conditional,
    *,
    on: str = "fermion",
    x: str | None = None,
    factor: Callable[[Any, dict], Array] | None = None,
    params: Any = None,
    pairs: int | None = None,
) -> Amplitude:
    """Return the pure `state` as an amplitude of its control and of the occupations of its target.

    Parameters
    ----------
    state
        A `Conditional` with an `Amplitude` as control. Its target is a `SlaterTarget`, a `PairTarget`, or a
        `Product` of several of them.
    on
        Name of the field of occupations, 0 or 1. The registers of a `Product` follow each other in it.
        Every register holds as many particles as it has orbitals, or `2 * pairs` in a `PairTarget`, so use
        moves that conserve the number.
    x
        Name of the field that holds the configuration of the control. By default the control receives the
        dictionary of all other fields.
    factor, params
        `factor(params, configuration)` is added to the logarithm of the amplitude. Define it once, outside loops.
    pairs
        Number of pairs, the same in every `PairTarget`.
    """
    if not isinstance(state, Conditional) or not isinstance(state.control, Amplitude):
        raise TypeError("Only a Conditional whose control is an Amplitude has an amplitude for both registers.")
    registers = _registers(state.target)
    if PairTarget in registers and pairs is None:
        raise ValueError("A PairTarget needs the number of `pairs`.")
    joint = _Joint(state.control.log_psi, state.map, registers, on, x, factor, pairs)
    values = {"control": state.control.params, "target": state.params}
    return Amplitude(values if factor is None else values | {"factor": params}, joint)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _SampledHopping:
    """The operator of `hopping`."""

    params: Any
    bonds: Array
    amplitude: Callable = field(metadata={"static": True})
    on: str = field(metadata={"static": True})
    open_bonds: int = field(metadata={"static": True})
    """Largest number of bonds that a particle can cross in one configuration."""

    def local(self, state: Any, c: dict) -> Array:
        """Local value at `c`. Only the occupations are batched, so orbitals that depend on the rest are built once."""
        moved, elements = Hopping(self.amplitude(self.params, c), self.bonds).connected(c[self.on])
        i, j = c[self.on][self.bonds.T].astype(bool)
        first = jnp.argsort(~(i & ~j))[: self.open_bonds]
        ratios = jax.vmap(lambda n: kernel_ratio(state, {**c, self.on: n}, c))(moved[first])
        return jnp.sum(elements[first] * ratios)


def hopping(
    bonds: Any, amplitude: Callable[[Any, dict], Array], params: Any = None, *, on: str = "fermion"
) -> _SampledHopping:
    r"""$\sum_{ij}t_{ij}(x)c_i^\dagger c_j$ for sampled fermions, over the rows $(i,j)$ of `bonds` with $i\ne j$.

    `amplitude(params, configuration)` returns one $t_{ij}$ per bond, which may depend on the other fields: a
    Peierls phase, or the coordinate of a phonon. List both directions of every bond.
    """
    rows = Counter(map(tuple, np.asarray(bonds).tolist()))
    # A particle can cross a pair of modes in at most one direction.
    open_bonds = sum(max(rows[i, j], rows[j, i]) for i, j in {tuple(sorted(row)) for row in rows})
    return _SampledHopping(params, jnp.asarray(bonds), amplitude, on, open_bonds)
