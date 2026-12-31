r"""Sample both registers of a state instead of tracing one of them.

A `Conditional` of `gaussianx` samples a configuration $x$ and traces a register that is Gaussian for every $x$. If that
register interacts, or if the wavefunction has a factor that correlates it, it is no longer Gaussian. `sample_both`
then gives the amplitude of the joint configuration $(x,n)$ with the same parameters,

$$
\psi(x,n)=\psi_c(x)\,\langle n|\phi(x)\rangle\,e^{f(x,n)},
$$

with an optional factor $f$, for instance a neural network. The second register may also hold bosons in displaced and
squeezed states, a `SqueezedTarget`, and is then sampled in their coordinates $q$. A `backflow` changes the Gaussian
state itself with the whole configuration $(x,n)$ or $(x,q)$: the orbitals of the fermions, or the coordinates at
which the Gaussian of the bosons is evaluated,

$$
\langle q|\phi(x)\rangle\propto e^{-\xi^2/4},\qquad \xi=y+u(x,q),\qquad y=L(x)^T\big(q-d(x)\big).
$$

A configuration is a dictionary of fields, and every field has its own move. The operators are those of
`gaussianx.operator.local`; `hopping` adds fermions whose hopping amplitudes depend on the other fields. Without factor
and backflow, the mean of the local energy at fixed $x$ is the value from Wick's theorem, so trace the register
whenever it is Gaussian: that has less noise.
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
from gaussianx.vqs.conditional import (
    Amplitude,
    Conditional,
    PairTarget,
    Product,
    SlaterTarget,
    SqueezedTarget,
    kernel_ratio,
)
from gaussianx.vqs.occupations import log_slater
from jax import Array

__all__ = ["hopping", "sample_both"]


def _registers(target: Any) -> tuple[type, ...]:
    """Types of the registers of a target, all of which must have amplitudes of occupations, or a `SqueezedTarget`."""
    if isinstance(target, SqueezedTarget):
        return (SqueezedTarget,)
    registers = target.registers if isinstance(target, Product) else (target,)
    for r in registers:
        if not isinstance(r, SlaterTarget | PairTarget):
            raise TypeError(f"A {type(r).__name__} cannot be sampled here.")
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
    backflow: Callable | None
    pairs: int | None

    def __call__(self, params: dict, c: dict) -> Array:
        x = {k: v for k, v in c.items() if k != self.on} if self.x is None else c[self.x]
        value = self.control(params["control"], x)
        if self.factor is not None:
            value += self.factor(params["network"], c)
        if self.registers == (SqueezedTarget,):
            mean, root = self.map(params["target"], x)
            value += SqueezedTarget.log_amplitude((mean, root), c[self.on])
            if self.backflow is not None:
                y = root.mT @ (c[self.on] - mean)
                u = self.backflow(params["network"], c, y)
                value -= u @ (2 * y + u) / 4  # from y^2 to (y + u)^2
            return value
        # Orbitals of a Slater determinant or matrix of a paired state, one per register.
        matrices = self.map(params["target"], x)
        if self.backflow is not None:
            matrices = jax.tree.map(jnp.add, matrices, self.backflow(params["network"], c, matrices))
        matrices = matrices if isinstance(matrices, tuple) else (matrices,)
        parts = jnp.split(c[self.on].astype(int), np.cumsum([len(m) for m in matrices])[:-1])
        for kind, m, n in zip(self.registers, matrices, parts, strict=True):
            value += log_slater(m, n) if kind is SlaterTarget else _log_pairs(m, n, self.pairs)
        return value


def sample_both(
    state: Conditional,
    *,
    on: str = "fermion",
    x: str | None = None,
    factor: Callable[[Any, dict], Array] | None = None,
    backflow: Callable[[Any, dict, Any], Any] | None = None,
    params: Any = None,
    pairs: int | None = None,
) -> Amplitude:
    r"""Return the pure `state` as an amplitude of its control and of the occupations or coordinates of its target.

    Parameters
    ----------
    state
        A `Conditional` with an `Amplitude` as control. Its target is a `SlaterTarget`, a `PairTarget`, a
        `Product` of several of them, or a `SqueezedTarget`.
    on
        Name of the field of the target: occupations, 0 or 1, or the coordinates of a `SqueezedTarget`. The
        registers of a `Product` follow each other in it.
        Every register holds as many particles as it has orbitals, or `2 * pairs` in a `PairTarget`, so use
        moves that conserve the number.
    x
        Name of the field that holds the configuration of the control. By default the control receives the
        dictionary of all other fields.
    factor
        `factor(params, configuration)` is added to the logarithm of the amplitude.
    backflow
        `backflow(params, configuration, reference)` returns a change of `reference` of the same shape: the matrix of
        orbitals or of pairs (only the upper triangle is read), a tuple of them for a `Product`, or the scaled coordinates $y$ of a `SqueezedTarget`.
        It changes the norm of the target at fixed $x$, so $|\psi_c(x)|^2$ is then no longer the distribution of $x$.
    params
        Parameters that `factor` and `backflow` both receive. Define the two functions once, outside loops.
    pairs
        Number of pairs, the same in every `PairTarget`.
    """
    if not isinstance(state, Conditional) or not isinstance(state.control, Amplitude):
        raise TypeError("Only a Conditional whose control is an Amplitude has an amplitude for both registers.")
    registers = _registers(state.target)
    if PairTarget in registers and pairs is None:
        raise ValueError("A PairTarget needs the number of `pairs`.")
    joint = _Joint(state.control.log_psi, state.map, registers, on, x, factor, backflow, pairs)
    values = {"control": state.control.params, "target": state.params}
    if factor is not None or backflow is not None:
        values["network"] = params
    return Amplitude(values, joint)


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
    along_links: bool = field(default=False, metadata={"static": True})

    def local(self, state: Any, c: dict) -> Array:
        """Local value at `c`. Only the occupations are batched, so orbitals that depend on the rest are built once."""
        moved, elements = Hopping(self.amplitude(self.params, c), self.bonds).connected(c[self.on])
        i, j = c[self.on][self.bonds.T].astype(bool)
        first = jnp.argsort(~(i & ~j))[: self.open_bonds]
        # An ansatz can have a faster method for all moves together.
        hopped = getattr(getattr(getattr(state, "log_psi", None), "__self__", None), "hopped", None)
        ratios = (
            None if hopped is None or not self.along_links else hopped(state.params, c, *self.bonds[first][:, ::-1].T)
        )
        if ratios is None:
            ratios = jax.vmap(lambda n: kernel_ratio(state, {**c, self.on: n}, c))(moved[first])
        return jnp.sum(elements[first] * ratios)


def hopping(
    bonds: Any,
    amplitude: Callable[[Any, dict], Array],
    params: Any = None,
    *,
    on: str = "fermion",
    along_links: bool = False,
) -> _SampledHopping:
    r"""$\sum_{ij}t_{ij}(x)c_i^\dagger c_j$ for sampled fermions, over the rows $(i,j)$ of `bonds` with $i\ne j$.

    `amplitude(params, configuration)` returns one $t_{ij}$ per bond, which may depend on the other fields: a
    Peierls phase, or the coordinate of a phonon. List both directions of every bond.
    With `along_links` every bond joins two sites with a link of the lattice of a gauge theory. A `GaugeBackflow` then
    evaluates all of them together, which is faster.
    """
    rows = Counter(map(tuple, np.asarray(bonds).tolist()))
    # A particle can cross a pair of modes in at most one direction.
    open_bonds = sum(max(rows[i, j], rows[j, i]) for i, j in {tuple(sorted(row)) for row in rows})
    return _SampledHopping(params, jnp.asarray(bonds), amplitude, on, open_bonds, along_links)
