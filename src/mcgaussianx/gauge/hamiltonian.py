"""The Kogut-Susskind Hamiltonian."""

from dataclasses import dataclass, field
from functools import lru_cache
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.operator.local import Kinetic
from gaussianx.vqs.conditional import Amplitude, Between, Conditional
from jax import Array

from ..joint import hopping
from .electric import laplacian
from .lattice import GaugeLattice
from .observables import one_body

__all__ = ["KogutSusskind"]


@dataclass(frozen=True)
class _OnFields:
    """Terms of the Hamiltonian as functions of a configuration `c` with sampled fermions."""

    lattice: GaugeLattice
    links: str
    on: str

    def move(self, c: dict, step: Array) -> dict:
        step = step.reshape(self.lattice.n_links, -1)  # `Kinetic` numbers all directions
        return {**c, self.links: self.lattice.group.displace(c[self.links], step)}

    def amplitudes(self, params: tuple, c: dict) -> Array:
        t, mu = params
        U = self.lattice.hops(c[self.links]).ravel()
        return jnp.tile(-t * jnp.concatenate((U, U.conj())), len(mu))


# Methods are equal only if they belong to the same object, and new functions would compile again.
_on_fields = lru_cache(maxsize=None)(_OnFields)


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class _Potential:
    """Magnetic energy, mass and chemical potentials at sampled links and occupations."""

    hamiltonian: "KogutSusskind"
    fields: _OnFields = field(metadata={"static": True})

    def local(self, state: Conditional, c: dict) -> Array:
        """The energy of the configuration, whatever the state."""
        H = self.hamiltonian
        n = c[self.fields.on].reshape(len(H.mu), H.lattice.n_sites, -1).sum(-1)
        return sum(jnp.sum(v) for v in H.potential(c[self.fields.links], n).values())


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class KogutSusskind:
    r"""Kogut-Susskind Hamiltonian of staggered fermions of several species $\alpha$.

    $$
    H=\frac{g^2}{2}\sum_lE_l^2+g_m\sum_p\Big(1-\frac1N\mathrm{Re\,tr}\,U_p\Big)
    -t\sum_{x,e,\alpha}(\psi^\dagger_{x\alpha}U_{x,e}\psi_{x+e,\alpha}+\mathrm{h.c.})+\sum_{x\alpha}(m(-1)^x+\mu_\alpha)n_{x\alpha}.
    $$

    The fermions have $N$ colors, 1 for compact QED. $E_l^2$ is the squared charge or the
    Casimir operator, $j(j+1)$ for SU(2) and 4/3 for the triplet of SU(3). With `GaugeLattice(staggered=True)` the
    hopping of every link has the sign `signs_of_hops`. This is an operator for `gaussianx.operator.local` and `minimize`, for states of `GaugeMatter`.
    """

    lattice: GaugeLattice = field(metadata={"static": True})
    g2: Array
    magnetic: Array
    t: Array
    mass: Array
    mu: Array
    """One chemical potential per species."""
    hermitian: ClassVar[bool] = True

    @property
    def longest_step(self) -> Array:
        r"""Longest stable step $\tau$ of `minimize(..., natural=True)` with `optax.sgd(tau)` at strong coupling.

        A step multiplies an excitation of energy $\epsilon$ by $1-\tau\epsilon$, which grows for $\tau>2/\epsilon$.
        The largest electric energy that $\Psi_G$ describes is that of two loops around one plaquette.
        """
        return 1 / (self.g2 * self.lattice.group.pair_casimir)

    def densities(self, state: Amplitude | Conditional | Between, theta: Array) -> dict[str, Array]:
        """Energy at fixed angles by terms, whose entries sum to `local`.

        The entries are complex. For a single state only `electric` has an imaginary part, whose mean is zero.
        `electric` is one number, `magnetic` has one
        entry per plaquette, `hopping` one per link, `onsite` one per site and `chemical` one per species. An `Amplitude`
        of the links has no fermions, and only the first two.
        """
        electric = -self.g2 / 2 * laplacian(state, theta, self.lattice)
        if isinstance(state, Amplitude):
            return {"electric": electric, "magnetic": self._magnetic(theta)}
        moments = one_body(state, theta)
        i, j = self.lattice.links.T
        U = self.lattice.hops(theta)
        density = jnp.einsum("sxaxa->sx", moments)
        # The two directions of a hop are conjugates of each other only if the bra is the ket.
        hops = [U * G[i, :, j, :] + (U.conj() * jnp.matrix_transpose(G[j, :, i, :])) for G in moments]
        return {
            "electric": electric,
            "hopping": -self.t * sum(jnp.sum(v, axis=(-2, -1)) for v in hops),
            **self.potential(theta, density),
        }

    def _magnetic(self, theta: Array) -> Array:
        return self.magnetic * (1 - self.lattice.plaquette_traces(theta).real)

    def potential(self, theta: Array, density: Array) -> dict[str, Array]:
        """The terms `magnetic`, `onsite` from the mass, and `chemical`, for a `density` of shape `(species, sites)`."""
        return {
            "magnetic": self._magnetic(theta),
            "onsite": self.mass * self.lattice.signs * jnp.sum(density, axis=0),
            "chemical": self.mu * jnp.sum(density, axis=1),
        }

    def local(self, state: Amplitude | Conditional | Between, theta: Array) -> Array:
        """Local energy at `theta`."""
        return sum(jnp.sum(v) for v in self.densities(state, theta).values())

    def sampled(self, *, links: str = "link", on: str = "fermion") -> tuple:
        """Operators for `mc.minimize` with the fermions sampled too, for `mc.sample_both(state, x=links, on=on)`.

        The occupations are ordered by species, then sites, then colors. Their sum is this Hamiltonian.
        For a `canted` state the sampler also needs moves of fermions between the species.
        """
        lattice, species = self.lattice, len(self.mu)
        colors = np.arange(lattice.group.colors)
        i, j = (len(colors) * end[:, None] + colors for end in lattice.links.T)
        forward = np.stack(np.broadcast_arrays(i[:, :, None], j[:, None, :]), -1).reshape(-1, 2)
        both = np.concatenate((forward, forward[:, ::-1]))
        bonds = np.concatenate([both + k * lattice.n_sites * len(colors) for k in range(species)])
        fields = _on_fields(lattice, links, on)
        weights = jnp.broadcast_to(self.g2 / 2, lattice.n_links * lattice.group.dimension)
        return (
            Kinetic(weights, fields.move, batch=256),  # as fast as all directions together on an A100, with less memory
            hopping(bonds, fields.amplitudes, (self.t, self.mu), on=on, along_links=True),
            _Potential(self, fields),
        )
