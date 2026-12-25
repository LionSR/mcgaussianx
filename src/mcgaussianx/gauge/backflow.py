r"""Orbitals that depend on the links and on the occupations of all sites, with exact gauge symmetry.

`GaugeMatter` has Slater determinants at fixed links, so its fermions are correlated only through the links. Here a
network lets the orbitals depend on the occupations as well,

$$
\langle n|\Psi(U)\rangle=\Psi_G(U)\,\frac{\det\big[W(U,N)\big]_{n}}{\sqrt{\det F(U)^\dagger F(U)}},\qquad
W_x(U,N)=\sum_m\big(c_m+\delta_m(x)\big)\big[T_m(h'/b)D\big]_x,\qquad h'_{xy}=(1+a_{xy})\,U_{xy},
$$

where $F$ are the orbitals without the network. The corrections $\delta_m(x)$ and $a_{xy}=a_{yx}^*$ are outputs of a convolutional
network of quantities that no gauge transformation changes: the number $N_{x\alpha}$ of fermions of species $\alpha$ on
site $x$, summed over colors, and the traces of closed loops. The occupation of a single color is not among them.
The operator $N_{x\alpha}$ commutes with every gauge transformation, so the state is a sum over sectors of fixed $N$ of
projected covariant determinants, and Gauss's law holds exactly for U(1), SU(2) and SU(3).

The orbitals depend on what is measured, so Wick's theorem does not apply and the fermions are sampled together with
the links. This is the backflow of Luo and Clark (arXiv:1807.10770) with covariant orbitals. Chen, Luo, Hu and
Clark (arXiv:2212.06835) use backflow for the phase of a compact QED state in the basis of the electric field.

A determinant whose orbitals start at a fixed set of full sites is not translation invariant when fermions are added
to half filling. With `moving` the state is a superposition of determinants with other full sites $A$ for them,

$$
\det[W]_n\to\sum_A\varphi_A\det\big[W_{\mathrm{fixed}}\,|\,W_A\big]_n .
$$

All determinants share the columns of the fixed sites. After their elimination every term is a determinant of the size
of the moving columns.
"""

from collections.abc import Callable
from dataclasses import dataclass
from functools import cached_property
from itertools import combinations

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.gaussian.fock_slater import bits_to_indices
from gaussianx.gaussian.pfaffian import det_smooth
from gaussianx.vqs.conditional import Amplitude
from gaussianx.vqs.occupations import log_slater
from jax import Array

from .maps import check_network, convolve, real_parts
from .matter import GaugeMatter, GaugeState, color_columns, covariant_orbitals

__all__ = ["GaugeBackflow"]


def _log_superposition(fixed: Array, moving: Array, weights: Array, columns: np.ndarray) -> Array:
    r"""$\ln\sum_A\varphi_A\det[$ `fixed` $|$ `moving` $_A]$, where row $A$ of `columns` selects columns of `moving`."""
    size = fixed.shape[1]
    # The first rows of `fixed` can be singular, so a unitary Q moves its weight there. The result is the same for every
    # constant unitary Q, so the derivatives do not need those of Q.
    Q = jnp.linalg.qr(jax.lax.stop_gradient(fixed), mode="complete")[0]
    fixed, moving = Q.conj().T @ fixed, Q.conj().T @ moving
    top, bottom = fixed[:size], fixed[size:]
    # Every determinant vanishes if the columns of `fixed` are linearly dependent.
    vanishes = jnp.linalg.slogdet(top)[0] == 0
    top = jnp.where(vanishes, jnp.eye(size, dtype=top.dtype), top)
    rest = moving[size:] - bottom @ jnp.linalg.solve(top, moving[:size])
    # Determinants of small entries would underflow in single precision.
    scale = jax.lax.stop_gradient(jnp.max(jnp.abs(rest)))
    scale = jnp.where(scale > 0, scale, 1)
    # The derivatives of `jnp.linalg.det` are wrong for singular terms, next to which others can be large.
    terms = det_smooth(jnp.moveaxis((rest / scale)[:, columns], 1, 0))
    signs, logs = zip(*(jnp.linalg.slogdet(m) for m in (Q, top)), strict=True)
    total = jnp.where(vanishes, 0, signs[0] * signs[1] * (weights @ terms))
    return jnp.log(total) + sum(logs) + len(rest) * jnp.log(scale)


@dataclass(frozen=True)
class GaugeBackflow:
    """Backflow for the determinants of `matter`, from `layers` convolutions with `width` channels.

    `state(traced)` continues a state of `matter` and, without `moving`, starts equal to it. A configuration is a dictionary with the
    fields `links` and `on`; the occupations are ordered by species, then sites, then colors, as in
    `KogutSusskind.sampled`.

    `moving` are sites of the only species in `matter.occupied`. The state is then a superposition over all sets of
    `len(moving)` sites, taken from `moving` and the empty sites, with one free amplitude per set in `params["moving"]`,
    real and imaginary parts. The wavefunction is linear in them.
    The number of sets is a binomial coefficient, so this is meant for a few added baryons.
    """

    matter: GaugeMatter
    width: int = 16
    layers: int = 2
    kernel: int = 3
    links: str = "link"
    on: str = "fermion"
    moving: tuple[int, ...] = ()

    def __post_init__(self):
        check_network("GaugeBackflow", self.matter.lattice, self.kernel)
        if self.moving and (len(self.matter.occupied) != 1 or not set(self.moving) <= set(self.matter.occupied[0])):
            raise ValueError("`moving` needs a single species and sites that it occupies.")
        if self.moving and self.matter.lattice.group.colors == 1:
            raise ValueError("`moving` needs SU(N): for U(1) the full sites fix the static charges.")

    @cached_property
    def _starts(self) -> tuple[list[int], list[int], list[tuple[int, ...]]]:
        """The fixed sites, the sites where the moving fermions can start, and all sets of the latter."""
        fixed = [x for x in self.matter.occupied[0] if x not in self.moving]
        free = [x for x in range(self.matter.lattice.n_sites) if x not in fixed]
        return fixed, free, list(combinations(range(len(free)), len(self.moving)))

    @property
    def _outputs(self) -> int:
        """Per site and species: corrections of all coefficients and of the hops along two axes, real and imaginary."""
        return 2 * len(self.matter.occupied) * (self.matter.degree + 1 + 2)

    def init(self, key: Array) -> dict:
        """Random hidden layers and zero output, so that the corrections start at zero."""
        inputs = len(self.matter.occupied) + 1 + 3 * (1 + self.matter.lattice.group.complex_traces)
        sizes = [inputs, *[self.width] * self.layers]
        hidden = [
            {
                "kernel": jax.random.normal(k, (b, a, self.kernel, self.kernel)) / np.sqrt(a * self.kernel**2),
                "bias": jnp.zeros(b),
            }
            for k, a, b in zip(jax.random.split(key, self.layers), sizes[:-1], sizes[1:], strict=True)
        ]
        return {"hidden": hidden, "out": jnp.zeros((self._outputs, sizes[-1], self.kernel, self.kernel))}

    def corrections(self, params: dict, links: Array, n: Array) -> tuple[Array, Array]:
        r"""$\delta_m(x)$ of shape `(species, degree + 1, sites)` and $a_l$ of shape `(species, links)`."""
        lattice, species = self.matter.lattice, len(self.matter.occupied)
        number = n.reshape(species, lattice.n_sites, -1).sum(-1) * 2 / lattice.group.colors - 1
        traces = jnp.concatenate((lattice.plaquette_traces(links)[None], lattice.lines_through(links)))
        image = jnp.concatenate((number, lattice.signs[None], *real_parts(lattice, traces)), dtype=links.dtype)
        image = image.reshape(-1, *lattice.shape)
        for depth, layer in enumerate(params["hidden"]):
            new = jnp.tanh(convolve(layer["kernel"], image) + layer["bias"][:, None, None])
            image = image + new if depth else new
        real, imag = convolve(params["out"], image).reshape(2, species, -1, lattice.n_sites)
        out = real + 1j * imag
        return out[:, :-2], out[:, -2:].reshape(species, -1)

    def log_psi(self, params: dict, c: dict) -> Array:
        """Logarithm of the amplitude of links and occupations."""
        matter, lattice = self.matter, self.matter.lattice
        theta, n = c[self.links], c[self.on]
        links = matter.backflow(params["target"]["links"], lattice, theta)
        delta, amplitudes = self.corrections(params["network"], theta, n)

        def row(s, coefficients, starts):
            """Orbitals of one species that start at each of `starts`."""
            hop = lattice.hop(links, 1 + amplitudes[s])
            start = jnp.concatenate(starts, axis=1).astype(delta.dtype)
            columns = jnp.repeat(coefficients, np.array([D.shape[1] for D in starts]), axis=0)
            corrections = jnp.repeat(delta[s], lattice.group.colors, axis=1)
            return covariant_orbitals(columns.T[:, None] + corrections[..., None], hop, start)

        value = matter.log_loops(params["control"], theta)
        if self.moving:
            return value + self._log_moving(params, theta, links, n, row)
        first = 0
        size = lattice.n_sites * lattice.group.colors
        frames = matter.frames(params["target"], theta)
        for (coefficients, starts), F in zip(matter.determinants(params["target"]), frames, strict=True):
            species = len(coefficients)
            W = jnp.concatenate([row(first + s, g, starts) for s, g in enumerate(coefficients)])
            value += log_slater(W, n[first * size : (first + species) * size])
            value -= jnp.linalg.slogdet(F.conj().T @ F)[1] / 2
            first += species
        return value

    def _log_moving(self, params: dict, theta: Array, links: Array, n: Array, row: Callable) -> Array:
        r"""The superposition of determinants, divided by the root of the mean of $\det F_A^\dagger F_A$.

        This factor is gauge invariant and does not depend on $\varphi$, so that the state is linear in $\varphi$.
        """
        lattice, colors = self.matter.lattice, self.matter.lattice.group.colors
        fixed, free, sets = self._starts
        weights = params["moving"][0] + 1j * params["moving"][1]
        columns = color_columns(sets, colors)
        g = params["target"]["g"][:1]
        start = np.eye(lattice.n_sites * colors)[:, color_columns(fixed + free, colors)]
        size = colors * len(fixed)

        occupied = bits_to_indices(n, size + colors * len(self.moving))
        W = row(0, g, [start])[occupied]
        value = _log_superposition(W[:, :size], W[:, size:], weights, columns)

        F = covariant_orbitals(g[0], lattice.hop(links), jnp.asarray(start, W.dtype))
        gram = F.conj().T @ F
        top, side = gram[:size, :size], gram[:size, size:]
        rest = gram[size:, size:] - side.conj().T @ jnp.linalg.solve(top, side)
        norms = jnp.linalg.slogdet(rest[columns[:, :, None], columns[:, None]])[1]
        norm = jnp.linalg.slogdet(top)[1] + jax.nn.logsumexp(norms) - jnp.log(len(sets))
        return value - norm / 2

    def state(self, traced: GaugeState, key: Array | None = None) -> Amplitude:
        """The state `traced` of `matter` with sampled fermions and a network that is still zero.

        With `moving` the first amplitudes have random phases, and the state is not equal to `traced`.
        """
        if traced.matter != self.matter:
            raise ValueError("`traced` must be a state of `matter`.")
        key = jax.random.key(0) if key is None else key
        network = self.init(key)
        params = {"control": traced.control.params, "target": traced.params, "network": network}
        if self.moving:
            # Random phases, since a symmetric start would stay in its symmetry sector.
            phase = 2 * jnp.pi * jax.random.uniform(jax.random.fold_in(key, 100), len(self._starts[2]))
            params["moving"] = jnp.array([jnp.cos(phase), jnp.sin(phase)])
        return Amplitude(params, self.log_psi)
