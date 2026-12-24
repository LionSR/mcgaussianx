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
projected covariant determinants, and Gauss's law holds exactly for U(1) and SU(2).

The orbitals depend on what is measured, so Wick's theorem does not apply and the fermions are sampled together with
the links. This is the backflow of Luo and Clark (arXiv:1807.10770) with covariant orbitals. Chen, Luo, Hu and
Clark (arXiv:2212.06835) use backflow for the phase of a compact QED state in the basis of the electric field.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.vqs.conditional import Amplitude
from gaussianx.vqs.occupations import log_slater
from jax import Array

from .maps import check_network, convolve, real_parts
from .matter import GaugeMatter, GaugeState, chebyshev

__all__ = ["GaugeBackflow"]


@dataclass(frozen=True)
class GaugeBackflow:
    """Backflow for the determinants of `matter`, from `layers` convolutions with `width` channels.

    `state(traced)` continues a state of `matter` and starts equal to it. A configuration is a dictionary with the
    fields `links` and `on`; the occupations are ordered by species, then sites, then colors, as in
    `KogutSusskind.sampled`.
    """

    matter: GaugeMatter
    width: int = 16
    layers: int = 2
    kernel: int = 3
    links: str = "link"
    on: str = "fermion"

    def __post_init__(self):
        check_network("GaugeBackflow", self.matter.lattice, self.kernel)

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
        image = jnp.concatenate((number, lattice.signs[None], *real_parts(lattice, traces))).reshape(-1, *lattice.shape)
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
            T = chebyshev(hop, start, matter.degree + 1, lambda v: v.reshape(lattice.n_sites, -1, v.shape[-1]))
            columns = jnp.repeat(coefficients, np.array([D.shape[1] for D in starts]), axis=0)
            weights = columns.T[:, None] + delta[s, ..., None]
            return jnp.einsum("mxn,mxan->xan", weights, T).reshape(start.shape)

        value = matter.log_loops(params["control"], theta)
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

    def state(self, traced: GaugeState, key: Array | None = None) -> Amplitude:
        """The state `traced` of `matter` with sampled fermions and a network that is still zero."""
        if traced.matter != self.matter:
            raise ValueError("`traced` must be a state of `matter`.")
        network = self.init(jax.random.key(0) if key is None else key)
        params = {"control": traced.control.params, "target": traced.params, "network": network}
        return Amplitude(params, self.log_psi)
