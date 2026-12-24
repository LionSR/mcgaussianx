r"""Gauge-equivariant maps of the links, $U\to U'(U)$.

A map is equivariant if $U'$ transforms like $U$: $U_{xy}\to V_xU_{xy}V_y^\dagger$ gives $U'_{xy}\to V_xU'_{xy}V_y^\dagger$.
Such maps are the layers of the networks that sample lattice actions (arXiv:2003.06413, 2012.12901, 2103.11965).
In a wavefunction they serve two ends. The loops of $U'$ are invariant, and the hopping matrix $h(U')$ is as
covariant as $h(U)$, so both parts of `GaugeMatter` accept them and Gauss's law stays exact. The electric energy
needs two derivatives in every link, so a map must be smooth.
"""

from dataclasses import dataclass
from typing import Any, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .lattice import GaugeLattice

__all__ = ["Identity", "LinkMap", "Smearing"]


class LinkMap(Protocol):
    """A map with its parameters kept outside. Objects must be hashable, since states hold them as static data."""

    def init(self, key: Array, lattice: GaugeLattice) -> Any:
        """First parameters, for which the map should be the identity."""

    def __call__(self, params: Any, lattice: GaugeLattice, links: Array) -> Array:
        """The new links, of the same shape."""


@dataclass(frozen=True)
class Identity:
    """No map."""

    def init(self, key: Array, lattice: GaugeLattice) -> dict:
        """No parameters."""
        return {}

    def __call__(self, params: dict, lattice: GaugeLattice, links: Array) -> Array:
        """The links themselves."""
        return links


def check_network(name: str, lattice: GaugeLattice, kernel: int) -> None:
    """Refuse a lattice on which a convolution with a square `kernel` is not defined."""
    if not lattice.periodic:
        raise ValueError(f"{name} needs a periodic lattice.")
    if kernel % 2 == 0 or kernel // 2 > min(lattice.shape):
        raise ValueError("The kernel must have odd size and fit on the lattice.")


def real_parts(lattice: GaugeLattice, traces: Array) -> tuple[Array, ...]:
    """The parts of the traces of loops that do not vanish for the group of `lattice`."""
    return (traces.real, traces.imag) if lattice.group.complex_traces else (traces,)


def convolve(kernel: Array, image: Array) -> Array:
    """Periodic convolution of `image[channel, x, y]`."""
    pad = kernel.shape[-1] // 2
    if image.dtype == jnp.float32:
        # The derivatives of a batched convolution take ten times longer on a GPU than those of a matrix product.
        sites = np.pad(np.arange(image[0].size).reshape(image.shape[1:]), pad, mode="wrap")
        windows = np.lib.stride_tricks.sliding_window_view(sites, kernel.shape[2:])
        near = windows.reshape(image[0].size, -1).T
        inputs = image.reshape(len(image), -1)[:, near].reshape(-1, image[0].size)
        return (kernel.reshape(len(kernel), -1) @ inputs).reshape(-1, *image.shape[1:])
    image = jnp.pad(image, ((0, 0), (pad, pad), (pad, pad)), mode="wrap")
    return jax.lax.conv_general_dilated(image[None], kernel, (1, 1), "VALID")[0]


@dataclass(frozen=True)
class Smearing:
    r"""Layers $U'_l=\exp\big(\sum_{p\ni l}c_{lp}\,\mathcal A(U_p)\big)U_l$ on a periodic lattice, with $c$ from a network.

    $U_p$ is a plaquette that starts and ends where the link does and $\mathcal A$ its antihermitian traceless part.
    This is stout smearing if $c$ is a constant. Here $c_{lp}$ is a convolutional network of the traces of all
    plaquettes, with `width` hidden channels and square kernels of odd size `kernel`, and commutes with translations.
    The exponential is replaced by `group.element`, which has the same symmetry.
    """

    layers: int = 1
    width: int = 8
    kernel: int = 3

    def init(self, key: Array, lattice: GaugeLattice) -> list[dict]:
        """Random hidden layers and zero output, so that the map starts as the identity."""
        check_network("Smearing", lattice, self.kernel)
        inputs = 1 + lattice.group.complex_traces
        shape = (self.width, inputs, self.kernel, self.kernel)
        scale = 1 / np.sqrt(inputs * self.kernel**2)
        return [
            {
                "hidden": scale * jax.random.normal(k, shape),
                "bias": jnp.zeros(self.width),
                "out": jnp.zeros((4, self.width, self.kernel, self.kernel)),
                "constant": jnp.zeros(4),
            }
            for k in jax.random.split(key, self.layers)
        ]

    def __call__(self, params: list[dict], lattice: GaugeLattice, links: Array) -> Array:
        """The smeared links."""
        for layer in params:
            links = self._layer(layer, lattice, links)
        return links

    def _layer(self, params: dict, lattice: GaugeLattice, links: Array) -> Array:
        G, shape = lattice.group, lattice.shape
        loops = lattice.loops(links)
        traces = G.trace(loops)
        hidden = convolve(params["hidden"], jnp.stack(real_parts(lattice, traces)).reshape(-1, *shape))
        hidden = jnp.tanh(hidden + params["bias"][:, None, None])
        c = convolve(params["out"], hidden) + params["constant"][:, None, None]

        grid = links.reshape(2, *shape, *G.link_shape)
        P = loops.reshape(*shape, *G.link_shape)
        conjugate = lambda a, b: G.multiply(G.multiply(G.inverse(a), b), a)
        # P(x) = U_0(x) U_1(x+0) U_0(x+1)^-1 U_1(x)^-1 starts at x. The plaquette on the other side of the
        # link (x, axis) belongs to y = x - (other axis) and is carried from y to x along the link between them.
        new = []
        for axis in (0, 1):
            other = 1 - axis
            behind = jnp.roll(conjugate(grid[other], P), 1, axis=other)
            v = c[2 * axis][..., None] * G.algebra(P) + c[2 * axis + 1][..., None] * G.algebra(behind)
            new.append(G.multiply(G.element(v), grid[axis]))
        return jnp.stack(new).reshape(links.shape)
