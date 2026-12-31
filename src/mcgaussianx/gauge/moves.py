"""Moves of links for any gauge group."""

import jax
import jax.numpy as jnp
import numpy as np

from ..moves import Move, reflect, shift, sphere, translate
from .groups import SU2, SU3, U1
from .lattice import GaugeLattice

__all__ = ["link_moves", "rotate", "twist"]


def link_moves(lattice: GaugeLattice) -> list[Move]:
    """A local move of one link and, on a periodic lattice, one that multiplies closed lines by elements of the center.

    A U(1) theory also needs jumps between sectors of the total flux, `mcgaussianx.shift(lattice.flux_quanta, ...)`,
    which exist here only in two dimensions.
    """
    period = 2 * np.pi
    local, center = {
        U1: (translate(period=period, single=True), lambda: shift(lattice.cuts, 1.0, period=period)),
        SU2: (sphere(0.5), lambda: reflect(lattice.cuts)),
        SU3: (rotate(SU3()), lambda: twist(lattice)),
    }[type(lattice.group)]
    return [local, center()] if lattice.periodic else [local]


def rotate(group: SU3, scale: float = 0.5) -> Move:
    """Multiply one random link by a random element near the identity.

    The element and its inverse are equally likely, so the proposal is symmetric for the Haar measure.
    U(1) and SU(2) have the cheaper `mcgaussianx.translate` and `mcgaussianx.sphere`.
    """

    def propose(key, x, scale, log_density):
        choice, noise = jax.random.split(key)
        rows = x.reshape(-1, *group.link_shape)
        i = jax.random.randint(choice, (), 0, len(rows))
        step = group.element(scale * jax.random.normal(noise, (group.dimension,), x.dtype))
        return rows.at[i].set(group.unitary(group.multiply(rows[i], step))).reshape(x.shape), 0.0

    return Move(propose, scale, 0.44, 100.0)


def twist(lattice: GaugeLattice) -> Move:
    r"""Multiply all links of each of `lattice.cuts` by $e^{2\pi ik/3}$ with a random $k$, for SU(3).

    No plaquette changes, but the closed lines around the torus do, which local moves do not connect.
    """
    cuts = lattice.cuts

    def propose(key, x, scale, log_density):
        k = jax.random.randint(key, (len(cuts),), 0, 3)
        angle = 2 * np.pi / 3 * (k @ jnp.asarray(cuts, x.dtype))[:, None, None]
        cos, sin = jnp.cos(angle), jnp.sin(angle)
        real, imag = x[..., 0], x[..., 1]
        return jnp.stack((cos * real - sin * imag, sin * real + cos * imag), axis=-1), 0.0

    return Move(propose)
