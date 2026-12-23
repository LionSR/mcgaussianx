"""Gauge groups, with the operations on links that the rest of the package needs."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array

__all__ = ["SU2", "U1"]


@dataclass(frozen=True)
class U1:
    """Links are angles, and `mcgaussianx.translate(period=2 * jnp.pi)` moves them."""

    colors = 1
    dimension = 1
    link_shape = ()
    complex_traces = True
    pair_casimir = 4
    r"""Largest $E^2$ on a link that carries two fundamental loops, here of charge 2."""

    def matrix(self, links: Array) -> Array:
        """The phases as matrices of size 1."""
        return jnp.exp(1j * links)[..., None, None]

    def displace(self, links: Array, s: Array) -> Array:
        """Add `s[..., 0]` to the angles."""
        return links + s[..., 0]

    def multiply(self, a: Array, b: Array) -> Array:
        """The product of two links."""
        return a + b

    def inverse(self, links: Array) -> Array:
        """The links traversed backwards."""
        return -links

    def trace(self, links: Array) -> Array:
        """Trace divided by the number of colors."""
        return jnp.exp(1j * links)

    def algebra(self, links: Array) -> Array:
        r"""The antihermitian traceless part, here $\sin\theta$, with one trailing axis of size `dimension`."""
        return jnp.sin(links)[..., None]

    def element(self, v: Array) -> Array:
        """A smooth map from the algebra to the group that commutes with rotations, here the identity."""
        return v[..., 0]

    def random(self, key: Array, shape: tuple) -> Array:
        """Uniform angles."""
        return jax.random.uniform(key, shape, maxval=2 * jnp.pi)


@dataclass(frozen=True)
class SU2:
    r"""Links are unit quaternions $q$ with $U=q_0+iq\cdot\sigma$, and `mcgaussianx.sphere` moves them."""

    colors = 2
    dimension = 3
    link_shape = (4,)
    complex_traces = False
    pair_casimir = 2
    r"""Largest $E^2$ on a link that carries two fundamental loops, here of spin 1."""

    def matrix(self, links: Array) -> Array:
        """The links as 2x2 matrices."""
        a, b, c, d = jnp.moveaxis(links, -1, 0)
        return jnp.stack((a + 1j * d, c + 1j * b, -c + 1j * b, a - 1j * d), axis=-1).reshape(*a.shape, 2, 2)

    def displace(self, links: Array, s: Array) -> Array:
        r"""$Ue^{is\cdot\sigma/2}$ to second order in `s`, as the electric energy needs."""
        q, v, half = links[..., :1], links[..., 1:], s / 2
        # (q + i v.sigma)(1 + i h.sigma) = q - v.h + i(q h + v - v x h).sigma
        scalar = q - jnp.sum(v * half, axis=-1, keepdims=True)
        first = jnp.concatenate((scalar, v + q * half - jnp.cross(v, half)), axis=-1)
        return first - links * jnp.sum(half**2, axis=-1, keepdims=True) / 2

    def multiply(self, a: Array, b: Array) -> Array:
        """The product of two links."""
        p, v, q, w = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
        # (p + i v.sigma)(q + i w.sigma) = p q - v.w + i(p w + q v - v x w).sigma
        return jnp.concatenate((p * q - jnp.sum(v * w, -1, keepdims=True), p * w + q * v - jnp.cross(v, w)), axis=-1)

    def inverse(self, links: Array) -> Array:
        """The links traversed backwards."""
        return links * jnp.array([1, -1, -1, -1], links.dtype)

    def trace(self, links: Array) -> Array:
        """Trace divided by the number of colors, a real number."""
        return links[..., 0]

    def algebra(self, links: Array) -> Array:
        r"""The antihermitian traceless part $v$ of $q_0+iv\cdot\sigma$."""
        return links[..., 1:]

    def element(self, v: Array) -> Array:
        r"""$(1+iv\cdot\sigma)/\sqrt{1+v^2}$, which is smooth at $v=0$ and commutes with rotations of $v$."""
        return jnp.concatenate((jnp.ones_like(v[..., :1]), v), axis=-1) / jnp.sqrt(1 + jnp.sum(v**2, -1, keepdims=True))

    def random(self, key: Array, shape: tuple) -> Array:
        """Links distributed by the Haar measure."""
        q = jax.random.normal(key, (*shape, 4))
        return q / jnp.linalg.norm(q, axis=-1, keepdims=True)
