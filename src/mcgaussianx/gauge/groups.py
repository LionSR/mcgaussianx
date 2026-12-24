"""Gauge groups, with the operations on links that the rest of the package needs."""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["SU2", "SU3", "U1"]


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

    def center(self, signs: Array) -> Array:
        """The links 1 and -1, given by their `signs`."""
        return jnp.where(signs < 0, jnp.pi, 0.0)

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

    def center(self, signs: Array) -> Array:
        """The links 1 and -1, given by their `signs`."""
        return jnp.multiply.outer(signs, jnp.array([1.0, 0.0, 0.0, 0.0]))

    def element(self, v: Array) -> Array:
        r"""$(1+iv\cdot\sigma)/\sqrt{1+v^2}$, which is smooth at $v=0$ and commutes with rotations of $v$."""
        return jnp.concatenate((jnp.ones_like(v[..., :1]), v), axis=-1) / jnp.sqrt(1 + jnp.sum(v**2, -1, keepdims=True))

    def random(self, key: Array, shape: tuple) -> Array:
        """Links distributed by the Haar measure."""
        q = jax.random.normal(key, (*shape, 4))
        return q / jnp.linalg.norm(q, axis=-1, keepdims=True)


def _gell_mann() -> np.ndarray:
    r"""The matrices $\lambda_a$, with $\mathrm{tr}\lambda_a\lambda_b=2\delta_{ab}$."""
    matrices = np.zeros((8, 3, 3), complex)
    for k, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
        matrices[2 * k, [i, j], [j, i]] = 1
        matrices[2 * k + 1, [i, j], [j, i]] = -1j, 1j
    matrices[6] = np.diag([1, -1, 0])
    matrices[7] = np.diag([1, 1, -2]) / np.sqrt(3)
    return matrices


_GELL_MANN = _gell_mann()


@dataclass(frozen=True)
class SU3:
    r"""Links are 3x3 matrices, stored as real arrays with the real and imaginary parts along the last axis.

    `mcgaussianx.gauge.rotate` moves them. The center has no element -1, so the signs of staggered fermions cannot be
    absorbed into the links: use `GaugeLattice(staggered=True)`.
    """

    colors = 3
    dimension = 8
    link_shape = (3, 3, 2)
    complex_traces = True
    pair_casimir = 10 / 3
    r"""Largest $E^2$ on a link that carries two fundamental loops, here of the sextet."""

    def matrix(self, links: Array) -> Array:
        """The links as complex matrices."""
        return links[..., 0] + 1j * links[..., 1]

    def _store(self, matrix: Array) -> Array:
        return jnp.stack((matrix.real, matrix.imag), axis=-1)

    def _hermitian(self, v: Array) -> Array:
        r"""$\sum_av_a\lambda_a$."""
        return jnp.tensordot(v, jnp.asarray(_GELL_MANN, jnp.result_type(v, 1j)), 1)

    def displace(self, links: Array, s: Array) -> Array:
        r"""$Ue^{is\cdot\lambda/2}$ to second order in `s`, as the electric energy needs."""
        U, H = self.matrix(links), self._hermitian(s / 2)
        first = 1j * U @ H
        return self._store(U + first + 1j * first @ H / 2)

    def multiply(self, a: Array, b: Array) -> Array:
        """The product of two links."""
        return self._store(self.matrix(a) @ self.matrix(b))

    def inverse(self, links: Array) -> Array:
        """The links traversed backwards."""
        return self._store(self.matrix(links).conj().mT)

    def trace(self, links: Array) -> Array:
        """Trace divided by the number of colors."""
        return jnp.trace(self.matrix(links), axis1=-2, axis2=-1) / 3

    def algebra(self, links: Array) -> Array:
        r"""The coefficients $v$ of the antihermitian traceless part $iv\cdot\lambda$."""
        U = self.matrix(links)
        return jnp.einsum("...ij,aji->...a", U, jnp.asarray(_GELL_MANN, U.dtype)).imag / 2

    def center(self, signs: Array) -> Array:
        """The links 1, given by `signs` that must all be positive."""
        if np.any(np.asarray(signs) < 0):
            raise ValueError("The center of SU(3) has no element -1.")
        return self._store(jnp.broadcast_to(jnp.eye(3, dtype=complex), (*np.shape(signs), 3, 3)))

    def element(self, v: Array) -> Array:
        r"""$(1+iV/2)(1-iV/2)^{-1}$ with $V=v\cdot\lambda$, divided by the cube root of its determinant.

        It equals $1+iV$ to first order, commutes with rotations of $v$, and $-v$ gives the inverse. The phase of
        $\det(1+iV/2)$ stays below $\pi/2$ since $V$ has no trace, so the root is smooth.
        """
        a = jnp.eye(3, dtype=v.dtype) + 0.5j * self._hermitian(v)
        rows = [a[..., k, :] for k in range(3)]
        cofactors = jnp.stack([jnp.cross(rows[k - 2], rows[k - 1]) for k in range(3)], axis=-2)
        det = jnp.sum(rows[0] * cofactors[..., 0, :], axis=-1)[..., None, None]
        # The inverse of 1 - iV/2 is the adjoint of that of 1 + iV/2, whose transpose is `cofactors` / det.
        return self._store(a @ cofactors.conj() / det.conj() * jnp.exp(-2j / 3 * jnp.angle(det)))

    def unitary(self, links: Array) -> Array:
        """The links without rounding errors, by orthogonalization of the rows."""
        U = self.matrix(links)
        a = U[..., 0, :] / jnp.linalg.norm(U[..., 0, :], axis=-1, keepdims=True)
        b = U[..., 1, :] - jnp.sum(a.conj() * U[..., 1, :], axis=-1, keepdims=True) * a
        b = b / jnp.linalg.norm(b, axis=-1, keepdims=True)
        return self._store(jnp.stack((a, b, jnp.cross(a, b).conj()), axis=-2))

    def random(self, key: Array, shape: tuple) -> Array:
        """Links distributed by the Haar measure."""
        return self.unitary(jax.random.normal(key, (*shape, *self.link_shape)))
