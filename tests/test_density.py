"""Purity of a density matrix from samples of its diagonal, against the trace."""

import jax
import jax.numpy as jnp
import numpy as np

import mcgaussianx as mc


def test_purity_of_a_complex_density_matrix():
    with jax.enable_x64():
        rng = np.random.default_rng(0)
        a = rng.normal(size=(16, 3)) + 1j * rng.normal(size=(16, 3))
        rho = a @ a.conj().T
        bits = 2 ** np.arange(4)
        log = jnp.log(jnp.asarray(rho))
        log_density = lambda z: log[(z[:, :4] @ bits).astype(int), (z[:, 4:] @ bits).astype(int)]

        # Every configuration is stored twice: the error must not count the copies as independent.
        p = np.diag(rho).real / np.trace(rho).real
        k = rng.choice(16, size=(400, 1), p=p).repeat(2, axis=1)
        x = jnp.asarray((k[..., None] // bits) % 2, float)
        exact = np.trace(rho @ rho).real / np.trace(rho).real ** 2
        sampled, single = mc.purity(log_density, x), mc.purity(log_density, x[:, :1])
        np.testing.assert_allclose(sampled[:2], single[:2], rtol=1e-12)
        assert sampled.error < 0.03 * exact
        assert abs(sampled.mean - exact) < 4 * sampled.error
