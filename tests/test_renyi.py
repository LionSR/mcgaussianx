"""Flow of a density matrix on a space that can be enumerated."""

import jax
import jax.numpy as jnp
import numpy as np

from mcgaussianx import log_ratio, renyi_flow

jax.config.update("jax_enable_x64", True)

BETA, D, ANCILLAS = 0.7, 6, 6
H = np.random.default_rng(1).normal(size=(D, D))
H = jnp.asarray((H + H.T) / 2 * (abs(np.subtract.outer(range(D), range(D))) < 3))


def overlap(ket, bra, rows):
    """A density matrix stored as a table; a configuration is the number of the state."""
    i = rows.astype(int)
    return jnp.log(jnp.sum(ket[i[:, 0]] * bra[i[:, 1]], 1).astype(complex))


def connected(x):
    return jnp.arange(D, dtype=float)[:, None], H[x[0].astype(int)]


def free_energy(psi):
    rho = psi @ psi.T
    rho = rho / jnp.trace(rho)
    return jnp.sum(rho * H) + jnp.log(jnp.sum(rho**2)) / BETA


STATES = jnp.arange(D, dtype=float)[:, None]
PAIRS = jnp.stack([a.ravel() for a in jnp.meshgrid(STATES[:, 0], STATES[:, 0], indexing="ij")], 1)


def flow(psi, **options):
    """The flow with every configuration once, weighted by its probability."""
    rho = psi @ psi.T
    weights = jnp.diag(rho), rho.ravel() ** 2
    return renyi_flow(overlap, psi, connected, STATES, PAIRS, jax.random.key(0), beta=BETA, weights=weights, **options)


def test_gradient_and_fixed_point():
    psi = jnp.asarray(np.random.default_rng(0).normal(size=(D, ANCILLAS)))
    exact = jax.grad(free_energy)(psi)
    np.testing.assert_allclose(flow(psi, draws=None).gradient, exact, atol=1e-10)

    # Drawn states give the same gradient on average.
    error = [float(jnp.max(jnp.abs(flow(psi, draws=n).gradient - exact))) for n in (1, 4000)]
    assert error[1] < 0.05 * float(jnp.max(jnp.abs(exact))) < error[0]

    # The minimum is proportional to the positive part of mu - H with mu = E + 2/beta.
    levels, vectors = np.linalg.eigh(H)
    low, high = levels[0] - 2 / BETA, levels[-1]
    for _ in range(100):
        energy = (low + high) / 2
        weight = np.clip(energy + 2 / BETA - levels, 0, None)
        low, high = (energy, high) if weight.sum() == 0 or weight @ levels / weight.sum() > energy else (low, energy)
    best = jnp.asarray(vectors * np.sqrt(weight))
    assert flow(best, draws=None).speed < 1e-6
    for _ in range(300):
        step = flow(psi, draws=None)
        psi = psi + min(0.1, 0.2 / float(step.speed)) * step.velocity
    assert 0 <= free_energy(psi) - free_energy(best) < 1e-3


def test_log_ratio():
    rng = np.random.default_rng(2)
    p, q = rng.random((2, 20)) + 0.1
    x = rng.choice(20, (400, 20), p=p / p.sum())
    y = rng.choice(20, (400, 20), p=q / q.sum())
    result = log_ratio(np.log(q / p)[x], np.log(p / q)[y])
    assert result.error < 0.02
    assert abs(result.mean - np.log(q.sum() / p.sum())) < 4 * result.error
