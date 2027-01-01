"""Fermions coupled to classical fields, against sums over all fields and direct diagonalization."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mcgaussianx as mc
from mcgaussianx.lowrank import contour


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def ring(n):
    return -(jnp.roll(jnp.eye(n), 1, 0) + jnp.roll(jnp.eye(n), -1, 0))


def falicov_kimball(beta=2.0, U=3.0, n=6):
    h = lambda U, x: ring(n) + jnp.diag(U * x)
    V = lambda U, x: -U / 2 * jnp.sum(x)
    return mc.ClassicalField(jnp.asarray(beta), jnp.asarray(U / 2), jnp.asarray(U), h, V)


@pytest.mark.parametrize("beta", [0.3, 6.0, 60.0])
def test_contour_reaches_its_tolerance(beta):
    z, w, *_ = contour(beta, 5.0, 1e-8)
    rng = np.random.default_rng(1)
    h = rng.normal(size=(12, 12)) + 1j * rng.normal(size=(12, 12))
    h = (h + h.conj().T) / 8
    new = h.copy()
    new[2:4, 2:4] += [[0.4, 0.9j], [-0.9j, -0.7]]
    free = lambda m: np.sum(np.logaddexp(0, -beta * np.linalg.eigvalsh(m)))
    G = np.linalg.inv(np.asarray(z)[:, None, None] * np.eye(12) - h)[:, 2:4, 2:4]
    ratio = np.linalg.det(np.eye(2) - G @ (new - h)[2:4, 2:4])
    assert abs(np.sum(np.asarray(w) * np.log(ratio)).imag - (free(new) - free(h))) < 1e-7


def exact_average(state, observable, fields):
    p = jax.nn.softmax(jax.vmap(state.log_probability)(fields))
    return p @ jax.vmap(observable)(fields)


@pytest.mark.parametrize("local", [False, True])
def test_falicov_kimball_ring_against_all_ion_configurations(local):
    state = falicov_kimball()
    fields = jnp.asarray(list(itertools.product((0.0, 1.0), repeat=6)))
    block = mc.Block(mc.flip((0, 1)), repeat=6)
    if local:
        state = state.with_contour(6.0)
        block = mc.LocalSweep(mc.flip((0, 1)), np.arange(6)[:, None], delay=(4, 2), repeat=2)
    sampler = mc.Metropolis([block])
    chains = sampler.init(jax.random.key(0), state, jnp.tile(fields[21], (64, 1)))
    chains = sampler.warmup(state, chains, 50)
    chains, energy = sampler.run(state, chains, 500, observe=lambda s, x: s.energy(x))
    result = mc.estimate(energy)
    assert chains.drift < 1e-6
    assert result.error < 0.02 and result.rhat < 1.02
    assert abs(result.mean - exact_average(state, state.energy, fields)) < 4 * result.error


def links_to_matrix(params, x):
    """A 2 x 3 ladder with a phase on each of its seven links."""
    pairs = np.array([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)])
    h = jnp.zeros((6, 6), complex).at[pairs[:, 0], pairs[:, 1]].set(-jnp.exp(1j * x))
    return h + h.conj().T


def moments_to_matrix(J, x):
    """Three local moments coupled to the spin of electrons on an open chain."""
    paulis = jnp.array([[[0, 1], [1, 0]], [[0, -1j], [1j, 0]], [[1, 0], [0, -1]]])
    hop = -(jnp.eye(3, k=1) + jnp.eye(3, k=-1))
    onsite = -J * jnp.einsum("ia,abc->ibc", x, paulis)
    return jnp.kron(hop, jnp.eye(2)) + jax.scipy.linalg.block_diag(*onsite)


@pytest.mark.parametrize("kind", ["links", "moments"])
def test_low_rank_and_direct_updates_agree_for_continuous_fields(kind):
    """The accumulated weight stays exact, and both kinds of updates give the same energy."""
    if kind == "links":
        hopping, params, start = links_to_matrix, None, jnp.zeros(7)
        sites, move = (
            np.array([(0, 1), (1, 2), (3, 4), (4, 5), (0, 3), (1, 4), (2, 5)]),
            mc.translate(1.5, period=2 * np.pi, single=True),
        )
    else:
        hopping, params, start = moments_to_matrix, jnp.asarray(2.0), jnp.tile(jnp.array([0.0, 0, 1]), (3, 1))
        sites, move = np.arange(6).reshape(3, 2), mc.sphere(1.0)
    state = mc.ClassicalField(jnp.asarray(3.0), jnp.asarray(0.2), params, hopping).with_contour(6.0)
    results = []
    for block in (mc.Block(move, repeat=len(start)), mc.LocalSweep(move, sites, delay=(3,))):
        sampler = mc.Metropolis([block])
        chains = sampler.init(jax.random.key(1), state, jnp.tile(start, (128,) + (1,) * start.ndim))
        chains = sampler.warmup(state, chains, 60)
        chains, energy = sampler.run(state, chains, 250, observe=lambda s, x: s.energy(x))
        assert chains.drift < 1e-6
        results.append(mc.estimate(energy))
    a, b = results
    assert abs(a.mean - b.mean) < 4 * np.hypot(a.error, b.error)
    assert max(a.rhat, b.rhat) < 1.03


def test_wrong_sites_are_refused():
    state = falicov_kimball().with_contour(6.0)
    sampler = mc.Metropolis([mc.LocalSweep(mc.flip((0, 1)), (np.arange(6)[:, None] + 1) % 6)])
    with pytest.raises(ValueError, match="outside sites"):
        sampler.init(jax.random.key(0), state, jnp.zeros((4, 6)))


def test_moments_are_wick_contractions():
    """The energy from the one-body matrix equals the one from the levels."""
    state, x = falicov_kimball(), jnp.array([1.0, 0, 0, 1, 1, 0])
    G = state.moments(x)["G"]
    h = state.hopping(state.params, x)
    np.testing.assert_allclose(jnp.sum(h * G) + state.potential(state.params, x), state.energy(x), atol=1e-12)
    np.testing.assert_allclose(jnp.trace(G), state.number(x), atol=1e-12)
