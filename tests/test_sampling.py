"""Moves, mixed configurations and statistics, against integrals and known chains."""

import dataclasses

import gaussianx.vqs.conditional as cd
import jax
import jax.numpy as jnp
import numpy as np
import pytest

import mcgaussianx as mc


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


class Target:
    """A density given by a function, without parameters."""

    def __init__(self, log_probability):
        self.log_probability = log_probability


jax.tree_util.register_pytree_node(Target, lambda t: ((), t.log_probability), lambda f, _: Target(f))


def run(blocks, target, x0, observe, chains=256, sweeps=400):
    sampler = mc.Metropolis(blocks)
    start = jax.tree.map(lambda v: jnp.broadcast_to(v, (chains, *v.shape)), x0)
    state = sampler.warmup(target, sampler.init(jax.random.key(0), target, start), 200)
    state, values = sampler.run(target, state, sweeps, observe=lambda _, x: observe(x))
    assert state.drift < 1e-9
    return state, mc.estimate(values)


def test_spins_occupations_coordinates_and_angles_in_one_chain():
    """Every field is coupled to the next; the exact mean comes from sums and quadrature."""

    def log_p(x):
        s, n, q, a = x["spin"], x["ion"], x["phonon"], x["angle"]
        return 0.4 * s[0] * s[1] + 0.8 * s[0] * q[0] - q[0] ** 2 + q[0] * n[1] + 0.9 * n[0] * jnp.cos(a[0]) - 0.3 * s[1]

    x0 = {"spin": jnp.array([1, 1]), "ion": jnp.array([1, 0, 0]), "phonon": jnp.zeros(1), "angle": jnp.zeros(1)}
    blocks = [
        mc.Block(mc.flip(), "spin", 2),
        mc.Block(mc.exchange(np.array([(0, 1), (1, 2)])), "ion", 2),
        mc.Block(mc.translate(1.0), "phonon"),
        mc.Block(mc.translate(1.0, period=2 * np.pi), "angle"),
    ]
    observe = lambda x: x["spin"][0] * x["phonon"][0] + x["ion"][0] * jnp.cos(x["angle"][0])
    state, result = run(blocks, Target(log_p), x0, observe, sweeps=1500)

    q, a = np.linspace(-7, 7, 141), 2 * np.pi * np.arange(32) / 32
    weight = value = 0.0
    for s in np.ndindex(2, 2):
        s = 2 * np.array(s) - 1
        for occupied in range(3):
            x = {"spin": s, "ion": np.eye(3)[occupied], "phonon": q[None, :, None], "angle": a[None, None]}
            p = np.exp(np.asarray(log_p(x)))
            weight, value = weight + p.sum(), value + (p * np.asarray(observe(x))).sum()
    assert result.rhat < 1.01 and result.error < 0.01
    assert abs(result.mean - value / weight) < 4 * result.error
    assert state.x["ion"].dtype == x0["ion"].dtype  # integers stay integers
    np.testing.assert_array_equal(state.x["ion"].sum(1), 1)


@pytest.mark.parametrize("dimension", [3, 4])
def test_unit_vectors_in_a_field(dimension):
    r"""The mean of $u_0$ under $e^{\kappa u_0}$ on $S^2$ (spins) and on $S^3$ (SU(2) links)."""
    kappa = 1.7
    field = lambda x: kappa * jnp.sum(x[:, 0])
    x0 = jnp.eye(dimension)[:2]
    state, result = run([mc.Block(mc.sphere(1.0), repeat=2)], Target(field), x0, lambda x: x[0, 0])
    u = np.linspace(-1, 1, 20001)
    p = np.exp(kappa * u) * (1 - u**2) ** ((dimension - 3) / 2)
    assert abs(result.mean - np.sum(u * p) / np.sum(p)) < 4 * result.error
    np.testing.assert_allclose(jnp.linalg.norm(state.x, axis=-1), 1, atol=1e-12)


def test_hamiltonian_moves_reach_their_target_acceptance():
    precision = jnp.array([[2.0, 0.8, 0], [0.8, 1.0, 0.3], [0, 0.3, 1.5]])
    move = mc.hamiltonian(0.05, steps=8)
    log_p = lambda x: -x @ precision @ x / 2
    state, result = run([mc.Block(move)], Target(log_p), jnp.zeros(3), lambda x: x[0] * x[1])
    assert abs(state.acceptance[0] - move.target) < 0.07
    assert abs(result.mean - jnp.linalg.inv(precision)[0, 1]) < 4 * result.error


def test_reference_proposals_and_direct_samples():
    """Occupations of a thermal register: chains whose proposals come from another register, and direct samples."""
    h = np.random.default_rng(0).normal(size=(4, 4))
    state = cd.FermiGibbs(jnp.asarray(h + h.T))
    density = lambda s, x: x[0] * 1.0
    levels, modes = np.linalg.eigh(h + h.T)
    exact = np.sum(modes[0] ** 2 / (1 + np.exp(levels)))

    class Register(Target):
        def __init__(self):
            super().__init__(lambda x: state.log_kernel(x, x).real)

    other = cd.FermiGibbs(jnp.asarray(h + h.T) / 2)
    move = mc.independent(other.sample, lambda x: other.log_kernel(x, x).real)
    target = Target(lambda x: state.log_kernel(x, x).real)
    _, result = run([mc.Block(move, repeat=2)], target, jnp.array([1, 0, 0, 0]), lambda x: x[0] * 1.0)
    assert abs(result.mean - exact) < 4 * result.error
    sampler = mc.Independent(256)
    _, values = sampler.run(state, sampler.init(jax.random.key(1), state), 64, observe=density)
    result = mc.estimate(values)
    assert abs(result.mean - exact) < 4 * result.error and result.tau < 1.1


def test_impossible_starts_are_refused():
    target = Target(lambda x: jnp.where(x[0] > 0, 0.0, -jnp.inf))
    with pytest.raises(ValueError, match="nonzero probability"):
        mc.Metropolis([mc.Block(mc.flip())]).init(jax.random.key(0), target, -jnp.ones((2, 1)))


def test_estimates_of_correlated_series():
    """An autoregressive process with coefficient a has tau = (1 + a) / (1 - a)."""
    rng, a = np.random.default_rng(2), 0.8
    x = np.zeros((16, 20000))
    x[:, 0] = rng.normal(size=16) / np.sqrt(1 - a**2)
    for t in range(1, x.shape[1]):
        x[:, t] = a * x[:, t - 1] + rng.normal(size=16)
    e = mc.estimate(x)
    assert e.tau == pytest.approx(9, rel=0.1)
    assert e.error == pytest.approx(np.sqrt(9 / x.size / (1 - a**2)), rel=0.1)
    # The variance as a nonlinear function of two means, with the error of an AR(1) process.
    v = mc.jackknife(lambda m, s: s - m**2, x, x**2)
    assert v.mean == pytest.approx(1 / (1 - a**2), abs=4 * v.error)
    exact = np.sqrt(2 / (1 - a**2) ** 2 * (1 + a**2) / (1 - a**2) / x.size)
    assert v.error == pytest.approx(exact, rel=0.5)


@pytest.mark.parametrize(
    ("mean", "error", "text"),
    [
        (-11.8684, 0.0041, "-11.8684(41)"),
        (0.12345, 0.0123, "0.123(12)"),
        (250.0, 12.0, "250(12)"),
        (3.14159, 1.5, "3.1(1.5)"),
    ],
)
def test_short_form_of_an_estimate(mean, error, text):
    assert str(mc.Estimate(mean, error)) == text


def test_flips_are_ergodic_when_every_proposal_is_accepted():
    """Without interaction a fixed order of flips would alternate between two configurations."""
    K = -(jnp.eye(6, k=1) + jnp.eye(6, k=-1))
    state = mc.ClassicalField(jnp.asarray(1.0), jnp.asarray(0.0), None, lambda _, w: K + 0 * jnp.diag(w))
    sampler = mc.Metropolis([mc.LocalSweep(mc.flip((0, 1)), np.arange(6)[:, None], delay=4)])
    state = state.with_contour(3.0)
    chains = sampler.warmup(state, sampler.init(jax.random.key(0), state, jnp.zeros((256, 6))), 20)
    _, both = sampler.run(state, chains, 200, observe=lambda _, w: w[0] * w[1])
    both = mc.estimate(both)
    assert abs(both.mean - 0.25) < 4 * both.error and both.error < 0.01


def test_mistakes_are_reported():
    K = -(jnp.eye(4, k=1) + jnp.eye(4, k=-1))
    state = mc.ClassicalField(jnp.asarray(1.0), jnp.asarray(0.0), None, lambda _, w: K + 3 * jnp.diag(w))
    state = state.with_contour(5.0)
    block = lambda sites: mc.Metropolis([mc.LocalSweep(mc.flip((0, 1)), sites)])
    good, key, x0 = block(np.arange(4)[:, None]), jax.random.key(0), jnp.zeros((4, 4))
    cold = dataclasses.replace(state, beta=jnp.asarray(8.0))
    with pytest.raises(ValueError, match="another temperature"):
        good.init(key, cold, x0)
    with pytest.raises(ValueError, match="outside the contour"):
        good.init(key, dataclasses.replace(state, mu=jnp.asarray(4.0)), x0)
    with pytest.raises(ValueError, match="different sites"):
        block(np.repeat(np.arange(4)[:, None], 2, 1)).init(key, state, x0)
    with pytest.raises(ValueError, match="other values"):
        mc.Metropolis([mc.Block(mc.flip())]).init(key, state, x0)
    with pytest.raises(ValueError, match="first axis"):
        good.init(key, state, x0[0])
    with pytest.warns(RuntimeWarning, match="samples are wrong"):
        good.run(cold, good.init(key, state, x0), 50)


def test_error_of_short_chains_of_a_discrete_quantity():
    """Some chains are constant by chance; the error must stay finite and correct."""
    x = np.random.default_rng(0).random((1024, 16, 2)) < np.array([0.1, 0.5])
    e = mc.estimate(x.astype(float))
    np.testing.assert_allclose(e.error, np.sqrt([0.09, 0.25]) / 128, rtol=0.15)
    assert e.mean.shape == (2,) and np.all(e.rhat < 1.05)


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
