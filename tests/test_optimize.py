"""Optimized states against exact diagonalization."""

import gaussianx.operator.local as local
import gaussianx.vqs.conditional as cd
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

import mcgaussianx as mc


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


DELTA, G = 0.5, 0.8


def rabi():
    r"""$H=\omega b^\dagger b+gs_zx+\Delta s_x$ with $\omega=1$, $x=b+b^\dagger$, and its exact energy."""
    H = (
        local.Connected(jnp.array([DELTA]), lambda d, c: ({"spin": -c["spin"][None], "x": c["x"][None]}, d)),
        local.Kinetic(jnp.ones(1), lambda c, e: {**c, "x": c["x"] + e}),
        local.Diagonal(lambda c, m: c["x"][0] ** 2 / 4 - 0.5 + G * c["spin"][0] * c["x"][0]),
    )
    b = np.diag(np.sqrt(np.arange(1, 60)), 1)
    dense = np.kron(np.eye(2), b.T @ b) + G * np.kron(np.diag([1, -1]), b + b.T)
    return H, np.linalg.eigvalsh(dense + DELTA * np.kron([[0, 1], [1, 0]], np.eye(60)))[0]


def two_branches(q, c):
    """A real wavefunction, negative on one spin: displaced and mixed Gaussians."""
    x, s = c["x"][0], c["spin"][0]
    branch = lambda a, w, d: a - w**2 * (x + s * d) ** 2
    return jnp.logaddexp(branch(0.0, q[0], q[1]), branch(q[2], q[3], q[4]))


@pytest.mark.parametrize("single", [False, True])
def test_spin_and_oscillator_by_imaginary_time(single):
    H, exact = rabi()
    # The sign (-1)^(s<0) of the ground state is absorbed into the sign of Delta.
    H = (local.Connected(-H[0].couplings, H[0].rule), *H[1:])
    state = cd.Amplitude(jnp.array([0.5, 1.0, -1.0, 0.5, -0.5]), two_branches)
    sampler = mc.Metropolis([mc.Block(mc.flip(), "spin"), mc.Block(mc.translate(1.0), "x", 2)])
    x0 = {"spin": jnp.ones((512, 1)), "x": jnp.zeros((512, 1))}
    chains = sampler.warmup(state, sampler.init(jax.random.key(0), state, x0), 200)
    state, chains, history = mc.minimize(
        state, H, sampler, chains, optax.sgd(0.2), steps=200, draws=4, thin=2, natural=True, single=single
    )
    assert state.params.dtype == chains.x["x"].dtype == history.value.dtype == float
    _, values = sampler.run(
        state, chains, 300, observe=lambda s, x: local.local_value(H, s, jax.tree.map(lambda v: v[None], x))[0].real
    )
    e = mc.estimate(values)
    assert exact - 4 * e.error < e.mean < exact + 0.005
    assert history.variance[-20:].mean() < history.variance[:5].mean() / 10


def table(q, x):
    """An independent amplitude for each of the eight configurations."""
    k = jnp.sum((1 + x) / 2 * jnp.array([4, 2, 1])).astype(int)
    return q["log"][k] + 1j * q["phase"][k]


@pytest.mark.parametrize(("method", "samples"), [("plain", 4), ("plain", 40), ("adaptive", 4), ("adaptive", 40)])
def test_natural_gradient_is_imaginary_time(method, samples):
    r"""With all amplitudes free, $\dot\theta$ is $-(H\psi/\psi-E)$, in both forms of the linear system."""
    rng = np.random.default_rng(1)
    q = {"log": jnp.asarray(rng.normal(size=8)), "phase": jnp.asarray(rng.normal(size=8))}
    x = jnp.asarray(2.0 * ((np.arange(8)[:, None] >> np.array([2, 1, 0])) & 1) - 1)
    psi = np.exp(jax.vmap(table, (None, 0))(q, x))
    a = rng.normal(size=(8, 8)) + 1j * rng.normal(size=(8, 8))
    H = a + a.conj().T
    ratio = H @ psi / psi
    keep = np.arange(samples) % 8
    w = np.abs(psi[keep]) ** 2
    solve = mc.natural_gradient if method == "plain" else lambda *a, **k: mc.adaptive_natural_gradient(*a, **k)[0]
    g = solve(table, q, x[keep], jnp.asarray(ratio[keep]), weights=jnp.asarray(w), shift=1e-12)
    energy = np.sum(w * ratio[keep]) / w.sum()
    moved = np.asarray(g.direction["log"] + 1j * g.direction["phase"])[np.unique(keep)]
    expected = -(ratio - energy)[np.unique(keep)]
    np.testing.assert_allclose(moved - moved.mean(), expected - expected.mean(), atol=1e-5)
    np.testing.assert_allclose(g.energy, energy.real)


def test_free_energy_by_direct_samples():
    """A thermal oscillator whose frequency and temperature are adjusted from independent samples."""
    T, omega = 0.6, 1.4  # H = p^2 + omega^2 x^2 / 4 with p^2 the kinetic term of weight one
    H = (local.Kinetic(jnp.ones(1)), local.Diagonal(lambda x, m: omega**2 * x[0] ** 2 / 4))
    state = cd.Transformed(cd.BoseGibbs(jnp.zeros(1), jnp.zeros(1)), Identity())
    sampler = mc.Independent(512)
    state, chains, _ = mc.minimize(
        state, H, sampler, sampler.init(jax.random.key(0), state), optax.adam(0.03), steps=300, draws=2, T=T
    )
    _, values = sampler.run(state, chains, 64, observe=lambda s, x: local.local_value(H, s, x[None])[0].real)
    e = mc.estimate(values)
    free = e.mean - T * state.entropy()
    exact = T * np.log(2 * np.sinh(omega / 2 / T))
    assert exact - 4 * e.error < free < exact + 4 * e.error + 1e-3


@jax.tree_util.register_static
class Identity:
    """The trivial flow."""

    def forward(self, z):
        return z

    def inverse(self, x):
        return x, jnp.zeros((), x.dtype)


def test_wrong_uses_of_the_natural_gradient():
    state = cd.FermiGibbs(jnp.eye(2))
    with pytest.raises(TypeError, match="pure state"):
        mc.minimize(state, (), mc.Independent(4), None, optax.sgd(0.1), steps=1, draws=1, natural=True)
    with pytest.raises(TypeError, match="must be real"):
        mc.natural_gradient(table, jnp.ones(2) * 1j, jnp.ones((2, 1)), jnp.ones(2))


def test_complex_parameters_and_an_exact_state():
    """The gradient descends for a complex parameter and vanishes without noise in an eigenstate."""
    log_psi = lambda q, x: q * x[0]
    H = (local.Connected(jnp.array([1j]), lambda c, x: (-x[None], c * x[0])),)
    sampler = mc.Metropolis([mc.Block(mc.flip(), repeat=2)])

    def descend(q, steps):
        state = cd.Amplitude(jnp.asarray(q), log_psi)
        chains = sampler.init(jax.random.key(0), state, jnp.ones((256, 1)))
        state, _, history = mc.minimize(state, H, sampler, chains, optax.sgd(0.05), steps=steps, draws=4)
        return state.params, history.value

    ground, energy = descend(0.1 + 0.2j, 300)
    assert energy[0] > -0.8 and energy[-1] < -0.999
    exact = 1j * np.pi / 4 * np.sign(ground.imag)
    np.testing.assert_allclose(descend(exact, 1)[0], exact, atol=1e-14)


def test_two_calls_with_the_memory_of_the_optimizer_are_one():
    H, _ = rabi()
    state = cd.Amplitude(jnp.array([0.5, 1.0, -1.0, 0.5, -0.5]), two_branches)
    sampler = mc.Metropolis([mc.Block(mc.flip(), "spin"), mc.Block(mc.translate(1.0), "x", 2)])
    chains = sampler.init(jax.random.key(0), state, {"spin": jnp.ones((8, 1)), "x": jnp.zeros((8, 1))})
    settings = {"draws": 2, "natural": True, "keep_memory": True}
    optimizer = optax.sgd(0.05, momentum=0.9)
    whole, *_ = mc.minimize(state, H, sampler, chains, optimizer, steps=6, **settings)
    memory = None
    for _ in range(2):
        state, chains, _, memory = mc.minimize(state, H, sampler, chains, optimizer, steps=3, memory=memory, **settings)
    np.testing.assert_allclose(state.params, whole.params, rtol=1e-12)
