"""U(1) and SU(2) gauge theory with fermions against exact energies, and gauge invariance on a torus."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import scipy.sparse as sp
from gaussianx.operator.local import Kinetic
from scipy.sparse.linalg import eigsh

import mcgaussianx as mc
from mcgaussianx.gauge import SU2, GaugeLattice, GaugeMatter, KogutSusskind


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def exact_energy(lattice, occupied, g2, magnetic, t, mass, cutoff):
    """Lowest level in the sector that H generates from the strong-coupling state, with |E| <= cutoff."""
    n = lattice.n_sites
    start = (0,) * lattice.n_links, tuple(int(x in o) for o in occupied for x in range(n))
    index, rows, todo = {start: 0}, [], [start]

    def moved(electric, links, signs):
        new = list(electric)
        for link, s in zip(links, signs):
            new[link] += s
        return tuple(new)

    while todo:
        electric, n_f = state = todo.pop()
        onsite = sum(mass * lattice.signs[k % n] * v for k, v in enumerate(n_f))
        diagonal = g2 / 2 * sum(e**2 for e in electric) + magnetic * len(lattice.plaquettes) + onsite
        rows.append((index[state], index[state], diagonal))
        images = []
        for p, s in itertools.product(lattice.plaquettes, (1, -1)):
            images.append((moved(electric, p, np.array([1, 1, -1, -1]) * s), n_f, -magnetic / 2))
        for link, (i, j) in enumerate(lattice.links):
            for species in range(len(occupied)):
                # exp(i theta) raises the field when a fermion moves from the second to the first site
                for a, b, s in ((i, j, 1), (j, i, -1)):
                    a, b = a + species * n, b + species * n
                    if n_f[b] and not n_f[a]:
                        new = list(n_f)
                        new[a], new[b] = 1, 0
                        sign = (-1) ** sum(n_f[min(a, b) + 1 : max(a, b)])
                        images.append((moved(electric, [link], [s]), tuple(new), -t * sign))
        for electric_new, n_new, value in images:
            if max(map(abs, electric_new)) <= cutoff:
                new = electric_new, n_new
                if new not in index:
                    index[new] = len(index)
                    todo.append(new)
                rows.append((index[new], index[state], value))
    i, j, v = zip(*rows)
    return eigsh(sp.csr_matrix((v, (i, j)), shape=(len(index),) * 2), k=1, which="SA")[0][0]


@pytest.mark.parametrize("occupied", [((1, 2),), ((1, 2), (1, 2))], ids=["one species", "two species"])
def test_one_plaquette_reaches_the_exact_energy(occupied):
    lattice = GaugeLattice((2, 2), periodic=False)
    couplings = dict(g2=1.0, magnetic=1.0, t=1.0, mass=0.3)
    exact = exact_energy(lattice, occupied, **couplings, cutoff=6)
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in couplings.values()), jnp.zeros(len(occupied)))
    state = GaugeMatter(lattice, occupied, degree=3).state()
    sampler = mc.Metropolis([mc.Block(mc.translate(period=2 * np.pi), repeat=4)])
    x = lattice.random(jax.random.key(1), (256,))
    chains = sampler.warmup(state, sampler.init(jax.random.key(0), state, x), 100)
    state, chains, _ = mc.minimize(
        state, (H,), sampler, chains, optax.sgd(0.1), steps=100, draws=2, natural=True, shift=1e-2, chunk=128
    )
    chains, values = sampler.run(state, chains, 200, observe=H.local)
    energy = mc.estimate(values.real)
    assert energy.mean > exact - 4 * energy.error
    assert energy.mean < exact + 0.01 * abs(exact)


def test_gauge_invariance_and_gauss_law_on_a_torus():
    lattice = GaugeLattice((4, 2))
    occupied = (1, 2, 5, 6), (1, 2)
    state = GaugeMatter(lattice, occupied, degree=3).state(hopping=0.4, flux=0.3)
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (0.7, 1.1, 1.0, 0.2)), jnp.array([0.1, -0.1]))
    rng = np.random.default_rng(0)
    theta = jnp.asarray(rng.uniform(0, 2 * np.pi, lattice.n_links))
    angle = jnp.asarray(rng.normal(size=lattice.n_sites))
    i, j = lattice.links.T
    moved = theta + angle[i] - angle[j]
    np.testing.assert_allclose(H.local(state, moved), H.local(state, theta), rtol=1e-10)
    np.testing.assert_allclose(state.log_probability(moved), state.log_probability(theta), atol=1e-10)
    np.testing.assert_allclose(state.log_probability(theta), state.log_kernel(theta, theta).real, atol=1e-10)
    kinetic = Kinetic(0.7 / 2 * jnp.ones(lattice.n_links)).local(state, theta)
    np.testing.assert_allclose(H.densities(state, theta)["electric"], kinetic, rtol=1e-10)

    # The electric field, -i d/d theta of the fermions, has the divergence of the charge that left D.
    a = state.map(state.params, theta)
    field = jax.jacfwd(lambda y: state.log_kernel(y, theta).imag)(theta)
    density = sum(jnp.diagonal(m["G"]).real for m in state.target.moments(a, a))
    static = np.bincount(np.concatenate(occupied), minlength=lattice.n_sites)
    np.testing.assert_allclose(lattice.divergence(field), density - static, atol=1e-10)
    assert abs(density - static).max() > 1e-3


def test_su2_meson_on_one_link():
    """Two sites with two colors, where the amplitudes of a full site, a meson and the other full site are known."""
    lattice = GaugeLattice((2, 1), periodic=False, group=SU2())
    state = GaugeMatter(lattice, ((1,),), degree=1).state(hopping=1.3)
    g2, t, mass = 0.7, 0.9, 0.4
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (g2, 1.0, t, mass)), jnp.zeros(1))
    c, s = np.cos(np.arctan(1.3 / 4)), np.sin(np.arctan(1.3 / 4))
    meson = 2 * (c * s) ** 2
    exact = g2 / 2 * 3 / 4 * meson - 4 * t * c * s + 2 * mass * (s**2 - c**2)
    links = lattice.random(jax.random.key(0), (3,))
    np.testing.assert_allclose(jax.vmap(H.local, (None, 0))(state, links), exact, rtol=1e-12)


def test_su2_plaquette_without_fermions():
    """The levels of one plaquette follow from the characters of SU(2)."""
    lattice, g2, magnetic = GaugeLattice((2, 2), periodic=False, group=SU2()), 1.0, 2.0
    j = np.arange(30) / 2
    step = np.eye(30, k=1) + np.eye(30, k=-1)
    exact = np.linalg.eigvalsh(np.diag(2 * g2 * j * (j + 1) + magnetic) - magnetic / 2 * step)[0]
    state = GaugeMatter(lattice, ((1, 2),), degree=0).state()
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (g2, magnetic, 0.0, 0.0)), jnp.zeros(1))
    sampler = mc.Metropolis([mc.Block(mc.sphere(1.0), repeat=16)])
    chains = sampler.warmup(
        state, sampler.init(jax.random.key(0), state, lattice.random(jax.random.key(1), (256,))), 100
    )
    state, chains, history = mc.minimize(
        state, (H,), sampler, chains, optax.sgd(0.1), steps=100, draws=2, natural=True, shift=1e-2, chunk=128
    )
    assert abs(history.value[-40:].mean() / exact - 1) < 0.005


def test_su2_gauge_invariance_on_a_torus():
    lattice = GaugeLattice((4, 2), group=SU2())
    state = GaugeMatter(lattice, ((1, 2, 5, 6), (1, 2)), degree=3).state(hopping=0.4, flux=0.3)
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (0.7, 1.1, 1.0, 0.2)), jnp.array([0.1, -0.1]))
    links = lattice.random(jax.random.key(0))
    V = SU2().matrix(SU2().random(jax.random.key(1), (lattice.n_sites,)))
    i, j = lattice.links.T
    U = V[i] @ SU2().matrix(links) @ V[j].conj().mT
    moved = jnp.stack((U[:, 0, 0].real, U[:, 0, 1].imag, U[:, 0, 1].real, U[:, 0, 0].imag), axis=-1)
    for name, value in H.densities(state, links).items():
        np.testing.assert_allclose(H.densities(state, moved)[name], value, atol=1e-10)
    np.testing.assert_allclose(state.log_probability(moved), state.log_probability(links), atol=1e-10)
