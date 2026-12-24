"""Periodic Gaussian states against explicit state vectors on 2x2 plaquettes."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gaussianx.dynamics import diffeqsolve

from mcgaussianx.gauge import Heights, PeriodicGaussian, PlaquetteModes, Windings, log_wilson_loop, split_field

G2, CUTOFF = 1.3, 6
STRING = np.zeros((2, 2, 2))
STRING[0, 0, 1] = 1  # one unit of flux on one link, between two charges


@pytest.fixture(autouse=True)
def double_precision():
    with jax.enable_x64():
        yield


def vectors():
    """All heights up to the common shift, with the last one zero."""
    m = np.array(list(itertools.product(range(-CUTOFF, CUTOFF + 1), repeat=3)))
    return np.concatenate((m, np.zeros((len(m), 1), int)), axis=1).reshape(-1, 2, 2)


def psi(gamma, epsilon, m):
    """The definition, with explicit Fourier sums over the momenta (0, 1), (1, 0), (1, 1)."""
    out = 0
    for value, k in zip(gamma, ((0, 1), (1, 0), (1, 1)), strict=True):
        sign = np.array([[(-1) ** (a * k[0] + b * k[1]) for b in (0, 1)] for a in (0, 1)])
        out = out - np.pi / 2 * (((epsilon - m) * sign).sum((1, 2)) / 2) ** 2 / value
    v = np.exp(out)
    return v / np.linalg.norm(v)


def hamiltonian_times(v, m, epsilon):
    """Electric energy on the links, and moves of one height for the plaquettes."""
    x = epsilon - m
    links = sum(((x - np.roll(x, 1, a)) ** 2).sum((1, 2)) for a in (1, 2))
    cube = v.reshape((2 * CUTOFF + 1,) * 3)
    out = (G2 / 2 * links + 4 / G2) * v
    for step in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (1, 1, 1)):  # the last height moves the others back
        for sign in (1, -1):
            out = out - np.roll(cube, tuple(sign * s for s in step), (0, 1, 2)).ravel() / (2 * G2)
    return out


def case(charges):
    epsilon = split_field(STRING)[0] if charges else np.zeros((2, 2))
    gamma = np.array([0.8 + 0.3j, 1.1 - 0.4j, 0.9 + 0.2j])
    return epsilon, gamma, PeriodicGaussian(PlaquetteModes((2, 2)), jnp.asarray(gamma), jnp.asarray(epsilon))


def full_sum():
    """All heights of 3x3 plaquettes from -2 to 2, with the last one zero."""
    m = np.indices((5,) * 8).reshape(8, -1).T - 2
    return Heights(jnp.asarray(np.pad(m, ((0, 0), (0, 1))).reshape(-1, 3, 3), float), jnp.zeros(len(m)))


def lists():
    m = vectors()
    small = np.array([n for n in itertools.product(range(-4, 5), repeat=4) if sum(n) == 0]).reshape(-1, 2, 2)
    return [c(jnp.asarray(n, float), jnp.zeros(len(n))) for c, n in ((Heights, m), (Windings, small))]


@pytest.mark.parametrize("charges", [False, True])
def test_energy_and_force_agree_with_state_vectors(charges):
    epsilon, gamma, state = case(charges)
    m = vectors()
    v = psi(gamma, epsilon, m)
    hv = hamiltonian_times(v, m, epsilon)
    energy = np.vdot(v, hv).real
    h, tangents = 1e-5, []
    for j in range(3):
        d = np.zeros(3)
        d[j] = h
        t = (psi(gamma + d, epsilon, m) - psi(gamma - d, epsilon, m)) / (2 * h)
        tangents.append(t - v * np.vdot(v, t))
    T = np.array(tangents).T
    force = np.linalg.solve(T.conj().T @ T, T.conj().T @ hv)
    x = (np.abs(v) ** 2) @ (epsilon - m).reshape(len(m), -1)
    field = np.stack(
        (x.reshape(2, 2) - np.roll(x.reshape(2, 2), 1, 1), np.roll(x.reshape(2, 2), 1, 0) - x.reshape(2, 2))
    )
    for configurations in lists():
        got, slope = state.force(configurations, G2)
        np.testing.assert_allclose(got, energy, rtol=1e-8)
        np.testing.assert_allclose(slope, force, rtol=1e-6)
        np.testing.assert_allclose(state.electric_field(configurations), field, atol=1e-9)


def test_field_of_a_string_is_split_into_its_parts():
    string = np.zeros((2, 6, 6))
    string[0, 1:4, 2] = 1
    epsilon, coulomb = split_field(string)
    curl = np.stack((epsilon - np.roll(epsilon, 1, 1), np.roll(epsilon, 1, 0) - epsilon))
    np.testing.assert_allclose(curl + coulomb, string, atol=1e-12)
    np.testing.assert_allclose(np.sum(curl * coulomb), 0, atol=1e-12)


@pytest.mark.parametrize("kind", [Heights, Windings])
def test_translations_and_conserved_energy(kind):
    modes = PlaquetteModes((4, 3))
    noise = np.random.default_rng(0).uniform(0.9, 1.1, len(modes.multiplicity))
    scale = 0.35 if kind is Heights else 1.8
    state = PeriodicGaussian(modes, jnp.asarray(scale * noise + 0j), jnp.zeros((4, 3)))
    full, reduced = (kind.enumerate((4, 3), 2, translations=t) for t in (False, True))
    E, force = state.force(full, 0.8)
    np.testing.assert_allclose(state.energy(reduced, 0.8), E, rtol=1e-12)
    np.testing.assert_allclose(state.force(reduced, 0.8)[1], force, rtol=1e-9)

    # The list is far from complete, and the energy of the list is conserved all the same.
    rhs = lambda gamma, t: -1j * PeriodicGaussian(modes, gamma, state.epsilon).force(reduced, 0.8)[1]
    out = diffeqsolve(rhs, state.gamma, 0.0, 0.3, 1e-3, rtol=1e-9, atol=1e-9)
    end = PeriodicGaussian(modes, out.ys[-1], state.epsilon)
    assert jnp.max(jnp.abs(end.gamma - state.gamma)) > 0.02
    np.testing.assert_allclose(end.energy(reduced, 0.8), E, rtol=1e-7)


def test_samples_agree_with_the_full_sum():
    _, _, state = case(charges=True)
    sample = Heights.sample(state, jax.random.key(0), chains=256, draws=64)
    near = PeriodicGaussian(state.modes, 1.05 * state.gamma, state.epsilon)
    for s in (state, near):
        np.testing.assert_allclose(s.energy(sample, G2), s.energy(lists()[0], G2), rtol=0.01)


def test_a_sample_completes_a_short_list():
    modes = PlaquetteModes((3, 3))
    epsilon = jnp.asarray(split_field(np.eye(1, 18).reshape(2, 3, 3))[0])
    state = PeriodicGaussian(modes, jnp.asarray([0.6 + 0.1j, 0.7, 0.65, 0.6 - 0.1j]), epsilon)
    full = full_sum()
    short = Heights.enumerate((3, 3), 2, translations=False)
    sample = Heights.sample(state, jax.random.key(0), chains=256, draws=64)
    E = state.energy(full, G2)
    error = lambda c: abs(state.energy(c, G2) - E)
    completed = error(short.extended(state, sample))
    assert completed < 0.1 * error(short)
    assert completed < 0.003 * E


@pytest.mark.parametrize("charges", [False, True])
def test_large_loops_against_the_full_sum(charges):
    """A sample from the state misses the heights that dominate a large loop, and the integral does not."""
    modes = PlaquetteModes((3, 3))
    epsilon = split_field(np.eye(1, 18).reshape(2, 3, 3))[0] if charges else np.zeros((3, 3))
    state = PeriodicGaussian(modes, jnp.asarray([0.42, 0.45, 0.4, 0.44]) + 0j, jnp.asarray(epsilon))
    full = full_sum()
    loop = jnp.zeros((3, 3)).at[:2, :2].set(1.0)
    exact = jnp.log(full.loops(state, loop)[0, 0])
    value, error = log_wilson_loop(state, loop, jax.random.key(0), nodes=16)
    assert exact < -5
    assert error < 0.05
    np.testing.assert_allclose(value, exact, atol=4 * error + 0.01)
