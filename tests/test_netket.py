"""NetKet matrices and sums over all configurations against expectation values of the same kets."""

import itertools

import gaussianx as ng
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from gaussianx.vqs.occupations import log_amplitude

nk = pytest.importorskip("netket")
nn = pytest.importorskip("flax.linen")

import mcgaussianx as mc  # noqa: E402
from mcgaussianx import gauge, models, netket  # noqa: E402


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def frame(seed, n, k, dtype=complex):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=(n, k)) + 1j * rng.normal(size=(n, k))
    return jnp.asarray(np.linalg.qr(a if dtype is complex else a.real)[0])


def slater(dtype=complex):
    return ng.vqs.SpinSlater(frame(1, 6, 3, dtype), frame(2, 6, 2, dtype))


def twisted_hubbard(dtype=complex):
    A = jnp.array([0.3, 0.2]) if dtype is complex else None
    return ng.operator.Hubbard.square((2, 3), U=5.0, t_prime=0.3, A_vec=A)


def vector(ket, hilbert, **kwargs):
    return np.exp(np.asarray(log_amplitude(ket, hilbert.all_states(), **kwargs)))


def energy(psi, H):
    return np.vdot(psi, H.to_sparse() @ psi) / np.vdot(psi, psi)


def test_slater_norm_and_energy():
    ket, H = slater(), twisted_hubbard()
    hi = netket.fermions(6, 3, 2)
    psi = vector(ket, hi)
    assert np.vdot(psi, psi) == pytest.approx(1, abs=1e-12)
    np.testing.assert_allclose(energy(psi, netket.to_netket(H, hi)), ket.expect(H), atol=1e-11)


def test_controlled_rotation_norm_and_local_energy():
    B = 0.4 * np.random.default_rng(3).normal(size=(6, 6, 6))
    U = ng.transformations.SpinControlledRotation(B_k=jnp.asarray(B), chi_1=jnp.arange(6.0))
    ket, H = ng.vqs.NonGaussian(slater(), U), twisted_hubbard()
    hi = netket.fermions(6, 3, 2)
    psi = vector(ket, hi)
    assert np.vdot(psi, psi) == pytest.approx(1, abs=1e-12)
    down, up = np.split(np.asarray(hi.all_states(), dtype=int), 2, axis=1)
    occupied = [jnp.asarray(np.nonzero(b)[1].reshape(len(b), -1)) for b in (down, up)]
    local = ng.operator.fock_hubbard.local_energy(H, ket, *occupied)
    np.testing.assert_allclose(netket.to_netket(H, hi).to_sparse() @ psi, local * psi, atol=1e-11)


def test_sum_of_determinants():
    kets = [ng.vqs.SlaterKet(frame(s, 6, 3)) for s in (4, 5)]
    c = np.array([0.7, -0.4 + 0.3j])
    ket = ng.vqs.GaussianSum.from_branches(jnp.asarray(c), kets)
    hi = nk.hilbert.SpinOrbitalFermions(6, n_fermions=3)
    psi = vector(ket, hi)
    np.testing.assert_allclose(np.vdot(psi, psi), ket.norm_squared(), atol=1e-12)


def test_paired_ket_over_all_even_sectors():
    Z = np.random.default_rng(6).normal(size=(6, 6)) + 0.3j * np.random.default_rng(7).normal(size=(6, 6))
    ket = ng.vqs.HFBKet.from_thouless(jnp.asarray(Z - Z.T))
    norm, density = 0.0, 0.0
    for n in (0, 2, 4, 6):
        states = nk.hilbert.SpinOrbitalFermions(6, n_fermions=n).all_states()
        p = np.exp(2 * np.asarray(log_amplitude(ket, states, n_particles=n)).real)
        norm, density = norm + p.sum(), density + p @ states
    assert norm == pytest.approx(1, abs=1e-11)
    np.testing.assert_allclose(density, 1 - np.diag(ket.Gamma_f)[:6].real, atol=1e-11)


@pytest.mark.parametrize("pauli", [True, False])
def test_spin_hamiltonian(pauli):
    rng = np.random.default_rng(8)
    J = rng.normal(size=(3, 3, 3, 3)) * (1 - np.eye(3))[..., None, None]
    J = J + J.transpose(1, 0, 3, 2)
    H = ng.operator.SpinHamiltonian(jnp.asarray(J), jnp.asarray(rng.normal(size=(3, 3))), pauli=pauli)
    ket = ng.vqs.SpinCoherent.from_angles(jnp.array([0.5, 1.1, 0.8]), jnp.array([0.2, -0.3, 0.4]))
    x, y, z = np.asarray(ket.bloch_vectors()).T
    one = np.stack([1 + z, x + 1j * y], -1)
    hi = nk.hilbert.Spin(0.5, 3)
    psi = np.prod(np.where(hi.all_states() > 0, one[:, 0], one[:, 1]), axis=1)
    np.testing.assert_allclose(energy(psi, netket.to_netket(H, hi)), ket.expect(H), atol=1e-12)


class Features(nn.Module):
    @nn.compact
    def __call__(self, x):
        return jnp.tanh(nn.Dense(7, param_dtype=float)(x.astype(float)))


def test_backflow_starts_at_the_reference_and_lowers_the_energy():
    H = twisted_hubbard(float)
    hi = netket.fermions(6, 3, 2)
    ket, h = slater(float), netket.to_netket(H, hi)
    model = models.NeuralBackflow(ket, Features(), project=True)
    state = nk.vqs.MCState(nk.sampler.ExactSampler(hi), model, n_samples=1024, seed=1, sampler_seed=2)
    np.testing.assert_allclose(state.log_value(hi.all_states()), log_amplitude(ket, hi.all_states()))
    exact = np.linalg.eigvalsh(h.to_dense())[0]
    nk.driver.VMC_SR(h, nk.optimizer.Sgd(0.05), variational_state=state, diag_shift=0.01, mode="real").run(
        30, out=None, show_progress=False
    )
    trained = energy(np.exp(np.asarray(state.log_value(hi.all_states()))), h)
    assert exact - 1e-9 < trained.real < ket.expect(H) - 1


def test_ket_model_samples_its_own_energy():
    ket, H = slater(float), twisted_hubbard(float)
    hi = netket.fermions(6, 3, 2)
    model = models.KetModel(ket)
    sampler = nk.sampler.ExactSampler(hi)
    state = nk.vqs.MCState(sampler, model, n_samples=8192, seed=1, sampler_seed=2)
    rebuilt = model.ket(state.parameters)
    np.testing.assert_array_equal(rebuilt.up, ket.up)
    e = state.expect(netket.to_netket(H, hi))
    assert abs(e.mean - ket.expect(H)) < 5 * e.error_of_mean


def test_gaussian_peps_with_constant_tensors_is_a_paired_state():
    """All amplitudes follow from the two-particle ones by Wick's theorem in NetKet's order."""

    class Constant:
        def init(self, key, x):
            return {"params": jax.random.normal(key, (6, 15), float)}

        def apply(self, variables, x):
            return jnp.broadcast_to(variables["params"], (len(x), 6, 15))

    model = models.NeuralGaussianPEPS.square((2, 3), 1, Constant())
    bits = (np.arange(2**12)[:, None] >> np.arange(12)) & 1
    even = bits[(bits.sum(1) % 2 == 0) & (bits.sum(1) <= 6)]
    variables = model.init(jax.random.key(0), even[:1])
    psi = np.exp(np.asarray(model.apply(variables, even)))
    psi = psi / psi[even.sum(1) == 0]
    pair = np.zeros((12, 12), complex)
    for n, value in zip(even[even.sum(1) == 2], psi[even.sum(1) == 2], strict=True):
        i, j = np.flatnonzero(n)
        pair[i, j], pair[j, i] = value, -value
    expected = [ng.gaussian.pfaffian.pf(pair[np.ix_(n == 1, n == 1)]) if n.any() else 1 for n in even]
    np.testing.assert_allclose(psi, expected, atol=1e-10 * abs(psi).max())


def test_symmetry_projection_of_a_determinant():
    """A permutation of the orbitals permutes the rows of the frames, or exchanges the spins."""
    n, frames = 6, (frame(1, 6, 3), frame(2, 6, 3))
    turn, flip = np.roll(np.arange(n), 1), np.roll(np.arange(2 * n), n)
    hi = netket.fermions(n, 3, 3)
    model = models.KetModel(ng.vqs.SpinSlater(*frames))
    variables = model.init(jax.random.key(0), hi.all_states()[:1])
    projected = models.SymmetryProjected.from_generators(model, [(np.concatenate([turn, turn + n]), -1), (flip, -1)])
    expected = 0
    for shift in range(n):
        down, up = (jnp.roll(f, shift, axis=0) for f in frames)
        # Moving three creation operators past three others gives a minus sign, which the eigenvalue cancels.
        expected += (-1) ** shift * (vector(ng.vqs.SpinSlater(down, up), hi) + vector(ng.vqs.SpinSlater(up, down), hi))
    np.testing.assert_allclose(np.exp(projected.apply(variables, hi.all_states())), expected, atol=1e-12)
    with pytest.raises(ValueError):
        models.SymmetryProjected.from_generators(model, [(np.arange(2 * n), -1)])


def test_symmetry_projection_of_a_positive_function():
    """Real logarithms of the model become complex where the projected amplitude is negative."""

    class Positive(models.Model):
        def init(self, rngs, x, **_):
            return {"params": {}}

        def _log_value(self, params, x):
            return jnp.log(x @ jnp.array([1.0, 2.0]))

    projected = models.SymmetryProjected.from_generators(Positive(), [([1, 0], -1)])
    np.testing.assert_allclose(jnp.exp(projected.apply({"params": {}}, jnp.eye(2))), [-1, 1], atol=1e-14)


def rotated():
    B = 0.4 * np.random.default_rng(3).normal(size=(6, 6, 6))
    return ng.vqs.NonGaussian(slater(float), ng.transformations.SpinControlledRotation(B_k=jnp.asarray(B)))


def chi_squared(x, ket, hilbert):
    """Deviation of the observed counts from the probabilities of a ket, per degree of freedom."""
    p = np.abs(vector(ket, hilbert)) ** 2
    counts = np.bincount(hilbert.states_to_numbers(np.asarray(x).reshape(-1, 12)), minlength=len(p))
    common = p * counts.sum() > 5
    return np.mean((counts - p * counts.sum())[common] ** 2 / (p * counts.sum())[common])


def test_perfect_samples_follow_the_rotated_ket():
    """The parameters are not orthonormal, as after an optimization step."""
    ket, hi = rotated(), netket.fermions(6, 3, 2)
    mixed = ng.vqs.SpinSlater(ket.reference.down @ jnp.diag(jnp.array([1.0, 2.0, 0.5])), ket.reference.up)
    model = models.KetModel(ng.vqs.NonGaussian(mixed, ket.transformation))
    state = nk.vqs.MCState(netket.perfect_sampler(hi), model, n_samples=2**15, sampler_seed=1)
    assert 0.7 < chi_squared(state.samples, ket, hi) < 1.3
    h = netket.to_netket(twisted_hubbard(float), hi)
    e = state.expect(h)
    assert abs(e.mean - energy(vector(ket, hi), h)) < 5 * e.error_of_mean


def test_reference_proposals_keep_the_target_distribution():
    """Half of the proposals come from a reference that is far from the target."""
    ket, hi = rotated(), netket.fermions(6, 3, 2)
    edges = np.argwhere(np.triu(np.asarray(twisted_hubbard(float).hopping), 1))
    sampler = netket.lattice_sampler(6, 3, 2, edges, reference=slater(float), share=0.5, n_chains=2**13, sweep_size=100)
    state = nk.vqs.MCState(sampler, models.KetModel(ket), n_samples=2**13, n_discard_per_chain=1, sampler_seed=1)
    x = state.samples
    assert 0.7 < chi_squared(x, ket, hi) < 1.3 < 3 < chi_squared(x, slater(float), hi)


def test_density_matrix_sums_the_auxiliary_modes_of_a_gaussian_peps():
    """The kernel equals the explicit sum over all auxiliary occupations, including the fermionic signs."""
    shape, n, nv = (2, 2), 4, 1
    m = 4 + 4 * nv

    class Tensors(nn.Module):
        purified: bool = False

        @nn.compact
        def __call__(self, x):
            if self.purified:
                x = x.reshape(len(x), 4, n)[:, [0, 2]].reshape(len(x), -1)
            y = jnp.tanh(nn.Dense(5, param_dtype=float)(2.0 * x - 1))
            return nn.Dense(n * m * (m - 1) // 2, param_dtype=float)(y).reshape(len(x), n, -1)

    density = models.NeuralGaussianPEPO.square(shape, nv, Tensors(), delay=8)
    ket = models.NeuralGaussianPEPS.square(shape, nv, Tensors(purified=True), n_physical=4, delay=8)
    variables = density.init(jax.random.key(0), jnp.zeros((1, 4 * n)))
    x = np.array([[1, 1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 1, 1, 0, 0, 0], [1, 0, 0, 1, 0, 0, 0, 1]], float)
    a = np.array(list(itertools.product((0.0, 1.0), repeat=2 * n)))
    full = [np.hstack((np.tile(y[:n], (len(a), 1)), a[:, :n], np.tile(y[n:], (len(a), 1)), a[:, n:])) for y in x]
    A = np.nan_to_num(np.exp(np.asarray(ket.apply(variables, jnp.asarray(np.stack(full))))))
    pairs = np.array([[np.concatenate((y, z)) for z in x] for y in x])
    np.testing.assert_allclose(np.exp(density.apply(variables, jnp.asarray(pairs))), A @ A.conj().T, rtol=1e-10)


def test_driver_of_fields():
    """`VMC_SR` finds the direction of `natural_gradient` on the same samples of a gauge theory."""
    lattice = gauge.GaugeLattice((2, 4))
    state = gauge.GaussianPEPS(lattice).state(key=jax.random.key(0))
    H = gauge.KogutSusskind(lattice, *(jnp.asarray(v) for v in (1.0, 1.0, 0.0, 0.0)), jnp.zeros(0))
    sampler = mc.Metropolis([gauge.GaussianPEPSSweep(gauge.link_moves(lattice)[0], 1)])
    start = lattice.random(jax.random.key(1), (16,))
    ket, operator = netket.field_state(state, H, sampler, start, n_samples=64, n_discard_per_chain=0, chunk_size=16)
    assert ket.samples.shape[:2] == (16, 4)
    links = ket.samples.reshape(-1, *start.shape[1:])
    local = jax.vmap(lambda theta: H.local(state, theta))(links)
    np.testing.assert_allclose(ket.local_estimators(operator).data.ravel(), local.real, rtol=1e-9)
    expected = mc.natural_gradient(state.log_psi, state.params, links, local.real, shift=1e-2)
    O = jax.vmap(jax.grad(state.log_psi), (None, 0))(state.params, links)["T"].reshape(len(links), -1)
    shift = 1e-2 * jnp.mean(jnp.var(O, axis=0))  # that of NetKet is not relative to the metric
    driver = nk.driver.VMC_SR(operator, optax.sgd(0.1), diag_shift=shift, variational_state=ket, mode="real")
    _, direction = driver.compute_loss_and_update()
    # The gradient of NetKet is that of the energy, twice the direction of imaginary time.
    np.testing.assert_allclose(direction["T"], -2 * expected.direction["T"], rtol=1e-6, atol=1e-9)
    driver.run(2, show_progress=False)
    assert np.isfinite(ket.expect(operator).mean)
