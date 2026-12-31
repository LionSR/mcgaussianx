"""Both registers sampled, against Wick's theorem for the register that was traced before."""

import dataclasses
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from gaussianx.operator.local import Diagonal, Hopping, Kinetic, local_value
from gaussianx.vqs.conditional import Amplitude, Conditional, FermiGibbs, PairTarget, SqueezedTarget

import mcgaussianx as mc
from mcgaussianx.gauge import SU2, SU3, U1, GaugeBackflow, GaugeLattice, GaugeMatter, KogutSusskind, Smearing
from mcgaussianx.gauge.backflow import _small_det


@pytest.fixture(autouse=True)
def _double_precision():
    with jax.enable_x64():
        yield


def occupations(modes, number):
    rows = itertools.combinations(range(modes), number)
    return jnp.asarray([np.isin(np.arange(modes), r).astype(int) for r in rows])


@pytest.mark.parametrize("group", [U1(), SU2()], ids=["U1", "SU2"])
def test_mean_over_occupations_is_wicks_theorem(group):
    """Fermions in a gauge field on one plaquette, with all terms of the Hamiltonian and links that stay fixed."""
    lattice = GaugeLattice((2, 2), periodic=False, group=group)
    occupied = ((1, 2), (0, 3)) if group == U1() else ((1, 2),)
    mu = jnp.array([0.2, -0.1])[: len(occupied)]
    H = KogutSusskind(lattice, *map(jnp.asarray, (0.7, 1.1, 0.8, 0.3)), mu)
    state = GaugeMatter(lattice, occupied, degree=3).state(hopping=0.7, flux=0.4)
    theta = lattice.random(jax.random.key(3))

    joint = mc.sample_both(state, x="link")
    one = occupations(4 * group.colors, 2 * group.colors)
    n = jnp.asarray([jnp.concatenate(rows) for rows in itertools.product(*[one] * len(occupied))])
    x = {"link": jnp.tile(theta, (len(n), *[1] * theta.ndim)), "fermion": n}
    weight = jnp.exp(jax.vmap(joint.log_probability)(x))
    np.testing.assert_allclose(jnp.sum(weight), jnp.exp(state.log_probability(theta)), rtol=1e-12)
    mean = weight @ local_value(H.sampled(), joint, x) / jnp.sum(weight)
    np.testing.assert_allclose(mean, H.local(state, theta), rtol=1e-10)


@pytest.mark.parametrize(
    ("group", "occupied", "canted", "options"),
    [
        (U1(), ((1, 2), (0, 3)), False, {}),
        (U1(), ((1, 2), (0, 3)), True, {}),
        (SU2(), ((1, 2),), False, {}),
        (SU2(), ((1, 2),), False, {"moving": (1,)}),
        (SU2(), ((1, 2),), False, {"starts": ((1, 2), (0, 3))}),
        (SU2(), ((1, 2),), False, {"charges": (0, 1)}),
        (SU2(), ((1, 2),), False, {"hops": 2}),
        (SU2(), ((1, 2),), False, {"hops": 2, "moving": (1,)}),
    ],
    ids=["U1", "U1 canted", "SU2", "SU2 moving", "SU2 starts", "SU2 charges", "SU2 hops", "SU2 moving hops"],
)
def test_backflow_starts_at_the_traced_state_and_keeps_the_gauge_symmetry(group, occupied, canted, options):
    """Norm and energy at fixed links, summed over all occupations. A gauge transformation mixes the colors.

    With `moving`, `starts` or `charges` the state does not start at the traced one, and only the symmetry is checked.
    """
    lattice = GaugeLattice((2, 2), group=group)
    H = KogutSusskind(lattice, *map(jnp.asarray, (0.7, 1.1, 0.8, 0.3)), jnp.zeros(len(occupied)))
    traced = GaugeMatter(lattice, occupied, degree=2, canted=canted).state(hopping=0.7, flux=0.4)
    state = GaugeBackflow(traced.matter, width=4, **options).state(traced)
    theta = lattice.random(jax.random.key(3))
    if canted or len(occupied) == 1:
        n = occupations(8, 4)
    else:
        n = jnp.asarray([jnp.concatenate(rows) for rows in itertools.product(occupations(4, 2), repeat=2)])

    x = {"fermion": n}
    if "charges" in options:
        colors = jnp.asarray([[1, 0, 1, 0], [1, 0, 0, 1], [0, 1, 1, 0], [0, 1, 0, 1]])
        x = {"fermion": jnp.repeat(n, 4, axis=0), "charge": jnp.tile(colors, (len(n), 1))}

    @jax.jit
    def norm_and_energy(state, theta):
        c = x | {"link": jnp.tile(theta, (len(x["fermion"]), *[1] * theta.ndim))}
        weight = jnp.exp(jax.vmap(state.log_probability)(c))
        return jnp.sum(weight), weight @ local_value(H.sampled(), state, c) / jnp.sum(weight)

    norm, energy = norm_and_energy(state, theta)
    log_weight = jnp.log(norm)
    if not options or "hops" in options:
        np.testing.assert_allclose(log_weight, traced.log_probability(theta), atol=1e-12)
        np.testing.assert_allclose(energy, H.local(traced, theta), rtol=1e-10)

    network = state.params["network"]
    out = 0.1 * jax.random.normal(jax.random.key(4), network["out"].shape)
    params = state.params | {"network": network | {"out": out}}
    if "jumps" in params:
        params["jumps"] = jax.random.normal(jax.random.key(6), params["jumps"].shape)
    state = dataclasses.replace(state, params=params)
    g = group.random(jax.random.key(5), (lattice.n_sites,))
    i, j = lattice.links.T
    moved = group.multiply(group.multiply(g[i], theta), group.inverse(g[j]))
    norm, energy = norm_and_energy(state, theta)
    assert abs(jnp.log(norm) - log_weight) > 0.1  # the network has an effect
    np.testing.assert_allclose(norm_and_energy(state, moved), (norm, energy), rtol=1e-9)


@pytest.mark.parametrize(
    ("group", "sites", "options", "sets"),
    [
        (SU2(), (1, 2), {"moving": (1,)}, ((2, 0), (2, 1), (2, 3))),
        (SU3(), (0, 1, 2), {"moving": (1, 2)}, ((0, 1, 2), (0, 1, 3), (0, 2, 3))),
        (SU2(), (1, 2), {"starts": ((1, 2), (0, 3), (0, 2))}, ((1, 2), (0, 3), (0, 2))),
    ],
    ids=["SU2 one", "SU3 two", "SU2 starts"],
)
def test_moving_fermions_are_a_superposition_of_determinants(group, sites, options, sets):
    """Every term is the state with its sites fixed, up to the norms of the determinants, which depend on the links."""
    lattice = GaugeLattice((2, 2), group=group, staggered=group == SU3())
    colors = group.colors
    links, n = lattice.random(jax.random.key(3)), occupations(4 * colors, len(sites) * colors)

    def psi(sites, amplitudes=None, **options):
        """The wavefunction for all occupations, and the determinant of the overlaps of the orbitals."""
        traced = GaugeMatter(lattice, (sites,), degree=2).state(hopping=0.7, flux=0.4)
        backflow = GaugeBackflow(traced.matter, width=4, **options)
        params = backflow.state(traced).params
        out = params["network"]["out"]
        params["network"]["out"] = 0.1 * jax.random.normal(jax.random.key(4), out.shape)
        if options:
            params["moving"] = jnp.stack([amplitudes.real, amplitudes.imag])
        values = jax.vmap(lambda n: backflow.log_psi(params, {"link": links, "fermion": n}))(n)
        (F,) = traced.matter.frames(traced.params, links)
        return jnp.exp(values), jnp.linalg.det(F.conj().T @ F).real

    terms, norms = zip(*map(psi, sets), strict=True)
    amplitudes = jnp.array([0.3 + 0.1j, -0.5, 0.8j])
    expected = sum(phi * jnp.sqrt(norm) * term for phi, term, norm in zip(amplitudes, terms, norms, strict=True))
    expected /= jnp.sqrt(sum(norms) / len(norms))
    np.testing.assert_allclose(psi(sites, amplitudes, **options)[0], expected, atol=1e-10 * abs(expected).max())


@pytest.mark.parametrize(("group", "sites"), [(SU2(), (1,)), (SU3(), (1, 6))], ids=["SU2", "SU3"])
def test_backflow_in_three_dimensions(group, sites):
    """The norm at fixed links does not change under gauge transformations, and the energy starts at that of the traced state."""
    lattice, colors = GaugeLattice((2, 2, 2), group=group, staggered=True), group.colors
    traced = GaugeMatter(lattice, (sites,), degree=3, backflow=Smearing(1, 2)).state(flux=0.4)
    # The fermions reach every site, so no amplitude vanishes.
    traced = dataclasses.replace(traced, params=traced.params | {"g": jnp.array([[1.0, 0.7, 0.4, 0.3]])})
    state = GaugeBackflow(traced.matter, width=4, hops=2, moving=sites[-1:]).state(traced)
    theta = lattice.random(jax.random.key(3))
    if len(sites) == 1:
        n = occupations(lattice.n_sites * colors, colors)
    else:  # Full sites are singlets, so a gauge transformation does not mix these occupations with others.
        n = jnp.repeat(occupations(lattice.n_sites, len(sites)), colors, axis=1)

    def norm(state, theta):
        return jnp.sum(jnp.exp(jax.vmap(lambda n: state.log_probability({"link": theta, "fermion": n}))(n)))

    leaves, tree = jax.tree.flatten(state)
    keys = jax.random.split(jax.random.key(4), len(leaves))
    leaves = [v + 0.1 * jax.random.normal(k, v.shape) for v, k in zip(leaves, keys, strict=True)]
    general = jax.tree.unflatten(tree, leaves)
    g = group.random(jax.random.key(5), (lattice.n_sites,))
    i, j = lattice.links.T
    moved = group.multiply(group.multiply(g[i], theta), group.inverse(g[j]))
    np.testing.assert_allclose(norm(general, moved), norm(general, theta), rtol=1e-9)
    if len(sites) == 1:
        H = KogutSusskind(lattice, *map(jnp.asarray, (0.7, 1.1, 0.8, 0.3)), jnp.zeros(1))
        x = {"link": jnp.tile(theta, (len(n), 1, 1)), "fermion": n}
        weight = jnp.exp(jax.vmap(state.log_probability)(x))
        np.testing.assert_allclose(jnp.log(jnp.sum(weight)), traced.log_probability(theta), atol=1e-12)
        energy = weight @ local_value(H.sampled(), state, x) / jnp.sum(weight)
        np.testing.assert_allclose(energy, H.local(traced, theta), rtol=1e-10)


def test_hops_of_whole_sites_are_a_sum_of_determinants():
    """With one hop at most, and for both full sites moved."""
    lattice = GaugeLattice((2, 2), group=SU3(), staggered=True)
    links = lattice.random(jax.random.key(3))
    n = jnp.asarray(np.repeat([1, 0, 0, 1], 3))  # Sites 0 and 3 are full.
    amplitude = 0.4 - 0.7j

    def psi(sites, hops=0, amplitude=amplitude, **jumps):
        """The wavefunction times the norm of its determinant, with the columns in the order of `sites`."""
        traced = GaugeMatter(lattice, (sites,), degree=2).state(hopping=0.7, flux=0.4)
        backflow = GaugeBackflow(traced.matter, width=4, hops=hops, moving=(1,) if jumps else ())
        params = backflow.state(traced).params | jumps
        if hops:
            params["hops"] = params["hops"].at[:, 3, 0].set(jnp.array([amplitude.real, amplitude.imag]))
        (F,) = traced.matter.frames(traced.params, links)
        value = backflow.log_psi(params, {"link": links, "fermion": n})
        return jnp.exp(value) * jnp.sqrt(jnp.linalg.det(F.conj().T @ F).real)

    signs = {}
    for (i, j), sign in zip(lattice.links.tolist(), lattice.signs_of_hops, strict=True):
        signs.setdefault(frozenset((i, j)), []).append(sign)
    weight = lambda x, y: amplitude * sum(signs[frozenset((x, y))])
    # An exchange of two sites with three colors each changes the sign.
    expected = psi((1, 2))
    expected += weight(0, 1) * psi((0, 2)) - weight(3, 1) * psi((2, 3))
    expected += weight(3, 2) * psi((1, 3)) - weight(0, 2) * psi((0, 1))
    np.testing.assert_allclose(psi((1, 2), hops=1), expected, rtol=1e-10)
    expected += (weight(0, 1) * weight(3, 2) - weight(3, 1) * weight(0, 2)) * psi((0, 3))
    np.testing.assert_allclose(psi((1, 2), hops=2), expected, rtol=1e-10)
    # Only jumps from site 1 to the sites 0 and 3.
    jumps = jnp.array([[[0.3, 0.8]], [[-0.5, 0.2]]])
    expected = psi((1, 2)) + (0.3 - 0.5j) * psi((0, 2)) - (0.8 + 0.2j) * psi((2, 3))
    np.testing.assert_allclose(psi((1, 2), hops=1, amplitude=0j, jumps=jumps), expected, rtol=1e-10)


@pytest.mark.parametrize(("group", "shape", "extra"), [(SU3(), (4, 2), 1), (SU2(), (2, 2, 2), 0)], ids=["2D", "3D"])
def test_hopping_with_one_factorization_per_link(group, shape, extra):
    """All moves of a fermion together against one wavefunction for every move."""
    lattice = GaugeLattice(shape, group=group, staggered=True)
    even, odd = lattice.sublattices
    moving = tuple(map(int, even[:extra]))
    matter = GaugeMatter(lattice, (tuple(sorted([*map(int, odd), *moving])),), degree=3)
    state = GaugeBackflow(matter, width=4, hops=2, moving=moving).state(matter.state(hopping=1.0))
    leaves, tree = jax.tree.flatten(state.params)
    keys = jax.random.split(jax.random.key(0), len(leaves))
    leaves = [v + 0.1 * jax.random.normal(k, v.shape) for k, v in zip(keys, leaves, strict=True)]
    state = dataclasses.replace(state, params=jax.tree.unflatten(tree, leaves))
    n = jnp.arange(lattice.n_sites * group.colors) < group.colors * len(matter.occupied[0])
    c = {
        "link": group.random(jax.random.key(1), (lattice.n_links,)),
        "fermion": jax.random.permutation(jax.random.key(2), n.astype(int)),
    }
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (1.0, 1.0, 0.7, 0.1)), jnp.zeros(1)).sampled()[1]
    U = H.amplitude(H.params, c)
    moved, elements = Hopping(U, H.bonds).connected(c["fermion"])
    here = state.log_psi(state.params, c)
    ratios = jax.vmap(lambda n: jnp.exp(state.log_psi(state.params, {**c, "fermion": n}) - here))(moved)
    np.testing.assert_allclose(H.local(state, c), elements @ ratios, rtol=1e-9)


def test_moving_fermions_at_a_zero_of_the_wavefunction():
    """Orbitals with one hop from the fixed site 0 vanish at the site across the plaquette."""
    lattice = GaugeLattice((4, 4), group=SU2())
    traced = GaugeMatter(lattice, ((0, 1),), degree=1).state()
    state = GaugeBackflow(traced.matter, width=4, moving=(1,)).state(traced)
    links = lattice.random(jax.random.key(3))
    far = jnp.zeros(32, int).at[jnp.array([20, 21, 22, 23])].set(1)
    assert state.log_psi(state.params, {"link": links, "fermion": far}).real == -jnp.inf


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6])
def test_small_determinants_and_their_derivatives_where_two_singular_values_vanish(n):
    r"""At $M=\mathrm{diag}(D,0,0)$ the second derivative of $\det(M+tA)$ is $2\det D\det A_{22}$."""
    rng = np.random.default_rng(n)
    A, *bases = rng.normal(size=(3, n, n)) + 1j * rng.normal(size=(3, n, n))
    Q, P = (np.linalg.qr(v)[0] for v in bases)
    D = np.arange(1.0, n + 1) * (np.arange(n) < n - 2)
    line = lambda t: _small_det(Q @ (jnp.diag(D) + t * A) @ P)
    phase = np.linalg.det(Q) * np.linalg.det(P)
    np.testing.assert_allclose(line(1.0), phase * np.linalg.det(np.diag(D) + A), rtol=1e-12)
    slope = lambda t: jax.jvp(line, (t,), (1.0,))[1]
    first, second = jax.jvp(slope, (0.0,), (1.0,))
    np.testing.assert_allclose(first, 0, atol=1e-12)
    np.testing.assert_allclose(second, 2 * phase * np.prod(D[: n - 2]) * np.linalg.det(A[n - 2 :, n - 2 :]), rtol=1e-12)


def test_static_charges_where_one_determinant_vanishes():
    """Without hops, a determinant that starts at the first charge has a row of zeros if the second charge needs its start."""
    lattice = GaugeLattice((2, 2), group=SU2())
    traced = GaugeMatter(lattice, ((1, 2),), degree=0).state()
    state = GaugeBackflow(traced.matter, width=4, charges=(0, 1), determinants=2).state(traced)
    c = {
        "link": lattice.random(jax.random.key(3)),
        "fermion": jnp.array([1, 0, 1, 0, 1, 1, 0, 0]),
        "charge": jnp.array([0, 1, 0, 1]),
    }
    value, slopes = jax.value_and_grad(lambda p: state.log_psi(p, c).real)(state.params)
    assert jnp.isfinite(value)
    assert all(jnp.all(jnp.isfinite(v)) for v in jax.tree.leaves(slopes))


def gaussian(width, x):
    return -width * jnp.sum(x**2)


def pairing(params, x):
    a = params * (1 + 1j * x[0])
    return a - a.T


def test_paired_state_factor_and_refusals():
    a = jax.random.normal(jax.random.key(0), (4, 4))
    state = Conditional(Amplitude(jnp.asarray(0.5), gaussian), PairTarget(), a, pairing)
    x = jnp.array([0.4])
    norm = 1.0  # the vacuum
    for pairs in (1, 2):
        joint = mc.sample_both(state, x="x", pairs=pairs)
        n = occupations(4, 2 * pairs)
        ps = jax.vmap(joint.log_probability)({"x": jnp.tile(x, (len(n), 1)), "fermion": n})
        norm += jnp.sum(jnp.exp(ps - state.control.log_probability(x)))
    overlap = state.log_probability(x) - state.control.log_probability(x)
    np.testing.assert_allclose(jnp.log(norm), overlap, rtol=1e-12)

    c = {"x": x, "fermion": jnp.array([1, 0, 1, 0])}
    factor = lambda q, c: q * c["x"][0] * c["fermion"][0]
    dressed = mc.sample_both(state, x="x", pairs=1, factor=factor, params=jnp.asarray(2.0))
    plain = mc.sample_both(state, x="x", pairs=1)
    np.testing.assert_allclose(dressed.log_probability(c) - plain.log_probability(c), 1.6)

    with pytest.raises(ValueError, match="pairs"):
        mc.sample_both(state)
    with pytest.raises(TypeError, match="FermiGibbs"):
        mc.sample_both(Conditional(state.control, FermiGibbs(jnp.eye(2)), a, pairing))


def polaron(params, n):
    """Displacement and squeezing of two oscillators that depend on the occupations in a nonlinear way."""
    s = 2.0 * n - 1
    return jnp.tanh(params["mean"] @ s), jnp.eye(2) + 0.3 * jnp.outer(jnp.tanh(params["root"] @ s), s)


def test_mean_over_coordinates_is_wicks_theorem_for_bosons():
    """One electron on two sites with an oscillator on each: energy with the coordinates traced, and on a grid."""
    key = jax.random.key(0)
    params = {k: jax.random.normal(j, (2, 2)) for k, j in zip(("mean", "root"), jax.random.split(key), strict=True)}
    control = Amplitude(jnp.array([0.3, -0.2]), lambda q, n: q @ n)
    state = Conditional(control, SqueezedTarget(), params, polaron)
    bonds, t = jnp.array([[0, 1], [1, 0]]), jnp.full(2, -0.7)
    H = (
        Hopping(t, bonds),
        Diagonal(lambda n, m: jnp.sum(m["xx"] + m["pp"] - 2) / 4 + 0.6 * m["x"] @ n),
    )
    n = jnp.array([[1, 0], [0, 1]])
    p = jnp.exp(jax.vmap(state.log_probability)(n))
    traced = p @ local_value(H, state, n) / jnp.sum(p)

    joint = mc.sample_both(state, on="phonon", x="fermion")
    H = (
        mc.hopping(bonds, lambda t, c: t, t),
        Kinetic(jnp.ones(2), lambda c, s: {**c, "phonon": c["phonon"] + s}),
        Diagonal(lambda c, m: jnp.sum(c["phonon"] ** 2 - 2) / 4 + 0.6 * c["phonon"] @ c["fermion"]),
    )
    line = jnp.linspace(-12, 12, 81)
    q = jnp.stack(jnp.meshgrid(line, line, indexing="ij"), -1).reshape(-1, 2)
    x = {"fermion": jnp.repeat(n, len(q), axis=0), "phonon": jnp.tile(q, (2, 1))}
    weight = jnp.exp(jax.vmap(joint.log_probability)(x))
    np.testing.assert_allclose(jnp.sum(weight) * (line[1] - line[0]) ** 2, jnp.sum(p), rtol=1e-10)
    np.testing.assert_allclose(weight @ local_value(H, joint, x) / jnp.sum(weight), traced, rtol=1e-9)

    # A backflow that shifts the scaled coordinates by a constant moves the mean.
    moved = mc.sample_both(state, on="phonon", x="fermion", backflow=lambda u, c, y: u, params=jnp.array([0.5, 0.1]))
    c = {"fermion": n[0], "phonon": q[3000]}
    mean, root = polaron(params, n[0])
    expected = SqueezedTarget.log_amplitude((mean - jnp.linalg.solve(root.mT, moved.params["network"]), root), q[3000])
    np.testing.assert_allclose(moved.log_psi(moved.params, c), control.log_psi(control.params, n[0]) + expected)
