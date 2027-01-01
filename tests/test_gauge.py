"""U(1), SU(2) and SU(3) gauge theory with fermions against exact energies, and gauge invariance on a torus."""

import dataclasses
import itertools
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
import scipy.sparse as sp
from gaussianx.geometry import forward_laplacian
from gaussianx.operator.local import Kinetic
from gaussianx.vqs.conditional import Amplitude
from scipy.sparse.linalg import eigsh

import mcgaussianx as mc
from mcgaussianx.gauge import (
    SU2,
    SU3,
    U1,
    GaugeLattice,
    GaugeMatter,
    GaussianPEPS,
    GaussianPEPSSweep,
    KogutSusskind,
    Smearing,
    color_charge,
    laplacian,
    link_moves,
    mesons,
    one_body,
    rotate,
    spin_correlations,
    structure_factor,
    twist,
)
from mcgaussianx.gauge.matter import covariant_orbitals, log_det, orbitals_from_sites, solve_and_det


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


@pytest.mark.parametrize(("group", "casimir"), [(SU2(), 3 / 4), (SU3(), 4 / 3)], ids=["SU2", "SU3"])
def test_quarks_on_one_link(group, casimir):
    """Two sites, where every color hops independently and the link is neutral if none or all of them did."""
    lattice, colors = GaugeLattice((2, 1), periodic=False, group=group), group.colors
    state = GaugeMatter(lattice, ((1,),), degree=1).state(hopping=1.3)
    g2, t, mass = 0.7, 0.9, 0.4
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (g2, 1.0, t, mass)), jnp.zeros(1))
    c, s = np.cos(np.arctan(1.3 / 4)), np.sin(np.arctan(1.3 / 4))
    charged = colors * (c * s) ** 2
    exact = g2 / 2 * casimir * charged - 2 * colors * t * c * s + colors * mass * (s**2 - c**2)
    links = lattice.random(jax.random.key(0), (3,))
    np.testing.assert_allclose(jax.vmap(H.local, (None, 0))(state, links), exact, rtol=1e-12)


def characters(group, size=15):
    """Casimir operator of the irreducible representations, and the multiplication of characters by Re tr U / N."""
    if group == SU2():
        j = np.arange(2 * size) / 2
        return j * (j + 1), (np.eye(2 * size, k=1) + np.eye(2 * size, k=-1)) / 2
    p, q = (v.ravel() for v in np.indices((size, size)))
    times = sum((p[:, None] == p + a) & (q[:, None] == q + b) for a, b in ((1, 0), (-1, 1), (0, -1)))
    return (p**2 + q**2 + p * q) / 3 + p + q, (times + times.T) / 6


@pytest.mark.parametrize(("group", "move"), [(SU2(), mc.sphere(1.0)), (SU3(), rotate(SU3()))], ids=["SU2", "SU3"])
def test_plaquette_without_fermions(group, move):
    """The levels of one plaquette follow from the characters of the group."""
    lattice, g2, magnetic = GaugeLattice((2, 2), periodic=False, group=group), 1.0, 2.0
    casimir, trace = characters(group)
    exact = np.linalg.eigvalsh(np.diag(2 * g2 * casimir + magnetic) - magnetic * trace)[0]
    state = GaugeMatter(lattice, ()).state()
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (g2, magnetic, 0.0, 0.0)), jnp.zeros(0))
    sampler = mc.Metropolis([mc.Block(move, repeat=16)])
    chains = sampler.warmup(
        state, sampler.init(jax.random.key(0), state, lattice.random(jax.random.key(1), (256,))), 100
    )
    state, chains, history = mc.minimize(
        state, (H,), sampler, chains, optax.sgd(0.1), steps=100, draws=2, natural=True, shift=1e-2, chunk=128
    )
    assert abs(history.value[-40:].mean() / exact - 1) < 0.005


@pytest.mark.parametrize("shape", [(4, 2), (2, 2, 2)], ids=["2D", "3D"])
def test_su2_gauge_invariance_on_a_torus(shape):
    lattice = GaugeLattice(shape, group=SU2())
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


@pytest.mark.parametrize("shape", [(4, 2), (2, 2, 2)], ids=["2D", "3D"])
@pytest.mark.parametrize("group", [U1(), SU2(), SU3()], ids=["U1", "SU2", "SU3"])
def test_smeared_links_keep_the_gauge_symmetry(group, shape):
    lattice = GaugeLattice(shape, group=group, staggered=group == SU3())
    matter = GaugeMatter(lattice, ((1, 2, 5, 6),), degree=3, backflow=Smearing(2, 3), dressing=Smearing(1, 0))
    state = matter.state(hopping=0.6, flux=0.3, key=jax.random.key(1))
    leaves, tree = jax.tree.flatten(state)
    keys = jax.random.split(jax.random.key(2), len(leaves))
    leaves = [v + 0.2 * jax.random.normal(k, v.shape) for v, k in zip(leaves, keys, strict=True)]
    state = jax.tree.unflatten(tree, leaves)
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (0.7, 1.1, 1.0, 0.2)), jnp.zeros(1))
    links = lattice.random(jax.random.key(3))
    V = group.random(jax.random.key(4), (lattice.n_sites,))
    i, j = lattice.links.T
    rotate = lambda u: group.multiply(group.multiply(V[i], u), group.inverse(V[j]))
    smear = lambda u: matter.backflow(state.params["links"], lattice, u)
    assert abs(smear(links) - links).max() > 1e-2
    np.testing.assert_allclose(group.matrix(smear(rotate(links))), group.matrix(rotate(smear(links))), atol=1e-10)
    energy = H.densities(state, links)
    for name, value in H.densities(state, rotate(links)).items():
        np.testing.assert_allclose(jnp.sum(value), jnp.sum(energy[name]), rtol=1e-9)
    if group == U1():
        kinetic = Kinetic(0.7 / 2 * jnp.ones(lattice.n_links)).local(state, links)
        np.testing.assert_allclose(energy["electric"], kinetic, rtol=1e-9)


def test_moves_between_flux_sectors():
    lattice = GaugeLattice((4, 6))
    links = lattice.random(jax.random.key(0))
    flux = lambda u: jnp.angle(lattice.plaquette_traces(u))
    moved = flux(links + lattice.flux_quanta[5]) - flux(links)
    np.testing.assert_allclose(jnp.exp(1j * moved), np.exp(2j * np.pi / 24), atol=1e-10)
    for k, cut in enumerate(lattice.cuts):
        np.testing.assert_allclose(
            lattice.plaquette_traces(links + 0.7 * cut), lattice.plaquette_traces(links), atol=1e-12
        )
        ratio = lattice.line_traces(links + 0.7 * cut) / lattice.line_traces(links)
        np.testing.assert_allclose(ratio, np.where(np.arange(2) == k, np.exp(0.7j), 1), atol=1e-12)

    # The center of SU(2) does the same with signs, and every combination of the two lines is reached.
    quaternions = GaugeLattice((4, 6), group=SU2())
    links = quaternions.random(jax.random.key(1))
    draws = jax.vmap(lambda k: mc.reflect(quaternions.cuts).propose(k, links, 1.0, None)[0])(
        jax.random.split(jax.random.key(2), 64)
    )
    np.testing.assert_allclose(
        jax.vmap(quaternions.plaquette_traces)(draws),
        jnp.tile(quaternions.plaquette_traces(links), (64, 1)),
        atol=1e-12,
    )
    ratio = jax.vmap(quaternions.line_traces)(draws) / quaternions.line_traces(links)
    assert {tuple(r) for r in np.round(np.asarray(ratio)).astype(int)} == {(1, 1), (1, -1), (-1, 1), (-1, -1)}

    # Neither a jump nor a common angle changes a weight that depends on the total flux and the lines only through their period.
    state = GaugeMatter(lattice, ((1,),), degree=0).state(flux=2.0)
    moves = mc.translate(period=2 * np.pi, single=True), mc.shift(lattice.flux_quanta, period=2 * np.pi)
    sector = lambda s, u: jnp.round(jnp.sum(flux(u)) / (2 * np.pi))
    counts = []
    for start in (jnp.zeros((64, lattice.n_links)), lattice.random(jax.random.key(5), (64,))):
        sampler = mc.Metropolis([mc.Block(moves[0], repeat=lattice.n_links), mc.Block(moves[1], repeat=8)])
        chains = sampler.warmup(state, sampler.init(jax.random.key(0), state, start), 100)
        chains, value = sampler.run(state, chains, 200, observe=sector)
        counts.append(mc.estimate(value**2))
    cold, hot = counts
    assert cold.mean > 0.02
    assert abs(cold.mean - hot.mean) < 4 * np.hypot(cold.error, hot.error)


@pytest.mark.parametrize(
    ("group", "canted", "shape"),
    [*itertools.product((U1(), SU2(), SU3()), (False, True), [(2, 4)]), (SU2(), False, (2, 2, 2))],
)
def test_electric_energy_with_and_without_low_rank(group, canted, shape):
    """The formula for one moving block agrees with derivatives of all orbitals, for two different states."""
    from mcgaussianx.gauge import electric

    lattice = GaugeLattice(shape, group=group, staggered=group == SU3())
    odd, even = (tuple(int(x) for x in np.flatnonzero(lattice.signs == s)) for s in (-1, 1))
    matter = GaugeMatter(lattice, (odd, even), degree=5, canted=canted)
    keys = jax.random.split(jax.random.key(3))
    draw = lambda key: (
        matter.state(hopping=0.0, cant=0.3).params
        | {"g": jax.random.normal(key, (2, 2, 6) if canted else (2, 6), complex)}
    )
    bra, ket = (dataclasses.replace(matter.state(), params=draw(key)) for key in keys)
    theta = lattice.random(jax.random.key(4), (1,))[0]
    for a, b in ((bra, ket), (ket, ket)):
        low_rank, dense = (jax.jit(f)(a, b, theta) for f in (electric._local, electric._dense))
        # Per determinant: the first derivative along every direction, and the sum of the second ones.
        jax.tree.map(lambda x, y: np.testing.assert_allclose(x, y, atol=1e-10), low_rank, dense)


@pytest.mark.parametrize("group", [U1(), SU2()], ids=["U1", "SU2"])
def test_canted_states_contain_the_others_and_keep_the_gauge_symmetry(group):
    lattice = GaugeLattice((2, 4), group=group)
    sublattices = tuple(tuple(int(x) for x in np.flatnonzero(lattice.signs == s)) for s in (1, -1))
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (0.7, 1.1, 1.0, 0.2)), jnp.array([-0.5, 0.5]))
    plain, canted = (GaugeMatter(lattice, sublattices, 3, canted=c).state(cant=0.2) for c in (False, True))
    theta = lattice.random(jax.random.key(1))

    polynomials = jax.random.normal(jax.random.key(2), (2, 4))
    one = dataclasses.replace(plain, params=plain.params | {"g": polynomials})
    two = dataclasses.replace(canted, params=canted.params | {"g": jnp.eye(2)[:, :, None] * polynomials})
    jax.tree.map(
        lambda x, y: np.testing.assert_allclose(x, y, atol=1e-10), H.densities(one, theta), H.densities(two, theta)
    )

    mixed = dataclasses.replace(canted, params=canted.params | {"g": jax.random.normal(jax.random.key(3), (2, 2, 4))})
    g = group.random(jax.random.key(4), (lattice.n_sites,))
    i, j = lattice.links.T
    moved = group.multiply(group.multiply(g[i], theta), group.inverse(g[j]))
    np.testing.assert_allclose(H.local(mixed, moved), H.local(mixed, theta), rtol=1e-9)


def test_correlations_against_all_occupations():
    """Densities follow from the probabilities of all occupations, and a string of one link is a hop."""
    lattice = GaugeLattice((2, 2), group=SU2())
    odd = tuple(int(x) for x in np.flatnonzero(lattice.signs < 0))
    state = GaugeMatter(lattice, (odd,), 3).state(hopping=1.0)
    theta = lattice.random(jax.random.key(0))
    G, (W,) = one_body(state, theta), state.map(state.params, theta)
    rows = np.array(list(itertools.combinations(range(8), 4)))
    p = abs(np.linalg.det(np.asarray(W)[rows])) ** 2
    n = np.zeros((len(rows), 8))
    np.put_along_axis(n, rows, 1, axis=1)
    n = n.reshape(-1, 4, 2).sum(-1)
    np.testing.assert_allclose(color_charge(G)[0], p @ (3 / 4 * n * (2 - n)), atol=1e-12)
    total = n @ lattice.signs
    variance = p @ total**2 - (p @ total) ** 2
    np.testing.assert_allclose(structure_factor(G, lattice.signs)[0], variance / 4, atol=1e-12)
    H = KogutSusskind(lattice, *(jnp.asarray(v) for v in (1.0, 1.0, 0.7, 0.5)), jnp.zeros(1))
    hop = -2 * 0.7 * mesons(lattice, theta, G, 1)[0].real
    np.testing.assert_allclose(hop.ravel(), H.densities(state, theta)["hopping"].real, atol=1e-12)


@pytest.mark.parametrize("dimension", [2, 3])
@pytest.mark.parametrize("group", [U1(), SU2()], ids=["U1", "SU2"])
def test_a_periodic_configuration_has_the_same_couplings_on_a_larger_lattice(group, dimension):
    """Links repeated along every axis see every coupling as often per plaquette as on the smaller lattice."""
    small, large = (GaugeMatter(GaugeLattice((n,) * dimension, group=group), ((0,),), 0) for n in (4, 8))
    params = small.state(flux=0.3).control.params
    key = jax.random.key(1)
    params["loops"] = jax.tree.map(lambda v: jax.random.normal(key, v.shape), params["loops"])
    params["loops"] = {k: p | {"line": 0 * p["line"]} for k, p in params["loops"].items()}
    links = small.lattice.random(key)
    grid = links.reshape(dimension, *small.lattice.shape, *group.link_shape)
    repeated = jnp.tile(grid, (1, *(2,) * dimension) + (1,) * len(group.link_shape)).reshape(-1, *group.link_shape)
    value = large.log_loops(large.enlarged(params, small), repeated)
    np.testing.assert_allclose(value, 2**dimension * small.log_loops(params, links), rtol=1e-12)


@pytest.mark.parametrize("shape", [(4, 2), (4, 2, 3)], ids=["2D", "3D"])
@pytest.mark.parametrize("group", [U1(), SU2()], ids=["U1", "SU2"])
def test_uniform_flux(group, shape):
    lattice = GaugeLattice(shape, group=group)
    for sign in (1, -1):
        np.testing.assert_allclose(lattice.plaquette_traces(lattice.uniform(sign)), sign, atol=1e-12)


def test_staggered_signs_are_a_uniform_flux():
    """Signs in the hopping give the same local energy as links with the product -1, apart from the plaquettes."""
    plain, staggered = (GaugeLattice((4, 2), group=SU2(), staggered=s) for s in (False, True))
    links = plain.random(jax.random.key(0))
    flux = SU2().multiply(links, plain.uniform(-1))
    np.testing.assert_allclose(plain.plaquette_traces(flux), -plain.plaquette_traces(links), atol=1e-12)
    np.testing.assert_allclose(staggered.hopping(links), plain.hopping(flux), atol=1e-12)


@pytest.mark.parametrize("shape", [(4, 2), (2, 2, 2)], ids=["2D", "3D"])
def test_the_center_of_su3(shape):
    """Every combination of the closed lines is reached, and no plaquette changes."""
    lattice = GaugeLattice(shape, group=SU3())
    links = lattice.random(jax.random.key(1))
    draws = jax.vmap(lambda k: twist(lattice).propose(k, links, 1.0, None)[0])(jax.random.split(jax.random.key(2), 256))
    plaquettes = lattice.plaquette_traces(links)
    np.testing.assert_allclose(jax.vmap(lattice.plaquette_traces)(draws), jnp.tile(plaquettes, (256, 1)), atol=1e-12)
    ratio = jax.vmap(lattice.line_traces)(draws) / lattice.line_traces(links)
    k = np.angle(ratio) * 3 / (2 * np.pi)
    np.testing.assert_allclose(k, np.round(k), atol=1e-10)
    assert len({tuple(r) for r in np.round(k).astype(int) % 3}) == 3 ** len(shape)


@pytest.mark.parametrize(("group", "shape", "extra"), [(SU3(), (4, 2), 0), (SU3(), (4, 2), 1), (SU2(), (2, 2, 2), 2)])
def test_norm_of_a_full_sublattice_and_more_sites(group, shape, extra):
    """The derivatives from one diagonalization against those of the overlaps of all orbitals."""
    lattice = GaugeLattice(shape, group=group, staggered=True)
    even, odd = lattice.sublattices
    matter = GaugeMatter(lattice, (tuple(map(int, sorted([*odd, *even[:extra]]))),), degree=5)
    params = {**matter.state().params, "g": jnp.array([[1.0, 0.7, -0.4, 0.3, 0.2, -0.1]])}
    links = group.random(jax.random.key(0), (lattice.n_links,))
    directions = jax.random.normal(jax.random.key(1), (4, lattice.n_links, group.dimension))

    def overlaps(params, links):
        (F,) = matter.frames(params, links)
        return log_det(F.conj().T @ F)

    results = []
    for f in (matter.log_norm, overlaps):
        along = lambda e, f=f: f(params, group.displace(links, jnp.tensordot(e, directions, 1)))
        slopes = jax.grad(lambda g, f=f: f({**params, "g": g}, links))(params["g"])
        results.append((*forward_laplacian(along, jnp.zeros(4), jnp.ones(4)), slopes))
    jax.tree.map(partial(np.testing.assert_allclose, atol=1e-10), *results)


def test_orbitals_and_determinant_with_fewer_operations():
    """The orbitals by sublattices are those of all sites, and `solve_and_det` has the first two derivatives."""
    lattice = GaugeLattice((2, 4), group=SU2(), staggered=True)
    key = jax.random.key(3)
    hop = lattice.hop(lattice.random(key))
    size = 2 * lattice.n_sites
    for modes, columns in (([5, 0, 3], slice(None)), ([5, 0, 3], np.array([2, 0, 0, 1])), ([], slice(None))):
        modes = np.array(modes, int)
        n = len(np.arange(len(modes))[columns])
        for shape in ((5,), (5, 1, n), (5, size, n)):
            c = jax.random.normal(key, shape)
            expected = covariant_orbitals(c, hop, lattice.bound, jnp.eye(size, dtype=complex)[:, modes], columns)
            np.testing.assert_allclose(
                orbitals_from_sites(c, hop, lattice, modes, complex, columns), expected, atol=1e-12
            )

    A, B, C, D = jax.random.normal(key, (4, 5, 5))

    def combined(solve, t):
        M = A + t * B + 1j * (C + t * D)
        solved, phase, log = solve(M, M[:, :2] * jnp.cos(t))
        return (jnp.sum(solved**3) * phase * jnp.exp(log)).real

    def direct(M, right):
        return jnp.linalg.solve(M, right), *jnp.linalg.slogdet(M)

    new, exact = partial(combined, solve_and_det), partial(combined, direct)
    for _ in range(3):
        np.testing.assert_allclose(new(0.3), exact(0.3), rtol=1e-10)
        new, exact = jax.grad(new), jax.grad(exact)


def test_wilson_loops():
    """Loops 1x1 are the plaquettes, all loops are gauge invariant, and links in the center have known loops."""
    lattice = GaugeLattice((4, 4, 2), group=SU2())
    theta = lattice.random(jax.random.key(0))
    np.testing.assert_allclose(lattice.wilson_loops(theta, 1, 1).ravel(), lattice.plaquette_traces(theta), atol=1e-12)
    g = SU2().random(jax.random.key(1), (lattice.n_sites,))
    x, y = lattice.links.T
    turned = SU2().multiply(SU2().multiply(g[x], theta), SU2().inverse(g[y]))
    np.testing.assert_allclose(lattice.wilson_loops(turned, 1, 2), lattice.wilson_loops(theta, 1, 2), atol=1e-12)
    flux = lattice.uniform(-1)
    np.testing.assert_allclose(lattice.wilson_loops(flux, 1, 1), -1, atol=1e-12)
    np.testing.assert_allclose(lattice.wilson_loops(flux, 1, 2), 1, atol=1e-12)


def test_spin_correlations():
    """A Neel state, and two species in the same orbitals, which form a singlet for every configuration of the links."""
    lattice = GaugeLattice((4, 4))
    odd, even = (tuple(int(x) for x in np.flatnonzero(lattice.signs == s)) for s in (-1, 1))
    theta = lattice.random(jax.random.key(0))
    neel = spin_correlations(one_body(GaugeMatter(lattice, (odd, even), 3).state(hopping=0.0), theta))
    np.testing.assert_allclose(neel, np.outer(lattice.signs, lattice.signs) / 2 + np.eye(16), atol=1e-12)
    singlet = spin_correlations(one_body(GaugeMatter(lattice, (odd, odd), 3).state(hopping=1.0), theta))
    assert abs(singlet[0, 1]) > 1e-3
    np.testing.assert_allclose(singlet.sum(1), 0, atol=1e-12)


@pytest.mark.parametrize("group", [U1(), SU2()], ids=["U1", "SU2"])
def test_gaussian_peps(group):
    """The determinant is gauge invariant, and the low-rank derivatives and sweeps agree with the whole one."""
    lattice = GaugeLattice((2, 4), group=group)
    peps = GaussianPEPS(lattice, copies=2)
    state = peps.state(key=jax.random.key(0))
    links, g = lattice.random(jax.random.key(1)), group.random(jax.random.key(2), (lattice.n_sites,))
    x, y = lattice.links.T
    turned = group.multiply(group.multiply(g[x], links), group.inverse(g[y]))
    value = state.log_probability(links)
    np.testing.assert_allclose(state.log_probability(turned), value, atol=1e-10)
    # Not a bound method of the PEPS, so that `laplacian` differentiates the whole determinant.
    general = Amplitude(state.params, lambda params, theta: peps.log_psi(params, theta))
    np.testing.assert_allclose(laplacian(state, links, lattice), laplacian(general, links, lattice), rtol=1e-9)
    sweep = GaussianPEPSSweep(link_moves(lattice)[0], 2)
    moved, log_p, rate = sweep.advance(state, jnp.asarray(0.5), links, value, jax.random.key(3))
    assert rate > 0
    np.testing.assert_allclose(log_p, state.log_probability(moved), atol=1e-9)


def test_gaussian_peps_prefers_no_flux():
    """The first state is more likely with all plaquettes at 1 than at -1."""
    lattice = GaugeLattice((4, 4))
    state = GaussianPEPS(lattice).state(0.3)
    ordered, flux = (state.log_probability(lattice.uniform(sign)) for sign in (1, -1))
    assert ordered > flux
