"""Local terms of a rotated Hubbard model against dense matrices."""

import gaussianx as ng
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from mcgaussianx.unitary import commutator, connected_states, local_terms, rotate, sum_images

nk = pytest.importorskip("netket")
jax.config.update("jax_enable_x64", True)

SHAPE, N, U, ANGLE = (4, 2), 8, 8.0, -0.08


def dense(connected, space):
    states = np.asarray(space.all_states(), float)
    y, element = jax.lax.map(connected, jnp.asarray(states), batch_size=64)
    column = np.asarray(space.states_to_numbers(np.asarray(y).reshape(-1, 2 * N))).reshape(element.shape)
    out = np.zeros((len(states), len(states)), complex)
    np.add.at(out, (np.arange(len(states))[:, None], column), np.asarray(element))
    return out


def test_rotated_hamiltonian():
    from mcgaussianx.netket import fermions

    space, lattice = fermions(N, 3, 3), ng.lattice.Lattice.rectangular(SHAPE)
    images = [np.concatenate((p, p + N)) for p in (np.asarray(lattice.translate(tuple(c))) for c in lattice.cells)]
    # Complex hopping along the first direction distinguishes H(x,y) from H(y,x).
    one_site = {((s, 1), (images[2][s], 0)): -np.exp(0.3j) for s in (0, N)}
    one_site |= {((images[2][s], 1), (s, 0)): -np.exp(-0.3j) for s in (0, N)}
    one_site |= {((s, 1), (images[1][s], 0)): -1.0 for s in (0, N)}
    one_site[(0, 1), (0, 0), (N, 1), (N, 0)] = U
    words = {tuple((int(p[k]), d) for k, d in word): v for p in images for word, v in one_site.items()}
    H = nk.operator.FermionOperator2nd(space, list(words), list(words.values())).to_dense()
    np.testing.assert_allclose(H, H.conj().T)

    terms = local_terms(words)
    doublons = {(0, 0, 1 << i | 1 << i + N): 1.0 for i in range(N)}
    S = commutator(doublons, terms)
    states = np.asarray(space.all_states())
    number = np.sum(states[:, :N] * states[:, N:], 1)
    s = np.subtract.outer(number, number) * H
    exact, term = H, H
    for k in (1, 2):
        term = (term @ s - s @ term) * ANGLE / k
        exact = exact + term

    rotated = rotate(terms, S, ANGLE, order=2)
    np.testing.assert_allclose(dense(connected_states(rotated, 2 * N), space), exact, atol=1e-10)

    # The terms of one site and their translates give the same operator.
    summed = sum_images(rotate(local_terms(one_site), S, ANGLE, order=2), images)
    assert max(abs(summed.get(t, 0) - rotated.get(t, 0)) for t in summed | rotated) < 1e-7

    # Drawn states leave the sum over a row unbiased.
    error = (dense(connected_states(rotated, 2 * N, largest=20, drawn=20), space) - exact).sum(1).real
    assert error.std() > 0.01
    assert abs(error.mean()) < 5 * error.std() / len(error) ** 0.5
