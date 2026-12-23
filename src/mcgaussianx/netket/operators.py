"""Hilbert spaces and Hamiltonians for NetKet."""

from functools import reduce
from typing import Any

import netket as nk
import numpy as np
from gaussianx.operator import normal_form


def fermions(n_sites: int, down: int, up: int) -> Any:
    """NetKet space of spinful fermions at fixed populations, down orbitals first."""
    # NetKet orders the spin projections from -1/2 to +1/2.
    return nk.hilbert.SpinOrbitalFermions(n_sites, s=0.5, n_fermions_per_spin=(down, up))


def _dtype(coefficients) -> type:
    return complex if any(np.iscomplexobj(c) and np.any(np.imag(c)) for c in coefficients) else float


def _spin_terms(spin: normal_form.SpinCanonical):
    """Yield `(sites, single-site matrices, coefficient)`, matrices in highest-weight-first order."""
    if spin.factor_terms is not None:
        yield from spin.factor_terms
        return
    S = normal_form.local_spin_matrices(spin.spin, pauli=spin.pauli)
    for i, a in np.argwhere(spin.h_field):
        yield (int(i),), (S[a],), -spin.h_field[i, a]
    for i, j, a, b in np.argwhere(spin.j_coupling):
        if i < j:
            yield (int(i), int(j)), (S[a], S[b]), -spin.j_coupling[i, j, a, b]


def to_netket(op: Any, hilbert: Any) -> Any:
    r"""Convert a fermionic or spin operator to a JAX operator on a NetKet space.

    Parameters
    ----------
    op : Hubbard, QuadraticFermion, SpinHamiltonian, OperatorSum or OperatorWord
        Any operator accepted by `operator.normal_form`. Fermion modes keep their index,
        down before up; build the space with `fermions` for a spinful model.
    hilbert : netket.hilbert.SpinOrbitalFermions or netket.hilbert.Spin
        Space on which the operator acts.
    """
    if normal_form.classify_operator(op) == "fermion":
        c = normal_form.canonicalize_fermion(op, n_modes=hilbert.size)
        terms = [(((i, 1), (j, 0)), v) for i, j, v in c.one_body]
        terms += [(((i, 1), (j, 1)), v) for i, j, v in c.pair_create]
        terms += [(((i, 0), (j, 0)), v) for i, j, v in c.pair_annihilate]
        terms += [(((i, 1), (i, 0), (j, 1), (j, 0)), v) for i, j, v in c.density_density]
        terms += [(((i, 1), (j, 0), (k, 1), (l, 0)), v) for i, j, k, l, v in c.bilinear_products]
        terms += [(((i, 1), (j, 1), (k, 0), (l, 0)), v) for i, j, k, l, v in c.two_body_normal]
        weights = [v for _, v in terms]
        out = nk.operator.FermionOperator2nd(
            hilbert, [t for t, _ in terms], weights, constant=c.constant, dtype=_dtype([*weights, c.constant])
        )
        if c.pair_create or c.pair_annihilate or hilbert.n_fermions is None:
            return out.to_jax_operator()
        conserving = nk.experimental.operator
        # These generate only the hops allowed by the populations.
        if hilbert.spin is None:
            return conserving.ParticleNumberConservingFermioperator2nd.from_fermionoperator2nd(out)
        return conserving.ParticleNumberAndSpinConservingFermioperator2nd.from_fermionoperator2nd(out)
    spin = normal_form.canonicalize_spin(op, n_sites=hilbert.size)
    order = np.argsort(-np.asarray(hilbert.local_states))
    if len(order) != round(2 * spin.spin + 1):
        raise ValueError(f"The operator has spin {spin.spin}, the space has {len(order)} states per site.")
    # Row and column k of a NetKet matrix belong to local_states[k].
    rank = np.argsort(order)
    sites, matrices = [], []
    for where, factors, v in _spin_terms(spin):
        sites.append(where)
        matrices.append(v * reduce(np.kron, [np.asarray(m)[np.ix_(rank, rank)] for m in factors]))
    dtype = _dtype([*matrices, spin.constant])
    matrices = [m if dtype is complex else np.real(m) for m in matrices]
    return nk.operator.LocalOperator(hilbert, matrices, sites, constant=spin.constant, dtype=dtype).to_jax_operator()
