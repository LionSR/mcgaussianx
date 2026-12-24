"""Exact energies for `holstein.py`: the half-filled ring with QuSpin, one electron with SciPy.

QuSpin is not a dependency of this package; install the extra `quspin` of gaussianx.

python exact.py ring --sites 6 --levels 12      # at most 11 phonons per normal mode
python exact.py one --sites 6 --phonons 26 --omega 0.5 --g 1.5
"""

import argparse

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import eigsh


def ring(sites: int, levels: int, omega: float, g: float) -> float:
    """The uniform mode couples to the number of electrons only and drops out at half filling."""
    from quspin.basis import boson_basis_1d, spinless_fermion_basis_1d, tensor_basis
    from quspin.operators import hamiltonian

    modes = np.linalg.eigh(np.eye(sites) - 1 / sites)[1][:, 1:]
    boundary = 1.0 if (sites // 2) % 2 else -1.0
    hops = [[-(boundary if i == sites - 1 else 1.0), i, (i + 1) % sites] for i in range(sites)]
    back = [[-t, i, j] for t, i, j in hops]
    coupling = [[g * modes[i, k], i, k] for i in range(sites) for k in range(sites - 1)]
    static = [
        ["+-|", hops],
        ["-+|", back],
        ["|n", [[omega, k] for k in range(sites - 1)]],
        ["n|+", coupling],
        ["n|-", coupling],
    ]
    electrons = spinless_fermion_basis_1d(sites, Nf=sites // 2)
    basis = tensor_basis(electrons, boson_basis_1d(sites - 1, sps=levels))
    H = hamiltonian(static, [], basis=basis, dtype=np.float64, check_herm=False, check_symm=False, check_pcon=False)
    return float(H.eigsh(k=1, which="SA", tol=1e-9)[0][0])


def one(sites: int, phonons: int, omega: float, g: float) -> float:
    """Total momentum zero, in the frame of the electron, with at most `phonons` phonons on the ring."""
    n = np.zeros((1, 0), int)
    for _ in range(sites):
        left = phonons - n.sum(1)
        n = np.column_stack((np.repeat(n, left + 1, 0), np.concatenate([np.arange(k + 1) for k in left])))
    weights = (phonons + 1) ** np.arange(sites)
    order = np.argsort(n @ weights)
    n, codes = n[order], (n @ weights)[order]
    index, size = np.arange(len(n)), len(n)
    find = lambda rows: np.searchsorted(codes, rows @ weights)
    H = sp.diags(omega * n.sum(1).astype(float))
    for step in (1, -1):
        H = H - sp.csr_matrix((np.ones(size), (find(np.roll(n, step, 1)), index)), (size, size))
    room = n.sum(1) < phonons
    raised = n[room] + np.eye(sites, dtype=int)[0]
    b = sp.csr_matrix((np.sqrt(raised[:, 0]), (find(raised), index[room])), (size, size))
    return float(eigsh(H + g * (b + b.T), k=1, which="SA", tol=1e-9)[0][0])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", choices=("ring", "one"))
    parser.add_argument("--sites", type=int, required=True)
    parser.add_argument("--levels", type=int, default=12)
    parser.add_argument("--phonons", type=int, default=20)
    parser.add_argument("--omega", type=float, default=1.0)
    parser.add_argument("--g", type=float, default=1.5)
    args = parser.parse_args()
    cutoff = args.levels if args.model == "ring" else args.phonons
    energy = globals()[args.model](args.sites, cutoff, args.omega, args.g)
    print(f"{args.model},{args.sites},{args.omega:g},{args.g:g},{cutoff},{energy:.7f}")
