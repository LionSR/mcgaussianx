"""Time per sweep of `LocalSweep` against one diagonalization per proposal, for ions on a square lattice.

    python timing.py --L 8 12 16 --chains 64 512 --out timing.csv
"""

import argparse
import csv
import time

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.lattice import PeriodicLattice

import mcgaussianx as mc


def seconds_per_sweep(block, state, x0, sweeps: int, repeats: int = 3) -> float:
    """Shortest of several calls after compilation."""
    sampler = mc.Metropolis([block])
    chains = sampler.init(jax.random.key(0), state, x0)
    best = np.inf
    for _ in range(repeats + 1):
        clock = time.perf_counter()
        chains, mean = sampler.run(state, chains, sweeps, observe=density)
        jax.block_until_ready(mean)
        best = min(best, time.perf_counter() - clock)
    return best / sweeps


def density(state, w):
    return jnp.mean(w)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--L", type=int, nargs="+", default=[8, 12, 16])
    parser.add_argument("--chains", type=int, nargs="+", default=[64])
    parser.add_argument("--delay", type=int, nargs="+", default=[16])
    parser.add_argument("--direct-up-to", type=int, default=12, help="largest L with one diagonalization per proposal")
    parser.add_argument("--out")
    args = parser.parse_args()
    U, T, rows = 5.0, 0.134, []
    for L in args.L:
        K = jnp.asarray(PeriodicLattice.square(L, L).hopping_matrix(), float)
        hopping, potential = lambda U, w, K=K: K + jnp.diag(U * w), lambda U, w: -U / 2 * jnp.sum(w)
        state = mc.ClassicalField(jnp.asarray(1 / T), jnp.asarray(U / 2), jnp.asarray(U), hopping, potential)
        state = state.with_contour(4 + U / 2, 1e-5)
        for chains in args.chains:
            x0 = jnp.asarray(np.random.default_rng(0).integers(0, 2, (chains, L * L)), float)
            sites, move = np.arange(L * L)[:, None], mc.flip((0, 1))
            cases = [(f"low rank, delay {d}", mc.LocalSweep(move, sites, delay=d), 8) for d in args.delay]
            if args.direct_up_to >= L:
                cases.append(("diagonalization", mc.Block(move, repeat=L * L), 1))
            for name, block, sweeps in cases:
                t = 1e3 * seconds_per_sweep(block, state, x0, sweeps)
                row = [jax.devices()[0].device_kind, str(x0.dtype), L, chains, name, f"{t:.3g}", f"{t / chains:.3g}"]
                rows.append(row)
                print(*row, flush=True)
    if args.out:
        with open(args.out, "w", newline="") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["device", "dtype", "L", "chains", "method", "ms_per_sweep", "ms_per_chain_sweep"])
            out.writerows(rows)


if __name__ == "__main__":
    main()
