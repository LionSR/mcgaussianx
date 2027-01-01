"""Time per sweep of `LocalSweep` against one diagonalization per proposal, for ions on a square lattice.

python timing.py    # writes timing.csv
"""

import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from gaussianx.experiment import write_rows
from gaussianx.lattice import PeriodicLattice

import mcgaussianx as mc


def measure(block, state, x0, draws: int = 8, repeats: int = 3) -> tuple[float, float]:
    """Time for one call of `block` in the fastest of several runs, and the drift of the last run with `draws` calls."""
    sampler = mc.Metropolis([block])
    chains = sampler.init(jax.random.key(0), state, x0)
    best = np.inf
    for _ in range(repeats + 1):  # the first run compiles
        clock = time.perf_counter()
        chains, mean = sampler.run(state, chains, draws, observe=lambda _, w: jnp.mean(w))
        jax.block_until_ready(mean)
        best = min(best, time.perf_counter() - clock)
    return best / draws, float(chains.drift)


def rows(L: int) -> list[dict]:
    """Milliseconds per sweep in the present precision, for 64 and 256 chains."""
    U, T, found = 5.0, 0.134, []
    K = jnp.asarray(PeriodicLattice.square(L, L).hopping_matrix(), float)
    hopping, potential = lambda U, w: K + jnp.diag(U * w), lambda U, w: -U / 2 * jnp.sum(w)
    state = mc.ClassicalField(jnp.asarray(1 / T), jnp.asarray(U / 2), jnp.asarray(U), hopping, potential)
    state = state.with_contour(4 + U / 2, 1e-5)
    move = mc.flip((0, 1))
    cases = {"low rank": (mc.LocalSweep(move, np.arange(L * L)[:, None], repeat=8), 8)}  # block and its sweeps
    if L < 16:
        cases["diagonalization"] = mc.Block(move, repeat=L * L), 1
    for chains in 64, 256:
        x0 = jnp.asarray(np.random.default_rng(0).integers(0, 2, (chains, L * L)), float)
        for method, (block, sweeps) in cases.items():
            t, drift = measure(block, state, x0)
            t *= 1e3 / sweeps
            row = {"device": jax.devices()[0].device_kind, "dtype": str(x0.dtype), "L": L, "chains": chains}
            found.append(row | {"method": method, "ms_per_sweep": t, "ms_per_chain_sweep": t / chains, "drift": drift})
            print(found[-1], flush=True)
    return found


def main() -> None:
    table = []
    for double in False, True:
        with jax.enable_x64(double):
            table += [row for L in (8, 12, 16) for row in rows(L)]
    write_rows(Path(__file__).with_name("timing.csv"), pd.DataFrame(table), float_format="%.3g")


if __name__ == "__main__":
    main()
