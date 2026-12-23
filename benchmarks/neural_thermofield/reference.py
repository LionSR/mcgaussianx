"""Canonical energies of the Hubbard model by the finite-temperature Lanczos method (QuSpin).

Each random vector gives Z(beta) and Z(beta) E(beta) from one Krylov space. The spread over
vectors measures the statistical error, which a few vectors underestimate badly.

    python reference.py --grid test
    python reference.py --grid square --shard 0 48               # one of 48 jobs
    python reference.py --grid square --output data/reference.csv
"""

from pathlib import Path
from typing import Literal

import gaussianx as ng
import jax
import jax.numpy as jnp
import numpy as np
from gaussianx import experiment as ex
from gaussianx.observable import thermal
from gaussianx.vqs.exact_sector import SpinSectorSpace
from quspin.tools.lanczos import lanczos_iter
from scipy.sparse.linalg import LinearOperator

BETAS = (0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


class Point(ex.Config):
    shape: tuple[int, int] = (4, 4)
    down: int = 7
    up: int = 7
    U: float = 4.0
    krylov: int = 80
    vectors: int = 1
    seed: int = 0


class Options(ex.Config):
    grid: Literal["test", "square"] = "test"
    shard: tuple[int, int] = (0, 1)
    root: Path = ex.data_root("neural-thermofield")
    output: Path | None = None


def compute(p: Point, run: ex.Run):
    hopping = np.asarray(ng.operator.Hubbard.square(p.shape, U=p.U).hopping).real
    space = SpinSectorSpace.create(p.shape[0] * p.shape[1], p.down, p.up)
    dim = space.dim

    A = LinearOperator((dim, dim), matvec=space.hubbard_sparse_matvec(hopping, p.U), dtype=np.float64)
    rng = np.random.default_rng((round(1000 * p.U), p.seed))
    levels, weights = np.empty((2, p.vectors, p.krylov))
    for i in range(p.vectors):
        v = rng.normal(size=dim)
        levels[i], V = lanczos_iter(A, v / np.linalg.norm(v), p.krylov, return_vec_iter=False)
        weights[i] = V[0] ** 2
    return {"dimension": dim}, {"levels": levels, "weights": weights}


def main(options: Options) -> None:
    points = [Point(shape=(4, 1), down=2, up=2, U=8.0, krylov=20, vectors=50, seed=i) for i in range(4)]
    if options.grid == "square":
        points = [Point(U=U, seed=i) for U in (1.0, 2.0, 4.0) for i in range(128)]
    betas, rows = np.asarray(BETAS), []
    with jax.enable_x64():
        runs = ex.sweep(points, compute, shard=options.shard, root=options.root)
        if options.shard[1] > 1:
            return  # A later call without --shard pools the vectors of all shards.
        table = ex.records(runs)
        for U in sorted({record["U"] for record in table}):
            curves = [run.load_arrays() for run, record in zip(runs, table, strict=True) if record["U"] == U]
            levels, weights = (jnp.concatenate([c[k] for c in curves]) for k in ("levels", "weights"))
            traces = jax.vmap(lambda e, w: thermal.level_trace(e, e[:, None], betas, log_measure=jnp.log(w)))(levels, weights)
            pooled = thermal.replicate_trace(traces)
            energy, error = np.asarray(pooled.trace.moments[:, 0]), np.asarray(pooled.se[:, 0])
            config = {k: table[0][k] for k in ("down", "up")} | {"U": U, "vectors": len(levels), "lowest_level": float(levels.min())}
            rows += [{**config, "beta": b, "energy": float(e), "error": float(s)} for b, e, s in zip(BETAS, energy, error, strict=True)]
    for row in rows:
        print(row)
    if options.output is not None:
        ex.write_rows(options.output, rows)


if __name__ == "__main__":
    ex.run_cli(Options, main)
