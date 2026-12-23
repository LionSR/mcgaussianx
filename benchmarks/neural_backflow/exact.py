"""Exact ground-state energies of the periodic 4 x 4 Hubbard model in one spin sector (ARPACK).

Half filling has 1.7e8 configurations and needs about 28 GB and an hour on four cores.

    python exact.py --grid test
    python exact.py --grid square --shard 0 4
    python exact.py --grid square --output data/exact.csv
"""

from pathlib import Path
from typing import Literal

import gaussianx as ng
import jax
import numpy as np
from gaussianx import experiment as ex
from gaussianx.vqs.exact_sector import SpinSectorSpace
from scipy.sparse.linalg import LinearOperator, eigsh


class Point(ex.Config):
    shape: tuple[int, int] = (4, 4)
    down: int = 7
    up: int = 7
    U: float = 8.0


class Options(ex.Config):
    grid: Literal["test", "square"] = "test"
    shard: tuple[int, int] = (0, 1)
    root: Path = ex.data_root("neural-backflow-exact")
    output: Path | None = None


def compute(p: Point, run: ex.Run):
    hopping = np.asarray(ng.operator.Hubbard.square(p.shape, U=p.U).hopping).real
    space = SpinSectorSpace.create(p.shape[0] * p.shape[1], p.down, p.up)

    apply = space.hubbard_sparse_matvec(hopping, p.U)
    A = LinearOperator((space.dim, space.dim), matvec=apply, dtype=np.float64)
    start = np.random.default_rng(0).normal(size=space.dim)
    (energy,), vector = eigsh(A, k=1, which="SA", v0=start, ncv=12, tol=1e-9)
    residual = np.linalg.norm(apply(vector[:, 0]) - energy * vector[:, 0])
    return {"energy": energy, "residual": residual}


def main(options: Options) -> None:
    test = [Point(shape=(2, 3), down=2, up=2)]
    grid = test if options.grid == "test" else [Point(down=n, up=n) for n in (6, 7, 8)]
    with jax.enable_x64():
        records = ex.records(ex.sweep(grid, compute, shard=options.shard, root=options.root))
    columns = ("down", "up", "U", "energy", "residual")
    rows = [{k: record[k] for k in columns} for record in records]
    for row in rows:
        print(row)
    if options.output is not None:
        ex.write_rows(options.output, rows)


if __name__ == "__main__":
    ex.run_cli(Options, main)
