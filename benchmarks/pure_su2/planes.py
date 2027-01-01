"""Plaquette of each plane in the released samples of arXiv:2509.12323 on 4x4x4: python planes.py FOLDER

FOLDER has the files `*CNN_lambda_*_size_4x4x4*.samples.npy` of the release. The result is `planes.csv`. The first plane
must agree with the released plaquette, which tests the order of the links and of the quaternions.
"""

import re
import sys
from pathlib import Path

import netket as nk
import numpy as np
from gaussianx import experiment as ex

HERE = Path(__file__).parent
L = 4


def product(a, b):
    """Product of SU(2) matrices, as unit quaternions with the real part first."""
    (a0, b0), (av, bv) = (x[..., :1] for x in (a, b)), (x[..., 1:] for x in (a, b))
    return np.concatenate([a0 * b0 - np.sum(av * bv, -1, keepdims=True), a0 * bv + b0 * av - np.cross(av, bv)], -1)


def main(folder: Path) -> None:
    grid = nk.graph.Grid((L,) * 3, pbc=True)
    sites = {tuple(p): i for i, p in enumerate(np.rint(grid.positions).astype(int))}
    links = {(int(a), int(b)): k for k, edge in enumerate(grid.edges()) for a, b in (edge, edge[::-1])}
    dagger = np.array([1, -1, -1, -1])

    def step(position, axis):
        return tuple((p + (i == axis)) % L for i, p in enumerate(position))

    rows = []
    for path in folder.glob("*CNN_lambda_*_size_4x4x4*.samples.npy"):
        lam = float(re.search(r"lambda_([\d.]+)_", path.name)[1])
        samples = np.load(path, allow_pickle=False).reshape(-1, len(grid.edges()), 4)
        planes = []
        for a, b in ((0, 1), (0, 2), (1, 2)):
            traces = []
            for p in sites:
                corners = p, step(p, a), step(step(p, a), b), step(p, b)
                U = [samples[:, links[sites[x], sites[y]]] for x, y in zip(corners, (*corners[1:], p))]
                traces.append(product(product(U[0], U[1]), product(U[2] * dagger, U[3] * dagger))[:, 0])
            planes.append(np.mean(traces, 0))
        correction = lam * (planes[0] - np.mean(planes, 0))
        rows.append([lam, *np.mean(planes, 1), correction.mean(), correction.std() / np.sqrt(len(samples))])
    rows = [[f"{v:.5g}" for v in row] for row in sorted(rows)]
    ex.write_rows(HERE / "planes.csv", rows, ["lambda", "plane_01", "plane_02", "plane_12", "correction", "error"])


if __name__ == "__main__":
    main(Path(sys.argv[1]))
