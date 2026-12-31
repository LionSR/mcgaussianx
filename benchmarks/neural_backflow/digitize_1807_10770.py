"""Read the published errors of the 4 x 4 lattice from Figs. 9 to 11 in the TeX source of arXiv:1807.10770.

    curl -L https://arxiv.org/e-print/1807.10770v2 | tar -xz -C <source>
    python digitize_1807_10770.py <source>

Writes `data/published_figures.csv`: for each filling and number of hidden neurons the relative error of the energy in
percent, its statistical error and the variance of the energy. Needs pdfplumber.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

DATA = Path(__file__).with_name("data")
COLORS = {"bars": (0.12157, 0.46667, 0.70588), "blue bars": (0.0, 0.0, 1.0)}
INPUTS = 32  # input neurons of the 4 x 4 lattice, one for each site and spin
# Name of the filling in the files, and the axes of the left and of the right panel, by the electrons per spin.
PANELS = {
    6: (
        "n075",
        Axes((52.9, 220.33), (127.1, 14.76), (0, 4), (0.6, 1.2)),
        Axes((44.53, 211.96), (131.06, 15.92), (0, 1), (0.4, 1.2)),
    ),
    7: (
        "n0875",
        Axes((47.5, 220.33), (137.45, 16.39), (0, 4), (1.5, 3)),
        Axes((52.9, 221.17), (137.55, 14.79), (0, 2), (1, 3.5)),
    ),
    8: (
        "n1",
        Axes((45.5, 220.33), (120.33, 38.64), (0, 5), (3, 5)),
        Axes((45.5, 221.15), (124.69, 32.08), (0, 1.5), (2, 5)),
    ),
}


def points(file: Path, axes: Axes) -> np.ndarray:
    """Rows of the abscissa, the percentage and its error, from the error bars. The markers have the same centers."""
    bars = [axes.values(xy) for shapes in strokes(file, COLORS).values() for xy in shapes]
    rows = [(xy[0, 0], xy[:, 1].mean(), np.ptp(xy[:, 1]) / 2) for xy in bars]
    return np.array(sorted(rows, key=lambda row: row[1]))


def main(source: Path) -> None:
    tables = []
    for electrons, (filling, by_width, by_variance) in PANELS.items():
        left = points(source / f"Energy_neuron4x4_{filling}_vmc.pdf", by_width)
        right = points(source / f"Energy_variance4x4_{filling}_vmc.pdf", by_variance)
        hidden = np.rint(INPUTS / left[:, 0]).astype(int)
        # Both panels show the same states, and `points` sorts them by the percentage.
        assert np.allclose(left[:, 1], right[:, 1], atol=0.01), filling
        table = {"down": electrons, "up": electrons, "hidden": hidden, "percent": left[:, 1], "error": left[:, 2]}
        tables.append(pd.DataFrame({**table, "variance": right[:, 0]}).sort_values("hidden"))
    write_rows(DATA / "published_figures.csv", pd.concat(tables).round(4))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
