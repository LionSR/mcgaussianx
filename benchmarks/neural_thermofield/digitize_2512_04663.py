"""Read the published energies of Fig. 1(C) of arXiv:2512.04663 from the figure in its TeX source.

    curl -L https://arxiv.org/e-print/2512.04663v1 | tar -xz -C <source>
    python digitize_2512_04663.py <source>

Writes `data/published.csv`: the energies of the neural states with their error bars at 383 temperatures for each
coupling, those of the reference (TPQ, thermal pure quantum states) and the ground-state energies. Needs pdfplumber.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

HERE = Path(__file__).parent
COLORS = {1: (0.12157, 0.46667, 0.70588), 2: (1.0, 0.49804, 0.05490), 4: (0.17255, 0.62745, 0.17255), "black": (0.0,)}
PANEL = Axes(x=(760.63, 1041.85), y=(200.78, 34.94), x_values=(0, 4), y_values=(-20, 5))
LEFT = 745  # panel (C) lies to the right of this position


def center(shape: np.ndarray) -> np.ndarray:
    return (shape.min(axis=0) + shape.max(axis=0)) / 2


def main(source: Path) -> None:
    shapes = strokes(source / "benchmarks_comb.pdf", COLORS)
    shapes = {name: [xy for xy in found if xy[:, 0].min() > LEFT] for name, found in shapes.items()}
    couplings = [name for name in shapes if name != "black"]
    tables = []
    for U in couplings:
        beta, energy = PANEL.values(np.array([center(xy) for xy in shapes[U] if len(xy) == 10])).T
        bars = PANEL.values(np.array([xy for xy in shapes[U] if len(xy) == 2]).reshape(-1, 2)).reshape(-1, 2, 2)
        error = pd.Series(np.ptp(bars[:, :, 1], axis=1) / 2, np.rint(100 * bars[:, 0, 0]).astype(int))
        steps = np.rint(100 * beta).astype(int)
        table = {"U": U, "curve": "neural", "beta": steps / 100, "energy": energy, "error": error.reindex(steps).values}
        tables.append(pd.DataFrame(table))

    # The energy grows with the coupling, so that curves and lines sorted from the bottom follow `couplings`.
    curves = sorted((PANEL.values(xy) for xy in shapes["black"] if len(xy) == 22), key=lambda xy: xy[0, 1])
    lines = [PANEL.values(xy) for xy in shapes["black"] if len(xy) == 2]
    levels = sorted(xy[0, 1] for xy in lines if np.ptp(xy[:, 0]) > 3.9 and -22 < xy[0, 1] < 0)
    for U, curve, level in zip(couplings, curves, levels, strict=True):
        beta, energy = curve[curve[:, 0] < 4.05].T
        tables.append(pd.DataFrame({"U": U, "curve": "TPQ", "beta": beta.round(2), "energy": energy}))
        tables.append(pd.DataFrame({"U": [U], "curve": "ground state", "energy": level}))
    write_rows(HERE / "data/published.csv", pd.concat(tables).round(4))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
