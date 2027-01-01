"""Read the published curves of Figs. 1 to 4 from the TeX source of arXiv:1605.01390.

    curl -L https://arxiv.org/e-print/1605.01390v2 | tar -xz -C <source>
    python digitize_1605_01390.py <source>

Writes `data/published_phase_diagram.csv` and `data/published_figures.csv`. A row of the second table is a symbol, or a
corner of a curve without symbols, with both coordinates and the length of the error bar. Needs pdfplumber.
"""

import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
from gaussianx.experiment import write_rows
from gaussianx.experiment.digitize import Axes, strokes

DATA = Path(__file__).with_name("data")
COLORS = {
    "black": (0.0, 0.0, 0.0),
    "blue": (0.270588, 0.458824, 0.705882),
    "sky": (0.568627, 0.74902, 0.858824),
    "green": (0.415686, 0.768627, 0.643137),
    "dark green": (0.160784, 0.568627, 0.423529),
    "gold": (0.729412, 0.584314, 0.2),
    "red": (0.843137, 0.188235, 0.152941),
    "light green": (0.803922, 0.968627, 0.803922),
}
# Side of the lattice, or temperature, by the color of the curve
LARGE = {"blue": 16, "sky": 24, "green": 32, "gold": 48}
SMALL = {"blue": 8, "sky": 12, "green": 16}
HISTOGRAMS = {"sky": 12, "green": 16, "gold": 24}
TEMPERATURES = {"blue": 0.15, "sky": 0.2, "green": 0.25, "gold": 0.5, "red": 2.0}


class Panel(NamedTuple):
    """Two ticks of each axis, and the left, right, upper and lower edge of the region to read."""

    axes: Axes
    region: tuple[float, float, float, float]

    def holds(self, xy: np.ndarray) -> bool:
        left, right, top, bottom = self.region
        return bool(np.all((xy > [left - 0.03, top - 0.03]) & (xy < [right + 0.03, bottom + 0.03])))

    def symbols(self, paths, corners=(3, 5, 6), widths=(1.0, 4.0)) -> pd.DataFrame:
        """Coordinates and error bars of the symbols in the order of drawing.

        A circle is a path of three points that begins and ends at its right side.
        """
        small = [xy for xy in paths if len(xy) in corners and widths[0] < np.ptp(xy[:, 0]) < widths[1]]
        centers = [np.unique(xy.round(2), axis=0).mean(axis=0) for xy in small]
        centers = np.array([c for c in centers if self.holds(c)])
        lines = [xy for xy in paths if len(xy) == 2 and np.ptp(xy[:, 0]) == 0]
        bars = np.array([(*xy.mean(axis=0), np.ptp(xy[:, 1]) / 2) for xy in lines]).reshape(-1, 3)
        lengths = [bars[np.all(abs(bars[:, :2] - c) < [0.1, 0.15], axis=1), 2].max(initial=0) for c in centers]
        scale = abs(np.diff(self.axes.y_values)[0] / np.diff(self.axes.y)[0])
        return pd.DataFrame(self.axes.values(centers), columns=["x", "y"]).assign(error=scale * np.array(lengths))

    def curve(self, paths) -> pd.DataFrame:
        """Corners of a curve. It is drawn in several pieces where it leaves the frame."""
        pieces = [xy for xy in paths if len(xy) > 40 and self.holds(xy)]
        return pd.DataFrame(self.axes.values(np.concatenate(pieces)), columns=["x", "y"])


def phase_diagram(source: Path) -> pd.DataFrame:
    """Transition temperatures (circles), Mott line (triangles), and border between the two regions with states at
    the Fermi level (corners of the line)."""
    paths = strokes(source / "fig1.pdf", COLORS, fills=True)
    low = Panel(Axes((38.35, 320.1), (218.25, 79.75), (0, 20), (0, 0.3)), (38.35, 320.1, 56.65, 218.25))
    high = Axes((38.35, 320.1), (50.45, 7.45), (0, 20), (0, 2))  # logarithm of the temperature
    # A triangle points down, and its value lies 2 points below the upper edge. The first one is hidden.
    triangles = [xy.min(axis=0) for xy in paths["black"] if len(xy) == 4 and abs(np.ptp(xy[:, 0]) - 6) < 0.1]
    triangles = np.add(triangles[1:], [3, 2])
    border = next(xy for xy in paths["light green"] if len(xy) == 11)[5:]
    lines = {
        "transition": low.symbols(paths["black"], (3,), (5, 7))[["x", "y"]].to_numpy(),
        "Mott": np.concatenate([low.axes.values(triangles[:5]), high.values(triangles[5:])]),
        "localization": low.axes.values(border),
    }
    lines["Mott"][5:, 1] = 10 ** lines["Mott"][5:, 1]
    return pd.concat([pd.DataFrame(xy, columns=["U", "T"]).assign(line=name) for name, xy in lines.items()])


def figure2(source: Path):
    paths = strokes(source / "fig2.pdf", COLORS, fills=True)
    left, right = {"x": (26.9, 146.5), "x_values": (-6, 6)}, {"x": (146.5, 266.05), "x_values": (-6, 6)}
    panels = {
        "2a": (1.0, Panel(Axes(y=(133.9, 60.4), y_values=(0, 2), **left), (26.9, 146.5, 24.75, 133.9))),
        "2b": (3.5, Panel(Axes(y=(242.85, 169.5), y_values=(0, 2), **left), (26.9, 146.5, 133.9, 242.9))),
        "2c": (6.0, Panel(Axes(y=(346.35, 276.7), y_values=(0, 2), **left), (26.9, 146.5, 242.85, 346.4))),
        "2d": (1.0, Panel(Axes(y=(82.2, 24.75), y_values=(0.1, 0.2), **right), (146.5, 266.05, 24.75, 133.9))),
        "2e": (3.5, Panel(Axes(y=(242.9, 157.75), y_values=(0, 1.2), **right), (146.5, 266.05, 133.9, 242.9))),
        "2f": (6.0, Panel(Axes(y=(346.4, 256.9), y_values=(0, 1.6), **right), (146.5, 266.05, 242.85, 346.4))),
    }
    for name, (U, panel) in panels.items():
        for color, L in LARGE.items():
            if name not in ("2c", "2f") or L < 48:
                yield panel.curve(paths[color]).assign(figure=name, U=U, T=0.15, L=L)
    # The logarithms are to the bases 2 and 10.
    participation = Panel(Axes((317.9, 513.6), (163.55, 38.85), (1, 5), (-9, -3)), (317.9, 513.6, 24.75, 183.65))
    dos = Panel(Axes((317.9, 485.65), (316.85, 195.85), (1, 7), (-6, -2)), (317.9, 513.6, 187.4, 346.4))
    sizes = {"blue": (48, 16, 24, 32, 48), "red": (16, 24, 32, 32, 48)}  # in the order of drawing
    for color, T in TEMPERATURES.items():
        # These points have no error bars. Tick marks next to them would count as such.
        table = participation.symbols(paths[color]).assign(error=0.0)
        curve = (table["x"].diff() < 0).cumsum()
        L = np.array(sizes.get(color, (16, 24, 32, 48)))[curve]
        yield table.assign(figure="2g", U=table["x"], T=T, L=L, y=2 ** table["y"]).drop_duplicates()
        table = dos.symbols(paths[color]).assign(error=0.0).iloc[:-1]  # without the sample in the legend
        yield table.assign(figure="2h", U=table["x"], T=T, y=10 ** table["y"])


def figure3(source: Path):
    paths = strokes(source / "fig3.pdf", COLORS, fills=True)
    wide, narrow = {"x": (53.25, 115.55), "x_values": (0, 5)}, {"x": (155.3, 242.3), "x_values": (0, 0.02)}
    panels = {
        "3a": (1.0, Panel(Axes(y=(79.2, 24.85), y_values=(0, 1.5), **wide), (53.25, 152.95, 6.9, 79.2))),
        "3b": (1.0, Panel(Axes(y=(79.2, 8.2), y_values=(0, 1.5), **narrow), (155.3, 285.4, 6.9, 79.2))),
        "3c": (5.2, Panel(Axes(y=(167.25, 109.7), y_values=(0, 0.1), **wide), (53.25, 152.95, 86, 167.25))),
        "3d": (5.2, Panel(Axes(y=(167.25, 111.65), y_values=(0, 4e-3), **narrow), (155.3, 285.4, 86, 167.25))),
    }
    for name, (U, panel) in panels.items():
        for color, L in LARGE.items():
            yield panel.curve(paths[color]).assign(figure=name, U=U, T=0.5, L=L)
    activated = Panel(Axes((333.9, 427.7), (23.15, 88.5), (0, 5), (1, -1)), (333.9, 427.8, 6.9, 100.9))
    table = activated.symbols(paths["dark green"], widths=(4, 7)).iloc[:-1]
    yield table.assign(figure="3e", U=5.2, T=1 / table["x"], y=10 ** table["y"])
    drude = Panel(Axes((333.9, 427.7), (167.25, 134.05), (0, 5), (0, 1)), (333.9, 427.8, 125, 167.3))
    table = drude.symbols(paths["blue"], widths=(4, 7))
    yield table.assign(figure="3f", U=table["x"], T=0.5)


def figure4(source: Path):
    paths = strokes(source / "fig4.pdf", COLORS, fills=True)
    x = {"x": (40.85, 154.7), "x_values": (0.1, 0.2)}
    panels = {
        "4a": Panel(Axes(y=(103.2, 7.5), y_values=(0, 2), **x), (40.85, 154.7, 7.5, 103.2)),
        "4b": Panel(Axes(y=(190.3, 126.4), y_values=(0, 3), **x), (40.85, 154.7, 103.2, 190.3)),
        "4c": Panel(Axes((154.75, 282.5), (190.3, 7.45), (0.1, 0.18), (0, 2 / 3)), (154.8, 282.5, 7.5, 190.3)),
    }
    inset = Panel(panels["4c"].axes, (184.6, 228.9, 122.35, 182.1))
    for name, panel in panels.items():
        for color, L in SMALL.items():
            table = panel.symbols(paths[color])
            if name == "4c":
                table = table.iloc[: len(table) - len(inset.symbols(paths[color]))]
            yield table.assign(figure=name, U=6.0, T=table["x"], L=L)
    energies = Panel(Axes((349.8, 424.65), (190.3, 7.5), (-0.95, -0.94), (0, 300)), (312.4, 447.1, 7.5, 190.3))
    for color, L in HISTOGRAMS.items():
        table = energies.symbols(paths[color]).iloc[2:]  # the heads of the two arrows come first
        yield table.assign(figure="4e", U=0.5, T=0.0274, L=L)


def main(source: Path) -> None:
    write_rows(DATA / "published_phase_diagram.csv", phase_diagram(source)[["line", "U", "T"]], float_format="%.4g")
    table = pd.concat([*figure2(source), *figure3(source), *figure4(source)])
    columns = ["figure", "U", "T", "L", "x", "y", "error"]
    table = table[columns].astype({"L": "Int64"}).replace({"error": {0: np.nan}})
    write_rows(DATA / "published_figures.csv", table, float_format="%.5g")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
