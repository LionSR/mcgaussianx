"""Compare the spin correlations in `data/spins` with Figs. 7 and 8 of arXiv:2304.05916: python spins.py

It writes `spins.csv`, `flux.csv`, `crossings.csv`, `decay.csv` and `checks.csv` in `data`, and the figure `spins.pdf`. `compact_qed.py run
two_flavors --spins --out data/spins` makes the data.
"""

import json
from functools import cache
from itertools import pairwise
from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
import numpy as np
from gaussianx import experiment as ex

HERE = Path(__file__).parent
SIZES = 8, 10, 12, 14, 16


@cache
def free(L: int, equal: int = 1) -> float:
    """r_AFM of free fermions of two species in the flux pi, for the periodic or antiperiodic boundaries of lowest energy.

    The term of equal sites in Eq. (37) is counted `equal` times.
    """
    x, y = np.divmod(np.arange(L * L), L)
    best = None
    for sign in (1, -1):
        H = np.zeros((L * L, L * L))
        here = np.arange(L * L)
        H[((x + 1) % L) * L + y, here] = -np.where(x == L - 1, sign, 1)
        H[x * L + (y + 1) % L, here] = -((-1.0) ** x) * np.where(y == L - 1, sign, 1)
        e, v = np.linalg.eigh(H + H.T)
        energy = e[e < -1e-9].sum()
        filled = v * ((e < -1e-9) + 0.5 * (np.abs(e) < 1e-9))
        G = filled @ v.T
        # Wick's theorem for Eq. (37) with spin 1/2.
        C = 1.5 * (equal * np.diag(np.diag(G)) - G**2 - (equal - 1) * np.diag(np.diag(G) ** 2))
        structure = []
        for shift in (0, 1):
            phase = np.exp(2j * np.pi / L * ((L // 2 + shift) * x + L // 2 * y))
            structure.append((phase.conj() @ C @ phase).real)
        if best is None or energy < best[0]:
            best = energy, 1 - structure[1] / structure[0]
    return best[1]


def structure(values: np.ndarray) -> tuple[float, float]:
    """Structure factor at (pi, pi), and the mean of the two next to it, of correlations by distance."""
    k = np.fft.fft2(values).real
    half = len(values) // 2
    return k[half, half], (k[half + 1, half] + k[half, half + 1]) / 2


def crossings(first: dict, second: dict) -> list[float]:
    """Where two curves meet, with straight lines between their common couplings. Both hold the ratio by coupling."""
    g = sorted(set(first) & set(second))
    d = np.array([first[k] - second[k] for k in g])
    return [float(g[i] - d[i] * (g[i + 1] - g[i]) / (d[i + 1] - d[i])) for i in np.flatnonzero(d[:-1] * d[1:] < 0)]


def main() -> None:
    table = ex.read_rows(HERE / "published_spins.csv")
    theirs = {L: {} for L in SIZES}
    for r in table:
        if r["quantity"] == "afm_ratio":
            theirs[int(r["L"])][round(abs(float(r["g2"])), 3)] = float(r["value"])
    ours, runs = {L: {} for L in SIZES}, {}
    flux = {
        (int(r["L"]), round(float(r["g2"]), 3)): float(r["value"])
        for r in [*ex.read_rows(HERE / "published.csv"), *table]
        if r["quantity"] in ("two_flavors", "flux")
    }
    for path in (HERE / "data" / "spins").glob("*.json"):
        r = json.loads(path.read_text())
        runs[r["L"], round(r["g2"] / 2, 3)] = r, path.with_suffix(".spins.csv")
        ours[r["L"]][round(r["g2"] / 2, 3)] = r["afm_ratio"]
    rows = []
    for L in SIZES:
        rows.append([L, 0, 0, f"{free(L):.6f}", "", theirs[L][0], f"{free(L) - theirs[L][0]:.5f}", "", "exact"])
        for g, value in sorted(ours[L].items()):
            r = runs[L, g][0]
            published = theirs[L].get(g, "")
            difference = f"{value - published:.5f}" if published != "" else ""
            rhat = f"{max(r['energy_rhat'], r['cos_rhat']):.4f}"
            rows.append(
                [L, g, r["g2"], f"{value:.6f}", f"{r['afm_ratio_error']:.2g}", published, difference, rhat, "run"]
            )
    columns = "L,published_g2,g2,ours,error,published,difference,rhat,kind"
    ex.write_rows(HERE / "data" / "spins.csv", rows, columns.split(","))

    rows = []
    for (L, g), (r, _) in sorted(runs.items()):
        if (L, g) in flux:
            rows.append([L, g, r["g2"], f"{r['cos']:.5f}", f"{r['cos_error']:.2g}", flux[L, g]])
            rows[-1].append(f"{r['cos'] - flux[L, g]:.5f}")
    ex.write_rows(
        HERE / "data" / "flux.csv", rows, ["L", "published_g2", "g2", "ours", "error", "published", "difference"]
    )

    pairs = list(pairwise(SIZES))
    found = {n: [crossings(d[a], d[b]) for a, b in pairs] for n, d in (("ours", ours), ("published", theirs))}
    printed = {int(r["L"]): r["error"] for r in table if r["quantity"] == "afm_crossing"}
    rng = np.random.default_rng(0)
    rows = []
    for (a, b), mine, other in zip(pairs, found["ours"], found["published"], strict=True):
        noisy = [
            {g: v + rng.normal() * runs[L, g][0]["afm_ratio_error"] for g, v in ours[L].items()}
            for _ in range(500)
            for L in (a, b)
        ]
        spread = np.std([crossings(*pair)[0] for pair in zip(noisy[::2], noisy[1::2], strict=True)])
        rows.append([a, b, f"{mine[0]:.4f}", f"{spread:.1g}", f"{other[0]:.4f}", printed[a]])
    ex.write_rows(HERE / "data" / "crossings.csv", rows, ["L1", "L2", "ours", "error", "published", "published_error"])

    rows = []
    for g in (0.1, 0.85):
        values = {int(r["dx"]): r for r in ex.read_rows(runs[16, g][1]) if r["dy"] == "0"}
        for r in table:
            if r["quantity"] in ("full", "connected") and float(r["g2"]) == g:
                mine = values[int(r["distance"])]
                value, error = abs(float(mine[r["quantity"]])), float(mine[f"{r['quantity']}_error"])
                rows.append([r["quantity"], g, r["distance"], f"{value:.5g}", f"{error:.2g}", r["value"]])
                rows[-1].append(f"{value - float(r['value']):.3g}")
    columns = "quantity,published_g2,distance,ours,error,published,difference"
    ex.write_rows(HERE / "data" / "decay.csv", rows, columns.split(","))
    checks(table, theirs, ours, runs)
    draw(ours, theirs, found, pairs, rows)


def checks(table, theirs, ours, runs) -> None:
    """Tests of Eqs. (37) and (38) on the published values, made after the comparison."""
    rows, twice = [], {L: {} for L in SIZES}
    grids = {}
    for (L, g), (_, path) in runs.items():
        values = {name: np.zeros((L, L)) for name in ("full", "connected")}
        for r in ex.read_rows(path):
            for name, grid in values.items():
                grid[int(r["dx"]), int(r["dy"])] = float(r[name])
        grids[L, g] = values
        peak, beside = structure(values["full"])
        twice[L][g] = 1 - (beside + values["full"][0, 0]) / (peak + values["full"][0, 0])
    for equal, mine in ((1, ours), (2, twice)):
        rows += [[f"ratio at g2=0, equal sites x{equal}", L, 0, f"{free(L, equal):.4f}"] for L in SIZES]

        def misfit(factor, equal=equal, mine=mine):
            found = []
            for L in SIZES:
                # The horizontal axis of `ours` is half of the coupling in the Hamiltonian.
                x = np.array([0, *sorted(mine[L])])
                y = [free(L, equal), *(mine[L][k] for k in sorted(mine[L]))]
                found += [np.interp(factor / 2 * g, x, y) - v for g, v in theirs[L].items() if factor / 2 * g <= x[-1]]
            return np.sqrt(np.mean(np.square(found)))

        best = min(np.arange(1, 3, 0.01), key=misfit)
        rows.append([f"best factor of g2, equal sites x{equal}", "", "", f"{best:.2f}"])
        rows += [[f"rms with factor {f:.3g}, equal sites x{equal}", "", "", f"{misfit(f):.4f}"] for f in (best, 1, 2)]
    for g in (0.1, 0.85):
        full, connected = grids[16, g].values()
        peak, beside = structure(connected)
        read = {
            (r["quantity"], int(r["distance"])): float(r["value"])
            for r in table
            if r["quantity"] in ("full", "connected") and float(r["g2"]) == g
        }
        for r in (1, 3, 5, 7):
            far = read["full", r] - read["connected", r]
            rows.append([f"full minus connected at r={r}, ours", 16, g, f"{abs(full[r, 0] - connected[r, 0]):.3g}"])
            rows.append([f"full minus connected at r={r}, published", 16, g, f"{far:.3g}"])
            if r > 3:
                ratio = 1 - beside / (peak + 16**2 * far)
                rows.append([f"ratio from our connected part and the published rest at r={r}", 16, g, f"{ratio:.4f}"])
    ex.write_rows(HERE / "data" / "checks.csv", rows, ["check", "L", "published_g2", "value"])


def draw(ours, theirs, found, pairs, decay) -> None:
    """Both panels of Fig. 7 and those of Fig. 8, with our values next to the published ones."""
    with ng.plotting.style():
        figure, axes = plt.subplots(1, 4, figsize=(10.4, 2.9), layout="constrained")
        for k, L in enumerate(SIZES):
            color = plt.get_cmap("viridis")(0.9 - 0.2 * k)
            axes[0].plot(*zip(*sorted(theirs[L].items()), strict=True), "o--", ms=3, mfc="none", color=color, lw=0.6)
            axes[0].plot(*zip(*sorted(ours[L].items()), strict=True), "-", color=color, label=f"L = {L}")
            axes[0].plot(0, free(L), "x", color=color, clip_on=False)
        axes[0].set(xlabel=r"published $g^2$", ylabel=r"$r_\mathrm{AFM}$", title="Fig. 7, left", xlim=(0, 0.87))
        axes[0].legend(fontsize=6)
        for name, style in (("published", {"marker": "o", "mfc": "none", "color": "0.4"}), ("ours", {"marker": "x"})):
            points = [(1 / a, c[0]) for (a, _), c in zip(pairs, found[name], strict=True) if len(c) == 1]
            axes[1].plot(*zip(*points, strict=True), ls="", label=name, **style)
        axes[1].set(
            xlabel="1/L",
            ylabel=r"crossing of $L$ and $L+2$",
            title="Fig. 7, right",
            xlim=(0, 0.14),
            ylim=(0, 0.35),
            xticks=(0, 0.05, 0.1),
        )
        axes[1].legend()
        for axis, g in zip(axes[2:], (0.1, 0.85), strict=True):
            for k, quantity in enumerate(("full", "connected")):
                chosen = [r for r in decay if r[0] == quantity and r[1] == g]
                r, value, error, published = (np.array([float(c[i]) for c in chosen]) for i in (2, 3, 4, 5))
                axis.plot(r, published, "os"[k], mfc="none", color=f"C{k}", label=f"{quantity}, published")
                axis.errorbar(r, value, error, fmt="x-", lw=0.8, color=f"C{k}", label=f"{quantity}, ours")
            axis.set(
                xlabel="r", ylabel="spin correlation", yscale="log", title=f"Fig. 8, $g^2={g}$", xticks=(1, 3, 5, 7)
            )
        axes[2].legend(fontsize=6)
        ng.plotting.savefig(figure, HERE / "spins.pdf", webp=HERE / "spins.webp")


if __name__ == "__main__":
    main()
