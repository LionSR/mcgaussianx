r"""Ground states of compact QED without fermions with periodic Gaussian states, arXiv:2006.10038, Figs. 1 to 7.

python ground_states.py plaquette            # one plaquette against the Mathieu function
python ground_states.py lattice --g2 0.5     # energies of three sizes, static potential on 8x8, Wilson loops
python ground_states.py collect <directory>  # thermodynamic limit and string tension of every seed
python ground_states.py published <directory>  # read the points of the paper from its arXiv source
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx import experiment as ex
from quenches import configurations, ground_state, read_page, string, tick_axis
from scipy.optimize import minimize_scalar
from scipy.special import mathieu_a

HERE = Path(__file__).parent


def plaquette(args) -> None:
    """One plaquette: psi(m) = exp(-pi m^2 / (2 gamma)) with electric energy 2 g^2 m^2, summed directly."""
    m = np.arange(-40, 41)
    rows = []
    for g2 in np.round(np.arange(0.1, 4.01, 0.1), 2):

        def energy(log_gamma, g2=g2):
            psi = np.exp(-np.pi * m**2 / (2 * np.exp(log_gamma)))
            return (np.sum((2 * g2 * m**2 + 1 / g2) * psi**2) - np.sum(psi[1:] * psi[:-1]) / g2) / np.sum(psi**2)

        best = minimize_scalar(energy, bounds=(-3, 5), method="bounded", options={"xatol": 1e-9}).fun
        exact = 1 / g2 + g2 / 2 * mathieu_a(0, 1 / g2**2)
        rows.append([g2, best, exact, best / exact - 1])
    ex.write_rows(args.out / "plaquette.csv", rows, ["g2", "variational", "exact", "relative_error"])
    worst = max(rows, key=lambda r: r[3])
    print(f"largest relative error {worst[3]:.4f} at g2 = {worst[0]}")


def sizes(g2: float) -> tuple[int, int, int]:
    """Lattices of the extrapolation, as in the paper. The middle size at 0.8 and 0.9 is not stated there."""
    return (16, 18, 20) if g2 <= 0.7 else (10, 12, 14) if g2 < 1 else (6, 7, 8)


def lattice(args) -> None:
    """All quantities at one coupling, one row each."""
    key, rows = jax.random.key(args.seed), []

    def solve(L, distance, k):
        epsilon, coulomb = string(L, distance)
        state, _, force = ground_state(L, args.g2, epsilon, jax.random.fold_in(key, 100 * L + distance), args.size, 0.2)
        # New configurations, so that the energy is not lowered by the noise of those it was minimized with.
        c, _ = configurations(state, jax.random.fold_in(key, k), args.size, 0.2)
        return state, c, float(state.energy(c, args.g2)) + args.g2 / 2 * float(np.sum(coulomb**2)), force

    for L in dict.fromkeys((*sizes(args.g2), 8)):
        state, c, energy, force = solve(L, 0, L)
        rows.append([args.g2, L, "energy", 0, 0, energy, type(c).__name__, len(c.log_count), force])
        if max(*sizes(args.g2), 8) == L:
            for a in range(1, L // 2 + 1):
                for b in range(a, min(a + 1, L // 2) + 1):
                    W = jnp.mean(c.loops(state, jnp.zeros((L, L)).at[:a, :b].set(1.0)))
                    rows.append([args.g2, L, "loop", a, b, float(W), type(c).__name__, len(c.log_count), force])
        print(rows[-1], flush=True)
    for d in range(1, 5):
        _, c, energy, force = solve(8, d, 50 + d)
        rows.append([args.g2, 8, "energy", d, 0, energy, type(c).__name__, len(c.log_count), force])
        print(rows[-1], flush=True)
    names = ["g2", "L", "quantity", "a", "b", "value", "sum", "configurations", "force"]
    ex.write_rows(args.out / f"lattice_{args.g2:g}_s{args.seed}.csv", rows, names)


def collect(args) -> None:
    """Fit e(L) = e + a / L^2, V(d) = sigma d + b V_C(d) and ln W = c - sigma a b - 2 p (a + b)."""
    k = 2 - 2 * np.cos(2 * np.pi * np.arange(8) / 8)
    square = k[:, None] + k
    square[0, 0] = np.inf
    waves = 1 - np.cos(2 * np.pi * np.arange(8) / 8 * np.arange(1, 5)[:, None])
    coulomb = np.einsum("dk,kl->d", waves, 1 / square) / 64
    everything, out = [], []
    for path in args.data.glob("lattice_*_s*.csv"):
        rows, seed = ex.read_rows(path), int(path.stem.split("_s")[1])
        g2 = float(rows[0]["g2"])
        everything += [[g2, seed, *list(r.values())[1:]] for r in rows]
        E = {(int(r["L"]), int(r["a"])): float(r["value"]) for r in rows if r["quantity"] == "energy"}
        L = np.array(sizes(g2))
        slope, limit = np.polyfit(1 / L**2.0, [E[n, 0] / n**2 for n in L], 1)
        V = np.array([E[8, d] - E[8, 0] for d in range(1, 5)])
        potential = np.linalg.lstsq(np.stack((np.arange(1, 5), coulomb), 1), V)[0]
        loops = np.array([(int(r["a"]), int(r["b"]), float(r["value"])) for r in rows if r["quantity"] == "loop"])
        loops = loops[loops[:, 2] > 1e-4]  # smaller ones are noise
        a, b, W = loops.T
        design = np.stack((-a * b, -2 * (a + b), np.ones(len(a))), 1)
        wilson = np.linalg.lstsq(design, np.log(W))[0] if len(W) > 3 else [np.nan] * 3
        largest = max(float(r["force"]) for r in rows)
        out.append([g2, seed, limit, slope, *V, *potential, *wilson, largest])
    everything.sort(key=lambda r: (r[0], r[1]))
    out.sort()
    names = ["g2", "seed", "energy", "slope", *(f"V{d}" for d in range(1, 5))]
    names += ["sigma_potential", "b", "sigma_loops", "perimeter", "constant", "largest_force"]
    ex.write_rows(args.out / "ground_states.csv", out, names)
    names = ["g2", "seed", "L", "quantity", "a", "b", "value", "sum", "configurations", "force"]
    ex.write_rows(args.out / "lattice.csv", everything, names)
    for seed in sorted({r[1] for r in out}):
        weak_coupling([(r[0], r[10]) for r in out if r[1] == seed or (r[1] == 0 and r[0] <= 0.6)], f"seed {seed}")
    points = [r for r in ex.read_rows(HERE / "published_static.csv") if r["quantity"] == "sigma_loops"]
    weak_coupling([(float(r["g2"]), float(r["value"])) for r in points], "published points")


def weak_coupling(points: list[tuple[float, float]], label: str) -> None:
    """Fit sigma = c sqrt(g2 / pi^2) exp(-nu pi^2 / g2) between g2 = 0.5 and 0.9."""
    g2, sigma = np.array([p for p in points if 0.5 <= p[0] <= 0.9]).T
    nu, c = np.polyfit(np.pi**2 / g2, np.log(sigma / np.sqrt(g2 / np.pi**2)), 1)
    print(f"{label}: c = {np.exp(c):.2f}, nu = {-nu:.4f}; the paper states 23.53 and 0.318")


def published(args) -> None:
    """Write `published_static.csv` with the points of the published figures, which are vector graphics."""
    import pdfplumber

    rows = []
    for name in ("energy_scan_thermo", "string_tension", "potential_fit_2.00"):
        page = pdfplumber.open(args.data / f"{name}.pdf").pages[0]
        frame = next(r for r in page.rects if r["x0"] > 5 and r["width"] > 100)
        words, across, along = read_page(page)
        words = [(float(t), x, y) for t, x, y in words if t.replace(".", "", 1).isdigit()]
        # The labels only say which tick is which; the tick marks give the positions.
        below = [(x, v) for v, x, y in words if y > frame["bottom"] + 3 and x > 33]
        left = [(y, v) for v, x, y in words if -22 < x - frame["x0"] < 0 and y < frame["bottom"] + 4]
        to_x, to_y = tick_axis(across, below), tick_axis(along, left)
        points = [c for c in page.curves if len(c["pts"]) == 10 and c["width"] < 5]
        points = [(float(to_x((c["x0"] + c["x1"]) / 2)), float(to_y((c["top"] + c["bottom"]) / 2))) for c in points]
        if name == "string_tension":  # 38 couplings for each method, then the two symbols of the legend
            rows += [
                ["sigma_potential" if i < 38 else "sigma_loops", round(g2, 2), 0, v]
                for i, (g2, v) in enumerate(points[:76])
            ]
        elif name == "energy_scan_thermo":
            rows += [["energy", round(g2, 2), 0, v] for g2, v in points]
        else:
            rows += [["V", 2.0, round(d), v] for d, v in points]
    rows = [[q, f"{g2:g}", d, f"{v:.5f}"] for q, g2, d, v in sorted(rows)]
    ex.write_rows(HERE / "published_static.csv", rows, ["quantity", "g2", "distance", "value"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    for f in (plaquette, lattice, collect, published):
        c = commands.add_parser(f.__name__)
        if f is lattice:
            c.add_argument("--g2", type=float, required=True)
            c.add_argument("--size", type=int, default=131072)
            c.add_argument("--seed", type=int, default=0)
        if f in (collect, published):
            c.add_argument("data", type=Path)
        c.add_argument("--out", type=Path, default=HERE / "data")
        c.set_defaults(call=f)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with jax.enable_x64():
        args.call(args)
