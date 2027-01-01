"""Compare the runs in `data` with the released values of arXiv:2509.12323: python compare.py

It writes `comparison.csv`, `ladder.csv` and the figure. The runs themselves come from `../su2_matter/su2_matter.py`.
"""

import json
from pathlib import Path

import gaussianx as ng
import matplotlib.pyplot as plt
import numpy as np
from gaussianx import experiment as ex

HERE = Path(__file__).parent
LATTICES = {(2, 12): "12x12", (3, 4): "4x4x4"}
LOOPS = "cos", "loop_22", "loop_12", "loop_21"
IQR = 1.349  # interquartile range of a normal distribution in units of its standard deviation
ONE_PLANE = "\n(released: one plane)"


def runs(folder: Path) -> dict:
    """All runs, by lattice, coupling and form of the map; energies per plaquette in units of g^2."""
    found = {}
    for path in sorted(folder.glob("*.json")):
        r = json.loads(path.read_text())
        unit = r["g2"] * r["dimension"] * (r["dimension"] - 1) / 2
        r |= {k: r[k] / unit for k in ("energy", "energy_error", "electric", "electric_error")}
        if "loop_22" in r:
            a, b, c, d = (r[k] for k in LOOPS)
            # The four errors are treated as independent.
            r |= {"creutz": creutz(a, b, c, d) if min(a, b, c, d) > 0 else np.nan}
            r["creutz_error"] = np.sqrt(sum((r[f"{k}_error"] / r[k]) ** 2 for k in LOOPS))
        r["valid"] = max(r["energy_rhat"], r["cos_rhat"]) < 1.01
        form = (r.get("map_layers", 1), r.get("map_width", 4)) if r["maps"] else (0, 0)
        found.setdefault((LATTICES[r["dimension"], r["L"]], round(4 / r["g2"] ** 2, 3), form), []).append(r)
    return found


def mean(rows: list[dict], name: str) -> tuple[float, float]:
    """Average of the two seeds. Its error is the larger of the statistical one and that from their difference."""
    values, errors = ([r[k] for r in rows] for k in (name, f"{name}_error"))
    statistical = np.sqrt(np.sum(np.square(errors))) / len(rows)
    return float(np.mean(values)), float(max(statistical, np.std(values, ddof=1) / np.sqrt(len(rows))))


def creutz(W11, W22, W12, W21):
    """Eq. (11) with the averages of the loops over the sites."""
    return -np.log(W11 * W22 / W12 / W21)


def released() -> dict:
    """Released values with errors of the averages, see the README."""
    table = {}
    for r in ex.read_rows(HERE / "published.csv"):
        value, error, samples = float(r["value"]), float(r["released_error"]), int(r["samples"])
        sites = np.prod([int(n) for n in r["lattice"].split("x")])
        if r["quantity"] == "energy":
            error *= np.sqrt(samples)
        elif r["quantity"] != "creutz":
            error /= IQR * np.sqrt(sites)
        table[r["lattice"], float(r["lambda"]), r["ansatz"], r["quantity"], samples] = value, error
    for (lattice, lam, ansatz, quantity, samples), (value, error) in list(table.items()):
        if quantity == "energy":
            # The released energy is the electric energy of all plaquettes plus lambda (1 - W11), see the README.
            W11, spread = table[lattice, lam, ansatz, "W11", samples]
            electric = value - lam * (1 - W11), float(np.hypot(error, lam * spread))
            table[lattice, lam, ansatz, "electric", samples] = electric
    return table


def main() -> None:
    theirs, ours = released(), runs(HERE / "data")
    rows = []
    for (lattice, lam, _), seeds in sorted(ours.items()):
        good = [r for r in seeds if r["valid"]]
        ours_of = {"energy": "energy", "electric": "electric", "W11": "cos"}
        quantities = {k: (mean(good, v), theirs[lattice, lam, "network", k, 65536]) for k, v in ours_of.items()}
        W22 = theirs.get((lattice, lam, "network", "W22", 524288))
        if W22 and W22[0] > 5 * W22[1]:
            value, error = mean(good, "loop_22")
            if value > 5 * error:
                loops = [theirs[lattice, lam, "network", k, 524288][0] for k in ("W11", "W22", "W12", "W21")]
                spread = theirs[lattice, lam, "network", "creutz", 524288][1]
                quantities["creutz"] = mean(good, "creutz"), (creutz(*loops), spread)
                ours_of["creutz"] = "creutz"
        for name, ((value, error), (reference, spread)) in quantities.items():
            jastrow = theirs.get((lattice, lam, "jastrow", name, 65536), ("",))[0]
            difference = value - reference
            sigma = difference / np.hypot(error, spread)
            first, second = ((r[ours_of[name]], r[f"{ours_of[name]}_error"]) for r in good)
            apart = abs(first[0] - second[0]) / np.hypot(first[1], second[1])
            row = [lattice, lam, name, len(good), value, error, reference, spread, jastrow, difference]
            row += [100 * difference / reference, sigma, apart]
            rows.append([f"{v:.7g}" if isinstance(v, float) else v for v in row])
    columns = "lattice,lambda,quantity,seeds,ours,error,network,network_error,jastrow,difference,percent,sigma,sigma_between_seeds"
    ex.write_rows(HERE / "comparison.csv", rows, columns.split(","))

    ladder = []
    for folder in (HERE / "data", HERE / "data" / "ladder", HERE / "data" / "trials"):
        for (lattice, lam, form), seeds in runs(folder).items():
            for r in seeds if lattice == "4x4x4" else ():
                row = lam, *form, r["seed"], r["shift"], r["energy"], r["energy_error"], r["energy_rhat"], r["cos_rhat"]
                ladder.append((*row, r["variance"], r["valid"]))
    ladder = [[f"{v:.7g}" if isinstance(v, float) else v for v in row] for row in sorted(ladder)]
    columns = "lambda,map_layers,map_width,seed,shift,energy,error,energy_rhat,cos_rhat,variance,valid"
    ex.write_rows(HERE / "ladder.csv", ladder, columns.split(","))
    draw(ex.read_rows(HERE / "comparison.csv"))


def draw(rows: list[dict]) -> None:
    """Figs. 2 and 7 of the paper, with our values next to the released ones."""

    def pick(lattice, quantity, *names):
        chosen = [r for r in rows if (r["lattice"], r["quantity"]) == (lattice, quantity)]
        return [np.array([float(r[n]) for r in chosen]) for n in ("lambda", *names)]

    with ng.plotting.style():
        figure, axes = plt.subplots(1, 4, figsize=(9.6, 2.6), layout="constrained")
        for axis, lattice, name in ((axes[0], "12x12", "Fig. 2, left"), (axes[3], "4x4x4", "Fig. 7")):
            x, value, network, jastrow = pick(lattice, "energy", "ours", "network", "jastrow")
            axis.axhline(0, color="0.7", lw=0.8)
            axis.plot(x, 100 * (network / jastrow - 1), "o", mfc="none", color="0.4", label="released network")
            axis.plot(x, 100 * (value / jastrow - 1), "x", color="C0", label="ours")
            axis.set(
                ylabel=r"$(E-E_\mathrm{Jastrow})/E_\mathrm{Jastrow}$ [%]",
                title=f"{name}, {lattice}" + ONE_PLANE * (lattice == "4x4x4"),
            )
        axes[0].legend(loc="lower left")
        for axis, lattice, quantity, label, name in (
            (axes[1], "12x12", "creutz", r"$\chi$", "Fig. 2, middle"),
            (axes[2], "4x4x4", "W11", r"$\langle W^{1\times1}\rangle$", "Fig. 2, right"),
        ):
            x, value, error, network, spread = pick(lattice, quantity, "ours", "error", "network", "network_error")
            axis.errorbar(x, network, spread, fmt="o", mfc="none", color="0.4")
            axis.errorbar(x, value, error, fmt="x", color="C0")
            axis.set(ylabel=label, title=f"{name}, {lattice}" + ONE_PLANE * (lattice == "4x4x4"))
        axes[1].set_yscale("log")
        for axis in axes:
            axis.set(xscale="log", xlabel=r"$\lambda$")
        ng.plotting.savefig(figure, HERE / "figure.pdf", webp=HERE / "figure.webp")


if __name__ == "__main__":
    main()
