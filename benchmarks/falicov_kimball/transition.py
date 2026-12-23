r"""Checkerboard order of the half-filled Falicov-Kimball model, arXiv:1605.01390v2, Table I and Fig. 4.

Electrons hop on a periodic square lattice, H = -t sum c+_i c_j + U sum n_i w_i, with immobile ions
w_i = 0, 1 and mu = U / 2 for both species. The electrons are traced exactly for every ion
configuration, so one lattice has only a statistical error. The crossings of two lattices still
contain the effect of their finite size. Every run treats all temperatures of one lattice as one batch and writes the order parameter of every chain, averaged over blocks of sweeps.

    python transition.py run --U 5 --L 8 --out data        # one minute on an A100
    python transition.py collect data                      # Binder crossings -> crossings.csv
"""

import argparse
import csv
import itertools
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx.lattice import PeriodicLattice

import mcgaussianx as mc

HERE = Path(__file__).parent
with open(HERE / "published.csv") as f:
    PUBLISHED = {float(row["U"]): float(row["T_c"]) for row in csv.DictReader(f)}


def model(L: int, U: float, T: float, nodes: int) -> mc.ClassicalField:
    K = jnp.asarray(PeriodicLattice.square(L, L).hopping_matrix(), float)
    hopping = lambda U, w: K + jnp.diag(U * w)
    potential = lambda U, w: -U / 2 * jnp.sum(w)
    state = mc.ClassicalField(jnp.asarray(1 / T), jnp.asarray(U / 2), jnp.asarray(float(U)), hopping, potential)
    # |eps - mu| <= 4 + U / 2 for every ion configuration.
    return state.with_contour(4 + U / 2, 1e-5, nodes=nodes)


def run(args) -> None:
    temperatures = PUBLISHED[args.U] * np.linspace(1 - args.window, 1 + args.window, args.temperatures)
    build = lambda T: model(args.L, args.U, T, args.nodes)
    shared = build(temperatures[0])
    arrays = [jax.tree.leaves(build(T)) for T in temperatures]
    states = jax.tree.unflatten(jax.tree.structure(shared), [jnp.stack(a) for a in zip(*arrays, strict=True)])
    signs = jnp.asarray(PeriodicLattice.square(args.L, args.L).sublattice_signs(), float)
    N = args.L**2
    sampler = mc.Metropolis([mc.LocalSweep(mc.flip((0, 1)), np.arange(N)[:, None], delay=args.delay)])

    # Half of the chains start ordered and half disordered; they agree only in equilibrium.
    rng = np.random.default_rng(args.seed)
    ordered = np.tile((np.asarray(signs) + 1) / 2, (args.chains // 2, 1))
    x0 = jnp.asarray(np.concatenate((ordered, rng.integers(0, 2, ordered.shape))), float)
    start = [sampler.init(k, build(T), x0) for k, T in zip(jax.random.split(jax.random.key(args.seed), len(temperatures)), temperatures, strict=True)]
    chains = jax.tree.map(lambda *v: jnp.stack(v), *start)

    observe = lambda s, w: signs @ (2 * w - 1) / N
    advance = jax.jit(jax.vmap(lambda s, c: sampler.run(s, c, args.block, observe=observe)))
    clock, blocks = time.perf_counter(), []
    for _ in range(args.warmup // args.block):
        chains, _ = advance(states, chains)
    for _ in range(args.sweeps // args.block):
        chains, m = advance(states, chains)
        blocks.append(np.stack([np.mean(np.asarray(m, float) ** p, axis=-1) for p in (2, 4)], -1))
        drift = float(jnp.max(chains.drift))
        if not drift < 0.1:
            raise RuntimeError(f"The accumulated weights are off by {drift}; the samples are wrong.")
    seconds = time.perf_counter() - clock
    moments = np.stack(blocks, 2)  # temperature, chain, block, moment
    args.out.mkdir(parents=True, exist_ok=True)
    with open(args.out / f"U{args.U:g}_L{args.L}.csv", "w", newline="") as f:
        rows = csv.writer(f, lineterminator="\n")
        rows.writerow(["U", "L", "T", "chains", "sweeps", "m2", "m2_error", "m4", "m4_error", "binder", "binder_error", "tau_blocks", "rhat", "acceptance", "drift", "seconds"])
        for i, T in enumerate(temperatures):
            m2, m4 = moments[i, ..., 0], moments[i, ..., 1]
            a, b = mc.estimate(m2), mc.estimate(m4)
            u = mc.jackknife(lambda x, y: 1 - y / (3 * x**2), m2, m4, bins=args.chains)
            rows.writerow([args.U, args.L, f"{T:.6f}", args.chains, args.sweeps] + [f"{v:.6g}" for v in (
                a.mean, a.error, b.mean, b.error, u.mean, u.error, a.tau, a.rhat,
                float(chains.acceptance[0][i]), float(chains.drift[i]), seconds)])
            print(f"U={args.U:g} L={args.L} T={T:.4f} m2={a} binder={u} tau={a.tau:.1f} blocks rhat={a.rhat:.3f}", flush=True)
    print(f"{seconds:.0f} s on {jax.devices()[0].device_kind}")


def crossing(a: np.ndarray, b: np.ndarray, draws: int = 2000) -> tuple[float, float, float]:
    """Temperature where the Binder ratios of two lattices cross, its error, and chi^2 per degree of freedom.

    Both curves are cubic polynomials in T. The result is undefined if more than 2% of the
    resampled curves have no single crossing inside the temperature window.
    """
    T, center = a[:, 0], a[:, 0].mean()
    rng = np.random.default_rng(0)
    fit = lambda y, e: np.polyfit(T - center, y, 3, w=1 / e)
    chi2 = sum(np.sum(((np.polyval(fit(c[:, 1], c[:, 2]), T - center) - c[:, 1]) / c[:, 2]) ** 2) for c in (a, b))

    def solve(ya, yb):
        roots = np.roots(fit(ya, a[:, 2]) - fit(yb, b[:, 2]))
        real = roots[np.abs(roots.imag) < 1e-9].real
        inside = real[(real > (T - center).min()) & (real < (T - center).max())]
        return inside[0] + center if len(inside) == 1 else np.nan

    noisy = np.array([solve(rng.normal(a[:, 1], a[:, 2]), rng.normal(b[:, 1], b[:, 2])) for _ in range(draws)])
    if np.mean(np.isnan(noisy)) > 0.02:
        return np.nan, np.nan, chi2 / (2 * len(T) - 8)
    return solve(a[:, 1], b[:, 1]), float(np.nanstd(noisy)), chi2 / (2 * len(T) - 8)


def collect(args) -> None:
    curves: dict[float, dict[int, np.ndarray]] = {}
    for path in args.data.glob("U*_L*.csv"):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        worst = max(float(r["rhat"]) for r in rows)
        if worst > 1.02:
            raise ValueError(f"{path.name} is not in equilibrium: R-hat reaches {worst}.")
        table = np.array([[float(r[k]) for k in ("T", "binder", "binder_error")] for r in rows])
        curves.setdefault(float(rows[0]["U"]), {})[int(rows[0]["L"])] = table
    with open(args.data / "crossings.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["U", "L_small", "L_large", "T_cross", "error", "chi2_per_dof", "published_T_c", "relative_difference"])
        for U, by_size in sorted(curves.items()):
            for small, large in itertools.pairwise(sorted(by_size)):
                T, e, chi2 = crossing(by_size[small], by_size[large])
                shift = T / PUBLISHED[U] - 1
                out.writerow([U, small, large, f"{T:.5f}", f"{e:.5f}", f"{chi2:.2f}", PUBLISHED[U], f"{shift:.4f}"])
                print(f"U={U:g} L={small},{large}: {T:.5f}({e:.5f}) chi2 {chi2:.2f}, {shift:+.2%} from {PUBLISHED[U]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("--U", type=float, choices=sorted(PUBLISHED), required=True)
    r.add_argument("--L", type=int, required=True, help="even lattice size")
    r.add_argument("--temperatures", type=int, default=9)
    r.add_argument("--window", type=float, default=0.08, help="relative half width of the temperature range")
    r.add_argument("--chains", type=int, default=64)
    r.add_argument("--warmup", type=int, default=1000)
    r.add_argument("--sweeps", type=int, default=4000)
    r.add_argument("--block", type=int, default=50, help="sweeps per stored average")
    r.add_argument("--nodes", type=int, default=32)
    r.add_argument("--delay", type=int, default=16)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, default=HERE / "data")
    r.set_defaults(call=run)
    c = commands.add_parser("collect")
    c.add_argument("data", type=Path)
    c.set_defaults(call=collect)
    args = parser.parse_args()
    args.call(args)
