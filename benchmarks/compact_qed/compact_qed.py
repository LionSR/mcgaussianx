r"""Compact QED in 2+1 dimensions, arXiv:2304.05916, on the 8x8 lattice.

`pure_gauge` is the ground-state energy of H = g^2/2 sum E^2 + 1/g^2 sum (1 - cos theta_p). `two_flavors` is
<cos theta_p> with two species at half filling, t = 1 and g_mag = -1. The two species start from the two
sublattices, which is a Neel state at strong coupling. Chains start half ordered and half random, except at
weak coupling, where random chains stay in sectors of the flux that they cannot leave.

`finite_density` adds the term -mu (N_1 - N_2) / 2. With `--mu` the two species share one determinant that mixes
them, and only the mean of N_1 - N_2 is fixed. With `--imbalance` this number is fixed, and mu is zero.

With `--maps`, the loops of Psi_G and the hopping matrix of the fermions contain links from a gauge-equivariant
network. With `--backflow`, the orbitals also depend on the occupations, and the fermions are sampled together with
the links, in as many further steps. With `--smaller`, their network is first optimized on a smaller lattice, which
is possible because its size does not depend on the lattice. Both go beyond the paper. Double precision is needed: the norm of the polynomial g is free, and
rounding errors make it drift.

    python compact_qed.py run pure_gauge --g2 1.0      # about a minute on an A100
    python compact_qed.py collect data
"""

import argparse
import copy
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from gaussianx import experiment as ex

import mcgaussianx as mc
from mcgaussianx import gauge
from mcgaussianx.gauge import GaugeBackflow, GaugeLattice, GaugeMatter, KogutSusskind, Smearing

HERE = Path(__file__).parent
PERIOD = 2 * np.pi


def problem(args) -> tuple[GaugeLattice, KogutSusskind, GaugeMatter, float]:
    """Lattice, Hamiltonian, ansatz, and the sign of the magnetic coupling."""
    lattice = GaugeLattice((args.L, args.L))
    odd, even = (tuple(int(x) for x in np.flatnonzero(lattice.signs == s)) for s in (-1, 1))
    mu, canted = 0.0, False
    if args.model == "pure_gauge":
        occupied, magnetic, t, degree = (odd,), 1 / args.g2, 0.0, 0
    else:
        occupied, magnetic, t, degree = (odd, even), -1.0, 1.0, args.degree
    if args.model == "finite_density":
        mu, canted = args.mu, args.imbalance is None
        if not canted:
            # One fermion per site in total, so that there are no static charges.
            half, extra = args.L // 2, args.imbalance // 2
            moved = [args.L * x + y for x, y in ((0, 0), (half, half), (0, half), (half, 0))][:extra]
            occupied = (tuple(sorted((*odd, *moved))), tuple(x for x in even if x not in moved))
    couplings = (jnp.asarray(float(v)) for v in (args.g2, magnetic, t, args.mass))
    H = KogutSusskind(lattice, *couplings, jnp.array([-mu / 2, mu / 2])[: len(occupied)])
    maps = {}
    if args.maps:
        maps["dressing"] = Smearing(1, 4)
        if args.model != "pure_gauge":
            maps["backflow"] = Smearing(1, 4)
    return lattice, H, GaugeMatter(lattice, occupied, degree, canted=canted, **maps), magnetic


def link_moves(lattice: GaugeLattice, on: str | None = None) -> list[mc.Block]:
    """Single links, closed lines around the torus, and sectors of the flux."""
    local, center = gauge.link_moves(lattice)
    return [
        mc.Block(local, on, repeat=2 * lattice.n_links),
        mc.Block(center, on, repeat=4),
        mc.Block(mc.shift(lattice.flux_quanta, period=PERIOD), on, repeat=8),
    ]


def sample_fermions(args, lattice, H, matter, state, links, network=None):
    """Add a backflow to the optimized `state` and minimize again, with samples of the links and the occupations.

    `network` are parameters to start from instead of a network whose output is zero.
    """
    joint = GaugeBackflow(matter, width=args.width).state(state, jax.random.key(args.seed))
    if network is not None:
        joint = copy.replace(joint, params=joint.params | {"network": network})
    terms, n = H.sampled(), lattice.n_sites
    moves = link_moves(lattice, "link")
    if args.L > 2:
        # Every proposal costs a determinant, so most of the links move together.
        together = mc.Block(mc.hamiltonian(0.05, steps=8, period=PERIOD), "link", repeat=2)
        moves = [together, *(copy.replace(m, repeat=r) for m, r in zip(moves, (4, 2, 2), strict=True))]
    hops = mc.Block(mc.exchange(lattice.exchanges(species=2)), "fermion", repeat=2 * n)
    sampler = mc.Metropolis([*moves, hops])
    occupied = np.concatenate([np.isin(np.arange(n), rows) for rows in matter.occupied]).astype(int)
    x = {"link": links, "fermion": jnp.tile(jnp.asarray(occupied), (len(links), 1))}
    chains = sampler.warmup(joint, sampler.init(jax.random.key(args.seed), joint, x), 50)
    history = []
    for step, shift in ((0.02, 1e-2), (0.02, 1e-3), (0.005, 1e-3)):
        joint, chains, h = mc.minimize(
            joint,
            terms,
            sampler,
            chains,
            optax.sgd(step),
            steps=args.steps // 3,
            draws=2,
            natural=True,
            shift=shift,
            chunk=args.chunk,
            single=args.single,
        )
        history.append(np.asarray(h.value))
        print(f"backflow {history[-1][-10:].mean():.4f} {float(h.variance[-10:].mean()):.4f}", flush=True)

    def observe(state, c):
        value = sum(term.local(state, c) for term in terms)
        return {"energy": value.real, "imaginary": value.imag, "cos": lattice.plaquette_traces(c["link"]).real.mean()}

    return joint, sampler, x, history, observe


def trace_fermions(args):
    """Minimize a state whose fermions are integrated out."""
    lattice, H, matter, magnetic = problem(args)
    # The frequencies of the pure gauge field do not depend on g, and the width of the flux scales like this.
    flux = np.sign(magnetic) * min(0.4 * np.sqrt(abs(magnetic) / args.g2), abs(magnetic) / (2 * args.g2))
    state = matter.state(hopping=min(1.0, 1 / args.g2), flux=float(flux), cant=0.05)
    sampler = mc.Metropolis(link_moves(lattice))
    key = jax.random.key(args.seed)
    x = jnp.tile(lattice.uniform(int(np.sign(magnetic))), (args.chains, 1))
    mixed = args.g2 >= args.mixed_above
    if mixed:
        x = x.at[args.chains // 2 :].set(lattice.random(key, (args.chains - args.chains // 2,)))
    chains = sampler.warmup(state, sampler.init(key, state, x), args.warmup)
    history = []
    longest = min(args.step, 0.8 * float(H.longest_step))
    for step, shift in ((longest, 1e-2), (longest, 1e-3), (longest / 4, 1e-3)):
        state, chains, h = mc.minimize(
            state,
            (H,),
            sampler,
            chains,
            optax.sgd(step),
            steps=args.steps // 3,
            draws=1,
            natural=True,
            shift=shift,
            chunk=args.chunk,
        )
        history.append(np.asarray(h.value))
    return state, sampler, x, history, longest, mixed


def spin_order(lattice: GaugeLattice, spins: np.ndarray, densities: np.ndarray) -> tuple[dict, list]:
    """Correlation ratio of Eq. (38) with its error, and the correlations of Eq. (37) for every displacement.

    Both are averages over the draws of every chain: `spins[chain, dx, dy]`, also averaged over the sites, and
    `densities[chain, species, site]`.
    """
    k = 2 * np.pi / lattice.shape[0]
    d = np.stack(np.indices(lattice.shape))
    phase = lambda q: np.cos(q[0] * d[0] + q[1] * d[1])
    order = phase((np.pi, np.pi))
    near = (phase((np.pi + k, np.pi)) + phase((np.pi, np.pi + k))) / 2

    def ratio(c):
        return 1 - np.sum(near * c) / np.sum(order * c)

    def disconnected(density):
        total = density.sum(0)
        product = np.einsum("sx,sy->xy", density, density) - np.outer(total, total) / len(density)
        return displaced(lattice, product)

    chains = len(spins)
    others = lambda v: (v.sum(0) - v) / (chains - 1)  # the mean without each chain
    jackknife = lambda v: np.sqrt((chains - 1) / chains * np.sum((v - v.mean(0)) ** 2, axis=0))
    mean, left = spins.mean(0), others(spins)
    row = {"afm_ratio": ratio(mean), "afm_ratio_error": jackknife(np.array([ratio(c) for c in left]))}
    connected = mean - disconnected(densities.mean(0))
    error = jackknife(left - np.array([disconnected(v) for v in others(densities)]))
    columns = (*d, mean, jackknife(left), connected, error)
    return {k: float(v) for k, v in row.items()}, list(zip(*(v.ravel().tolist() for v in columns), strict=True))


def displaced(lattice: GaugeLattice, matrix):
    """Average of `matrix[x, x + d]` over the sites x, for every displacement d."""
    x = np.stack(np.unravel_index(np.arange(lattice.n_sites), lattice.shape))
    y = np.ravel_multi_index(tuple(x[:, :, None] + x[:, None]), lattice.shape, mode="wrap")
    return matrix[np.arange(lattice.n_sites)[:, None], y].mean(0).reshape(lattice.shape)


def run(args) -> None:
    lattice, H, matter, magnetic = problem(args)
    clock = time.perf_counter()
    key = jax.random.key(args.seed)
    network = None
    if args.smaller:
        small = argparse.Namespace(**vars(args) | {"L": args.smaller})
        traced, _, x, *_ = trace_fermions(small)
        network = sample_fermions(small, *problem(small)[:3], traced, x)[0].params["network"]
    state, sampler, x, history, longest, mixed = trace_fermions(args)

    def observe(state, theta):
        terms = {k: jnp.sum(v) for k, v in H.densities(state, theta).items()}
        imaginary = sum(terms.values()).imag
        terms = {k: v.real for k, v in terms.items()}
        energy = sum(terms.values())
        traces = lattice.plaquette_traces(theta)
        flux = jnp.sum(jnp.angle(traces * np.sign(magnetic))) / PERIOD
        if args.spins:
            G = gauge.one_body(state, theta)
            terms["spins"] = displaced(lattice, gauge.spin_correlations(G))
            terms["densities"] = jnp.einsum("sxaxa->sx", G).real
        if matter.canted:
            terms["imbalance"] = -2 / args.mu * terms["chemical"]
        return {
            **terms,
            "energy": energy,
            "imaginary": imaginary,
            "cos": jnp.mean(traces.real),
            "sector": jnp.round(flux) ** 2,
        }

    if args.backflow:
        state, sampler, x, history, observe = sample_fermions(args, lattice, H, matter, state, x, network)
    # New chains for the final state, so that the result does not remember the optimization.
    chains = sampler.warmup(state, sampler.init(jax.random.fold_in(key, 1), state, x), 2 * args.warmup)
    chunk = args.chunk if args.backflow or args.spins else None
    chains, values = sampler.run(state, chains, args.draws, thin=args.thin, observe=observe, chunk=chunk)
    row = {
        "model": args.model,
        "L": args.L,
        "g2": args.g2,
        "degree": matter.degree,
        "maps": args.maps,
        "backflow": args.backflow,
        "smaller": args.smaller,
        "single": args.single,
        "steps": args.steps,
        "step": longest,
        "chains": args.chains,
        "seed": args.seed,
        "mixed_start": mixed,
    }
    correlations = []
    if args.spins:
        spins, densities = (np.asarray(values.pop(k)).mean(1) for k in ("spins", "densities"))
        order, correlations = spin_order(lattice, spins, densities)
        row |= order
    for name, v in values.items():
        e = mc.estimate(np.asarray(v, float))
        numbers = {name: e.mean, f"{name}_error": e.error, f"{name}_rhat": e.rhat}
        # A term that is identically zero has no error. Chains that are stuck at different values keep theirs.
        row |= {k: None if np.ptp(v) == 0 and not np.isfinite(n) else n for k, n in numbers.items()}
    row["variance"] = float(np.var(values["energy"]) + np.mean(np.asarray(values["imaginary"]) ** 2))
    row["drift_of_energy"] = float(
        history[-1][: len(history[-1]) // 2].mean() - history[-1][len(history[-1]) // 2 :].mean()
    )
    row["acceptance"] = [round(float(a), 3) for a in chains.acceptance]
    row["seconds"] = round(time.perf_counter() - clock, 1)
    point = f"g{args.g2:g}"
    if args.model == "finite_density":
        number = f"mu{args.mu:g}" if matter.canted else f"n{args.imbalance}"
        point += f"_m{args.mass:g}_{number}"
        row = {"mass": args.mass, "mu": args.mu} | ({} if matter.canted else {"imbalance": args.imbalance}) | row
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.model}_L{args.L}_{point}_d{matter.degree}{'_maps' * args.maps}{'_backflow' * args.backflow}_s{args.seed}.json"
    (args.out / name).write_text(json.dumps(row, indent=1) + "\n")
    if correlations:
        columns = ("dx", "dy", "full", "full_error", "connected", "connected_error")
        ex.write_rows((args.out / name).with_suffix(".spins.csv"), correlations, columns)
    print(json.dumps(row), flush=True)


def collect_density(rows: list[dict], data: Path) -> None:
    r"""Write `density.csv`: the lowest energy at every chemical potential, with the published states next to it.

    A state with a fixed number has the energy $E_0(\Delta N)-\mu\Delta N/2$, and the lowest of them is compared.
    """
    published, fixed = {}, {}
    for r in ex.read_rows(HERE / "published_density.csv"):
        # The massive case of the paper, m=1, is compared with m=0.5 after a shift by half of the sites, see README.md.
        L, mass = int(r["L"]), float(r["mass"])
        energies = published.setdefault((L, float(r["g2"]), mass / 2), {})
        energies[int(r["imbalance"])] = float(r["energy"]) - mass * L**2 / 2
    for r in rows:
        if r["mu"] == 0:
            energies = fixed.setdefault((r["L"], r["g2"], r["mass"]), {})
            energies[r["imbalance"]] = min(r["energy"], energies.get(r["imbalance"], np.inf))

    def lowest(energies, mu):
        # Exchanging the species reverses the imbalance, so the states with a positive one also serve a negative mu.
        return min(((e - abs(mu) * n / 2, n if mu > 0 else -n) for n, e in energies.items()), default=("", ""))

    names = [
        "L",
        "g2",
        "mass",
        "mu",
        "degree",
        "maps",
        "seed",
        "imbalance",
        "imbalance_error",
        "energy",
        "energy_error",
        "energy_rhat",
        "variance",
    ]
    table = []
    for r in sorted((r for r in rows if r["mu"]), key=lambda r: tuple(r[k] for k in names[:7])):
        point = r["L"], r["g2"], r["mass"]
        values = [
            *(r[k] for k in names),
            *lowest(fixed.get(point, {}), r["mu"]),
            *lowest(published.get(point, {}), r["mu"]),
        ]
        table.append([f"{v:.6g}" if isinstance(v, float) else v for v in values])
    ex.write_rows(data / "density.csv", table, [*names, "fixed", "fixed_imbalance", "published", "published_imbalance"])


def collect(args) -> None:
    """Write `results.csv` and `density.csv`, with the published values next to every point that has one."""
    published = {}
    for r in ex.read_rows(HERE / "published.csv"):
        # The horizontal axis of the flux figure is half the coupling of the Hamiltonian, see README.md.
        g2 = float(r["g2"]) * (2 if r["quantity"] == "two_flavors" else 1)
        published[r["quantity"], int(r["L"]), round(g2, 4)] = r["value"]
    references = {
        "pure_gauge": ("energy", ("pure_gauge", "pure_gauge_periodic_gaussian")),
        "two_flavors": ("cos", ("two_flavors", "determinantal_monte_carlo")),
    }
    names = [
        "model",
        "L",
        "g2",
        "maps",
        "backflow",
        "smaller",
        "degree",
        "steps",
        "step",
        "chains",
        "seed",
        "mixed_start",
        "energy",
        "energy_error",
        "energy_rhat",
        "variance",
        "cos",
        "cos_error",
        "cos_rhat",
        "sector",
        "sector_error",
        "sector_rhat",
        "drift_of_energy",
        "compared",
        "published",
        "reference",
    ]
    rows = [json.loads(p.read_text()) for p in args.data.glob("*.json")]
    collect_density([r for r in rows if r["model"] == "finite_density"], args.data)
    rows = [r for r in rows if r["model"] != "finite_density"]
    table = []
    for r in sorted(
        rows, key=lambda r: (r["model"], r["L"], r["maps"], r.get("backflow", False), r["g2"], r["degree"], r["seed"])
    ):
        r.setdefault("backflow", False)
        observable, sources = references[r["model"]]
        values = (published.get((source, r["L"], round(r["g2"], 4)), "") for source in sources)
        r |= {"compared": observable, **dict(zip(("published", "reference"), values, strict=True))}
        table.append([f"{v:.6g}" if isinstance(v, float) else v for v in (r.get(k, "") for k in names)])
    ex.write_rows(args.data / "results.csv", table, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("model", choices=("pure_gauge", "two_flavors", "finite_density"))
    r.add_argument("--g2", type=float, required=True)
    r.add_argument("--L", type=int, default=8)
    r.add_argument("--mass", type=float, default=0.0, help="staggered mass")
    density = r.add_mutually_exclusive_group()
    density.add_argument("--mu", type=float, default=0.0, help="finite_density: difference of the chemical potentials")
    density.add_argument("--imbalance", type=int, choices=range(0, 9, 2), help="finite_density: fixed N_1 - N_2")
    r.add_argument("--degree", type=int, default=6, help="degree of the polynomial of the hopping matrix")
    r.add_argument("--maps", action="store_true", help="add gauge-equivariant maps of the links")
    r.add_argument("--backflow", action="store_true", help="two_flavors: orbitals that depend on the occupations")
    r.add_argument("--width", type=int, default=16, help="channels of the network of the backflow")
    r.add_argument("--smaller", type=int, help="linear size of a lattice on which the network is optimized first")
    r.add_argument("--single", action="store_true", help="minimize the backflow in single precision")
    r.add_argument("--mixed-above", type=float, default=0.4, help="g2 from which half of the chains start at random")
    r.add_argument("--spins", action="store_true", help="two_flavors without --backflow: correlations of the spins")
    r.add_argument("--chains", type=int, default=512)
    r.add_argument("--warmup", type=int, default=100)
    r.add_argument("--steps", type=int, default=300)
    r.add_argument(
        "--step", type=float, default=0.1, help="imaginary time per step, shorter where it would be unstable"
    )
    r.add_argument("--draws", type=int, default=8)
    r.add_argument("--thin", type=int, default=5)
    r.add_argument("--chunk", type=int, default=64)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, default=HERE / "data")
    r.set_defaults(call=run)
    c = commands.add_parser("collect")
    c.add_argument("data", type=Path)
    c.set_defaults(call=collect)
    args = parser.parse_args()
    if args.call is run:
        if (args.model == "finite_density") != bool(args.mu or args.imbalance is not None):
            parser.error("finite_density needs --mu or --imbalance, and the other models have neither")
        if args.backflow and args.model != "two_flavors":
            parser.error("--backflow is for two_flavors")
        if args.spins and (args.model != "two_flavors" or args.backflow):
            parser.error("--spins is for two_flavors without --backflow")
        if args.smaller and not args.backflow:
            parser.error("--smaller needs --backflow")
        if args.mass and args.model != "finite_density":
            parser.error("only finite_density has a mass")
        if args.imbalance is not None and (args.L % 2 or args.imbalance >= args.L**2):
            parser.error("a fixed imbalance needs an even L and at least one fermion of each species")
        if (args.imbalance or 0) > 4 and args.L % 4:
            parser.error("an imbalance above 4 needs L divisible by 4")
    with jax.enable_x64():
        args.call(args)
