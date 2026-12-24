r"""Analytic and neural non-Gaussian states of the Holstein model, on a half-filled ring and for one electron.

$$
H=-\sum_i(c_i^\dagger c_{i+1}+\mathrm{h.c.})+\omega\sum_ib_i^\dagger b_i+g\sum_i(n_i-\nu)(b_i+b_i^\dagger)
$$

with $\nu=1/2$ for the ring of spinless fermions and $\nu=0$ for one electron. The states of `ring` have the electrons at
occupations n and the phonons in a wavefunction that depends on n:

    slater     Slater determinant, displacement linear in n, constant squeezing: the analytic states
    electrons  the same phonons, optimized again, with any electron wavefunction instead of a determinant
    polaron    displacement and squeezing from a network of n
    flow       the same followed by a normalizing flow of the coordinates that depends on n
    backflow   the same followed by a backflow of the coordinates

The first three trace the phonons and sum over all n, without statistical error. The last two sample n and the
coordinates. `one` compares the best Gaussian state in the frame of the electron with a backflow.

    python holstein.py ring --sites 6 --state backflow
    python holstein.py one --sites 6 --omega 0.5 --g 1.5 --path 1.2 1.3 1.4
    python holstein.py collect data
"""

import argparse
import copy
import itertools
import json
import time
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
from gaussianx import experiment as ex
from gaussianx import minimizers
from gaussianx.lattice import circulant_matrix
from gaussianx.operator import local
from gaussianx.transformations.coordinates import Chain, Coupling, pullback_log_amplitude
from gaussianx.vqs.conditional import Amplitude, Conditional, SqueezedTarget
from gaussianx.vqs.occupations import log_slater

import mcgaussianx as mc

HERE = Path(__file__).parent
POINT = ("model", "sites", "omega", "g", "exact_steps")
SAMPLING = ("width", "chains", "steps", "draws")


def lbfgs(energy, params, steps: int):
    """Minimize a function without statistical error."""
    result = minimizers.lbfgs(energy, params, gtol=1e-8, max_steps=steps, memory=30)
    return result.value, float(result.objective)


def network(q, *inputs):
    """Two hidden layers that commute with translations of the ring. `inputs` have one entry per site."""
    size = len(inputs[0])
    distance = (np.arange(size)[:, None] - np.arange(size)) % size
    layer = lambda kernel, v: jnp.einsum("oixy,iy->ox", kernel[:, :, distance], v)
    hidden = jnp.tanh(layer(q["first"], jnp.stack(inputs)) + q["shift"][0][:, None])
    hidden += jnp.tanh(layer(q["second"], hidden) + q["shift"][1][:, None])
    return layer(q["out"], hidden)


def network_params(rng, size: int, inputs: int, outputs: int, width: int, scale: float = 0.0) -> dict:
    normal = lambda *shape: jnp.asarray(rng.normal(size=shape))
    return {
        "first": normal(width, inputs, size) / np.sqrt(inputs * size),
        "second": normal(width, width, size) / np.sqrt(width * size),
        "shift": normal(2, width) / 10,
        "out": scale * normal(outputs, width, size),
    }


class Ring:
    """Half-filled ring with all of its electron configurations, and closed shells by the boundary condition."""

    def __init__(self, sites: int, omega: float, g: float):
        self.sites, self.omega, self.g, self.number = sites, omega, g, sites // 2
        rows = itertools.combinations(range(sites), self.number)
        self.n = np.asarray([np.isin(np.arange(sites), r).astype(int) for r in rows])
        self.index = np.zeros(1 << sites, int)
        self.index[self.n @ (1 << np.arange(sites))] = np.arange(len(self.n))
        i = np.arange(sites)
        self.pairs = np.stack((i, (i + 1) % sites), 1)
        self.bonds = np.concatenate((self.pairs, self.pairs[:, ::-1]))
        t = np.where(np.arange(sites) == sites - 1, 1.0 if self.number % 2 else -1.0, 1.0)
        self.hops = -jnp.asarray(np.concatenate((t, t)))
        h = np.zeros((sites, sites))
        h[self.bonds[:, 0], self.bonds[:, 1]] = self.hops
        self.h = h
        self.free = np.linalg.eigh(h)[1][:, : self.number]
        phonons = lambda n, m: omega / 4 * jnp.sum(m["xx"] + m["pp"] - 2) + g * m["x"] @ (n - 0.5)
        self.traced = local.Hopping(self.hops, jnp.asarray(self.bonds)), local.Diagonal(phonons)
        self.sampled = (
            mc.hopping(self.bonds, lambda t, c: t, self.hops, on="electron"),
            local.Kinetic(jnp.full(sites, omega), lambda c, s: {**c, "phonon": c["phonon"] + s}),
            local.Diagonal(
                lambda c, m: omega / 4 * jnp.sum(c["phonon"] ** 2 - 2) + g * c["phonon"] @ (c["electron"] - 0.5)
            ),
        )

    def table(self, q, n):
        """One real number per configuration. With closed shells the ground state has no signs."""
        return q[jnp.asarray(self.index)[n @ (1 << jnp.arange(self.sites))]]

    def logs(self, orbitals):
        """The table of a determinant."""
        return jax.vmap(log_slater, (None, 0))(orbitals, self.n).real

    @staticmethod
    def linear(q, n):
        """Mean of the coordinates and root of the inverse covariance of the analytic states."""
        return q["mean"] + q["displacement"] @ (n - 0.5), q["root"]

    def neural(self, q, n):
        """The same from a network, on top of a linear displacement that commutes with translations."""
        size = self.sites
        distance = (np.arange(size)[:, None] - np.arange(size)) % size
        out = network(q["network"], 2.0 * n - 1)
        root = circulant_matrix(q["root"]) + out[1:][distance, np.arange(size)[:, None]]
        return circulant_matrix(q["displacement"]) @ (n - 0.5) + out[0], root

    def energy(self, state):
        """Exact energy of a state with traced phonons."""
        p = jax.nn.softmax(jax.vmap(state.log_probability)(self.n))
        return p @ local.local_value(self.traced, state, jnp.asarray(self.n)).real

    def analytic(self, start: int, steps: int):
        """`slater` and `electrons` from one of twelve starts: strengths of the displacement and of a charge order."""
        rng = np.random.default_rng(start)
        noise = lambda *shape: jnp.asarray(0.03 * rng.normal(size=shape))
        strength, order = [0.2, 0.5, 0.8, 1.0][start % 4], start // 4 / 2
        size, x = self.sites, -2 * self.g / self.omega
        orbitals = np.linalg.eigh(self.h + order * np.diag((-1.0) ** np.arange(size)))[1][:, : self.number]
        density = np.sum(orbitals**2, 1) - 0.5
        phonons = {
            "mean": x * (1 - strength) * density + noise(size),
            "displacement": x * strength * np.eye(size) + noise(size, size),
            "root": np.eye(size) + noise(size, size),
        }
        control = Amplitude(orbitals + noise(size, self.number), log_slater)
        state, one = lbfgs(self.energy, Conditional(control, SqueezedTarget(), phonons, self.linear), steps)
        table = Amplitude(self.logs(state.control.params), self.table)
        _, two = lbfgs(self.energy, copy.replace(state, control=table), steps)
        return state, one, two

    def polaron(self, width: int, steps: int, seed: int):
        """`polaron` from free electrons."""
        size, rng = self.sites, np.random.default_rng(seed)
        unit = jnp.asarray(np.eye(size)[0])
        phonons = {
            "displacement": -0.6 * self.g / self.omega * unit,
            "root": unit,
            "network": network_params(rng, size, 1, 1 + size, width, 1e-3),
        }
        control = Amplitude(self.logs(jnp.asarray(self.free)), self.table)
        return lbfgs(self.energy, Conditional(control, SqueezedTarget(), phonons, self.neural), steps)


def coordinates(q, c, y):
    """Backflow of the scaled coordinates."""
    return network(q["backflow"], y, 2.0 * c["electron"] - 1)[0]


def determinant(q, n):
    """Electrons in a determinant with backflow, whose cost does not grow with the number of configurations."""
    return log_slater(q["orbitals"] * (1 + network(q["network"], 2.0 * n - 1).T), n)


def scale_and_shift(q, y):
    """Network of a layer of the flow. The occupations are data next to its parameters."""
    scale, shift = network(q[0], y, 2.0 * q[1] - 1)
    return jnp.tanh(scale), shift


def flow_state(state, layers: list) -> Amplitude:
    """A flow of the scaled coordinates, whose parameters depend on the occupations. It is unitary."""
    size = len(state.params["root"])
    active = [tuple((np.arange(size) % 2 == k % 2).tolist()) for k in range(len(layers))]
    electrons, phonons = state.control.log_psi, state.map

    def log_psi(q, c):
        n, x = c["electron"], c["phonon"]
        mean, root = phonons(q["target"], n)
        maps = Chain(tuple(Coupling((p, n), scale_and_shift, a) for p, a in zip(q["flow"], active, strict=True)))
        phonon = pullback_log_amplitude(lambda z: -z @ z / 4, maps.inverse, root.mT @ (x - mean))
        return electrons(q["control"], n) + jnp.linalg.slogdet(root)[1] / 2 + phonon

    return Amplitude({"control": state.control.params, "target": state.params, "flow": layers}, log_psi)


def optimize(state, operators, sampler, chains, args, path=()):
    """Minimize, and sample the final state. `path` are Hamiltonians to pass through before."""
    energy = lambda s, c: sum(term.local(s, c) for term in operators).real
    stages = [(H, step, shift) for H in path for step, shift in ((0.05, 1e-2), (0.05, 1e-3))]
    stages += [(operators, step, shift) for step, shift in ((0.05, 1e-2), (0.05, 1e-3), (0.02, 1e-3), (0.005, 1e-3))]
    for H, step, shift in stages:
        state, chains, _ = mc.minimize(
            state,
            H,
            sampler,
            chains,
            optax.sgd(step),
            steps=args.steps,
            draws=args.draws,
            natural=True,
            shift=shift,
            clip=5.0,
        )
    chains = sampler.warmup(state, chains, 200)
    chains, values = sampler.run(state, chains, 400, thin=2, observe=energy)
    result = mc.estimate(values)
    return {
        "energy": float(result.mean),
        "energy_error": float(result.error),
        "energy_rhat": float(result.rhat),
        "variance": float(np.var(values)),
        "acceptance": [round(float(a), 3) for a in chains.acceptance],
    }


def run_ring(args) -> list[dict]:
    ring = Ring(args.sites, args.omega, args.g)
    if args.state == "slater":
        rows = []
        for start in range(12):
            state, one, two = ring.analytic(start, args.exact_steps)
            p = jax.nn.softmax(jax.vmap(state.log_probability)(ring.n))
            order = abs((p @ ring.n - 0.5) @ (-1.0) ** np.arange(args.sites)) / args.sites
            rows += [
                {"state": "slater", "seed": start, "energy": one, "charge_order": float(order)},
                {"state": "electrons", "seed": start, "energy": two},
            ]
        return rows
    state, value = ring.polaron(16, args.exact_steps, args.seed)
    rows = [{"state": "polaron", "seed": args.seed, "energy": value}]
    if args.state == "polaron":
        return rows
    rng, size = np.random.default_rng(100 + args.seed), args.sites
    if args.electrons == "network":
        orbitals = ring.analytic(0, args.exact_steps)[0].control.params
        params = {"orbitals": orbitals, "network": network_params(rng, size, 1, ring.number, args.width)}
        state = copy.replace(state, control=Amplitude(params, determinant))
    if args.state == "flow":
        joint = flow_state(state, [network_params(rng, size, 2, 2, args.width) for _ in range(4)])
    else:
        params = {"backflow": network_params(rng, size, 2, 1, args.width)}
        joint = mc.sample_both(state, on="phonon", x="electron", backflow=coordinates, params=params)
    sampler = mc.Metropolis(
        [
            mc.Block(mc.exchange(ring.pairs), "electron", repeat=2 * size),
            mc.Block(mc.translate(), "phonon", repeat=4),
            mc.Block(mc.hamiltonian(), "phonon"),
        ]
    )
    key = jax.random.key(args.seed)
    n = jnp.asarray(ring.n)[jax.random.choice(key, len(ring.n), (args.chains,))]
    x = {"electron": n, "phonon": jax.vmap(lambda n: state.map(state.params, n)[0])(n)}
    chains = sampler.warmup(joint, sampler.init(key, joint, x), 200)
    result = optimize(joint, ring.sampled, sampler, chains, args)
    return [*rows, {"state": args.state, "seed": args.seed, "electrons": args.electrons} | result]


def cloud(q, c, y):
    """Backflow without translation symmetry, since the electron is at site 0."""
    hidden = jnp.tanh(q["first"] @ y + q["shift"][0])
    hidden += jnp.tanh(q["second"] @ hidden + q["shift"][1])
    return q["out"] @ hidden


def run_one(args) -> list[dict]:
    """One electron with total momentum zero. The coordinates are relative to it, and a hop translates them."""
    size, target = args.sites, SqueezedTarget()
    sites = np.arange(size)
    hops = jnp.asarray(np.stack((np.roll(sites, 1), np.roll(sites, -1))))

    def gaussian_energy(q, g):
        mean, root = q
        overlaps = jax.vmap(lambda p: target.log_overlap((mean[p], root[p]), q))(hops)
        m = target.moments(q, q)
        return -jnp.sum(jnp.exp(overlaps)) + args.omega / 4 * jnp.sum(m["xx"] + m["pp"] - 2) + g * m["x"][0]

    def gaussian(g):
        starts = [
            (jnp.zeros(size).at[0].set(-2 * g / args.omega * strength), jnp.eye(size)) for strength in (0.3, 0.6, 0.9)
        ]
        return min((lbfgs(lambda q: gaussian_energy(q, g), q, args.exact_steps) for q in starts), key=lambda r: r[1])

    def hamiltonian(g):
        def hop(t, c):
            return {"phonon": c["phonon"][hops]}, jnp.full(2, t)

        return (
            local.Connected(jnp.asarray(-1.0), hop),
            local.Kinetic(jnp.full(size, args.omega), lambda c, s: {"phonon": c["phonon"] + s}),
            local.Diagonal(lambda c, m: args.omega / 4 * jnp.sum(c["phonon"] ** 2 - 2) + g * c["phonon"][0]),
        )

    params, energy = gaussian(args.g)
    rows = [{"state": "gaussian", "energy": energy}]
    if args.path:
        params, _ = gaussian(args.path[0])
    rng, width = np.random.default_rng(args.seed), 48
    normal = lambda *shape: jnp.asarray(rng.normal(size=shape))
    q = {
        "first": normal(width, size) / np.sqrt(size),
        "second": normal(width, width) / np.sqrt(width),
        "shift": 0.3 * normal(2, width),
        "out": jnp.zeros((size, width)),
    }
    nothing = Amplitude(jnp.zeros(0), lambda q, x: jnp.zeros(()))
    state = Conditional(nothing, target, params, lambda q, x: q)
    state = mc.sample_both(state, on="phonon", backflow=cloud, params=q)
    sampler = mc.Metropolis(
        [mc.Block(mc.translate(), "phonon", repeat=2 * size), mc.Block(mc.hamiltonian(), "phonon", repeat=2)]
    )
    key = jax.random.key(args.seed)
    x = {"phonon": jnp.tile(params[0], (args.chains, 1))}
    chains = sampler.warmup(state, sampler.init(key, state, x), 200)
    path = [hamiltonian(g) for g in args.path]
    result = optimize(state, hamiltonian(args.g), sampler, chains, args, path)
    return [*rows, {"state": "backflow", "seed": args.seed, "path": args.path} | result]


def run(args) -> None:
    clock = time.perf_counter()
    rows = run_ring(args) if args.model == "ring" else run_one(args)
    point, sampling = ({k: getattr(args, k) for k in names if hasattr(args, k)} for names in (POINT, SAMPLING))
    args.out.mkdir(parents=True, exist_ok=True)
    name = f"{args.model}_N{args.sites}_w{args.omega:g}_g{args.g:g}"
    if args.model == "ring":
        name += f"_{args.state}" + "_network" * (args.electrons == "network")
        name += f"_e{args.exact_steps}" * (args.exact_steps != 200)
    elif args.path:
        name += "_path" + "-".join(f"{g:g}" for g in args.path)
    rows = [
        point | (sampling if "energy_error" in row else {}) | row | {"seconds": round(time.perf_counter() - clock, 1)}
        for row in rows
    ]
    (args.out / f"{name}_s{args.seed}.json").write_text(json.dumps(rows, indent=1) + "\n")
    print(json.dumps(rows), flush=True)


def collect(args) -> None:
    """Write `results.csv` with one row per state."""
    key = [*POINT[:-1], "state", "electrons", "path", "seed", POINT[-1], *SAMPLING]
    names = [*key, "energy", "energy_error", "energy_rhat", "variance", "charge_order"]
    rows = [row for f in args.data.glob("*.json") for row in json.loads(f.read_text())]
    # The runs of flow and backflow repeat the state from which they start. The lowest of them is kept.
    rows.sort(key=lambda row: -row["energy"])
    table = {tuple(str(row.get(k, "")) for k in key): row for row in rows}
    rows = sorted(table.values(), key=lambda row: [row[k] for k in key[:5]] + [str(row.get(k, "")) for k in key[5:]])
    lines = [[f"{v:.8g}" if isinstance(v := row.get(k, ""), float) else v for k in names] for row in rows]
    ex.write_rows(args.data / "results.csv", lines, names)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True, dest="model")
    for name in ("ring", "one"):
        p = commands.add_parser(name)
        p.add_argument("--sites", type=int, default=6)
        p.add_argument("--omega", type=float, default=1.0)
        p.add_argument("--g", type=float, default=1.5)
        p.add_argument("--steps", type=int, default=150, help="steps of each stage with samples")
        p.add_argument("--exact-steps", type=int, default=200, help="steps without statistical error")
        p.add_argument("--chains", type=int, default=1024)
        p.add_argument("--draws", type=int, default=2)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--out", type=Path, default=HERE / "data")
        p.set_defaults(call=run)
        if name == "ring":
            p.add_argument("--state", choices=("slater", "polaron", "flow", "backflow"), default="backflow")
            p.add_argument("--electrons", choices=("table", "network"), default="table")
            p.add_argument("--width", type=int, default=16)
        else:
            p.add_argument("--path", type=float, nargs="*", default=[], help="weaker couplings to start from")
    c = commands.add_parser("collect")
    c.add_argument("data", type=Path)
    c.set_defaults(call=collect)
    args = parser.parse_args()
    if args.model == "ring" and args.sites % 2:
        parser.error("half filling needs an even number of sites")
    with jax.enable_x64():
        args.call(args)
