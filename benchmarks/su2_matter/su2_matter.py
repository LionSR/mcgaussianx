r"""SU(2) or SU(3) gauge theory with one species of staggered fermions on the line lambda = 4/g^2, for SU(2) as in arXiv:2607.26131.

The Hamiltonian of the paper has the hopping amplitude t/2 with staggered signs and the magnetic energy
lambda sum (1 - cos B_p), where cos B_p is the real part of the trace of a plaquette divided by the number of colors.
Energies are per site. With `--dimension 3` the lattice is cubic, and with `--pure` there are no fermions.

    python su2_matter.py run --g2 2.828427 --L 8      # about two minutes on an A100
    python su2_matter.py run --g2 2.828427 --L 2 --backflow    # fermions sampled, not in the paper
    python su2_matter.py run --g2 2.828427 --L 8 --maps --backflow --smaller 4 --single
    python su2_matter.py run --g2 2.828427 --L 12 --maps --backflow --smaller 8 --start data/<state of L=8>.eqx --single
    python su2_matter.py run --g2 4 --L 4 --colors 3 --maps --backflow --single --baryons 1
    python su2_matter.py run --g2 2 --L 4 --dimension 3 --pure --maps
    python su2_matter.py collect data
"""

import argparse
import copy
import json
import time
from dataclasses import dataclass
from functools import cache
from itertools import combinations
from math import comb
from pathlib import Path
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import optax
import scipy.linalg
from gaussianx import experiment as ex
from gaussianx.operator.local import local_value
from gaussianx.vqs.conditional import Amplitude

import mcgaussianx as mc
from mcgaussianx.gauge import (
    SU2,
    SU3,
    GaugeBackflow,
    GaugeLattice,
    GaugeMatter,
    KogutSusskind,
    Smearing,
    link_moves,
)

HERE = Path(__file__).parent


def constant(params, links):
    """Logarithm of a wavefunction of the links that is one everywhere."""
    return jnp.zeros(())


@jax.tree_util.register_dataclass
@dataclass(frozen=True, eq=False)
class ScaledElectric(KogutSusskind):
    """A test, not a Hamiltonian: the electric energy from derivatives of the fermion state is multiplied by `weight`."""

    weight: jax.Array
    hermitian: ClassVar[bool] = False
    """This energy is no expectation value of an operator, so both sides must be differentiated."""

    def densities(self, state, theta):
        terms = super().densities(state, theta)
        # The electric energy is that of Psi_G plus that of the fermions. The cross term is imaginary, and only the
        # real part of the energy is used.
        fermions = super().densities(copy.replace(state, control=Amplitude((), constant)), theta)["electric"]
        return terms | {"electric": terms["electric"] - (1 - self.weight) * fermions}


@jax.jit
def single_determinants(state, terms, x, solved):
    """Ratio of the determinants `solved` of a state with `starts` to the state itself, and this ratio times its local energy."""
    count = state.params["moving"].shape[1]

    def log_psi(state):
        return jax.vmap(lambda c: state.log_psi(state.params, c))(x)

    sampled = log_psi(state)

    def one(k):
        unit = jnp.zeros((2, count)).at[0, k].set(1.0)
        part = copy.replace(state, params=state.params | {"moving": unit})
        ratio = jnp.exp(log_psi(part) - sampled)
        return ratio, ratio * local_value(terms, part, x)

    return jax.lax.map(one, solved)


def lowest_superposition(args, state, terms, sampler, x, key, solved, draws=4):
    """The state with the best amplitudes of its first `solved` determinants, and chains for it that start at `x`.

    The other amplitudes are zero, and the minimization finds them. The matrices of hundreds of determinants need more
    samples: solving again between the stages of the minimization gave states with a much higher energy.

    The wavefunction is linear in the amplitudes. The matrices of the overlaps and of H between the determinants are
    means over samples of a superposition with amplitudes of equal modulus. Samples of the optimized state can miss
    configurations where another determinant is large, and then give levels that are much too low.
    """
    count = state.params["moving"].shape[1]
    used = jnp.arange(count) < solved
    phase = 2 * jnp.pi * jax.random.uniform(key, count)
    state = copy.replace(state, params=state.params | {"moving": used * jnp.array([jnp.cos(phase), jnp.sin(phase)])})
    chains = sampler.init(jax.random.fold_in(key, 0), state, x)

    parts, samples = [], draws * args.chains
    chunk = max(args.chunk // 4, 1)  # the local energies are in double precision here
    for _ in range(draws):
        chains = sampler.warmup(state, chains, args.warmup // draws)
        for i in range(0, args.chains, chunk):
            x = jax.tree.map(lambda v, i=i: v[i : i + chunk], chains.x)
            parts.append(single_determinants(state, terms, x, jnp.arange(solved)))
    ratio, energy = (np.concatenate(v, axis=1).astype(complex) for v in zip(*parts, strict=True))
    S, H = ratio.conj() @ ratio.T / samples, ratio.conj() @ energy.T / samples
    values, vectors = scipy.linalg.eig(H, S)
    best = np.zeros(count, complex)
    best[:solved] = vectors[:, np.argmin(values.real)]
    best *= np.sqrt(count) / np.linalg.norm(best)
    print(f"superposition {np.sort(values.real)[:3]}", flush=True)
    moving = jnp.asarray(np.stack([best.real, best.imag]), state.params["moving"].dtype)
    state = copy.replace(state, params=state.params | {"moving": moving})
    return state, sampler.warmup(state, sampler.init(jax.random.fold_in(key, 1), state, chains.x), args.warmup)


def starting_sites(args, lattice, occupied):
    """The sets of full sites from which the determinants of the superposition start.

    Without `--moving` the first set is `occupied`, the full sites of the traced state.
    """
    odd, even = (set(np.flatnonzero(lattice.signs == s).tolist()) for s in (-1, 1))
    sets = [set(occupied)]
    if args.moving:
        sets = [odd | set(A) for A in combinations(sorted(even), args.baryons)]
    if "pairs" in args.starts:
        sets += [A - {x} | {y} for A in sets for x in sorted(A & odd) for y in sorted(even - A)]
    if "shifted" in args.starts:
        moved = lattice.shifted(0, -1)
        sets += [{int(moved[x]) for x in A} for A in sets]
    return tuple(dict.fromkeys(tuple(sorted(A)) for A in sets))


def sampled_state(args, lattice, traced):
    """The traced state with orbitals that depend on the occupations, before their minimization."""
    superposed = args.starts or (args.moving and not args.hops)
    starts = starting_sites(args, lattice, traced.matter.occupied[0]) if superposed else ()
    charges = {"charges": tuple(args.charges), "determinants": args.determinants}
    added = [x for x in traced.matter.occupied[0] if lattice.signs[x] > 0]
    moving = tuple(added) if args.moving and args.hops else ()
    ansatz = GaugeBackflow(traced.matter, width=args.width, starts=starts, hops=args.hops, moving=moving, **charges)
    return ansatz.state(traced, jax.random.key(args.seed), string=args.string)


def sample_fermions(args, lattice, H, traced, links, start=None, checkpoint=None):
    """Let the orbitals of the optimized state depend on the occupations, and minimize again with both sampled.

    `start` are parameters from a smaller lattice. Then fewer steps with fewer samples are enough.
    With a file `checkpoint`, a job that was stopped continues where it was, and the values of all steps are saved.
    Returns the state, the sampler, configurations to start from, the energies per site and the observables.
    """
    joint = sampled_state(args, lattice, traced)
    if start is not None:
        # On a larger lattice the jumps of an added baryon are more, and start again at zero.
        new = {k: v for k, v in joint.params.items() if k == "jumps" and v.shape != start[k].shape}
        joint = copy.replace(joint, params=start | new)
    colors = lattice.group.colors
    terms, modes = H.sampled(), colors * lattice.n_sites
    hops = mc.Block(mc.exchange(lattice.exchanges()), "fermion", repeat=2 * modes)
    local, center = link_moves(lattice)
    blocks = [mc.Block(local, "link", repeat=2 * lattice.n_links), mc.Block(center, "link"), hops]
    if args.charges:
        colors_of_charges = mc.exchange([(2 * k, 2 * k + 1) for k in range(len(args.charges))])
        blocks.append(mc.Block(colors_of_charges, "charge", repeat=len(args.charges)))
    sampler = mc.Metropolis(blocks)
    full = np.repeat(np.isin(np.arange(lattice.n_sites), traced.matter.occupied[0]), colors).astype(int)
    first = {"link": links, "fermion": jnp.tile(jnp.asarray(full), (len(links), 1))}
    if args.charges:
        first["charge"] = jnp.tile(jnp.array([1, 0, 0, 1]), (len(links), len(args.charges) // 2))
    chains = sampler.warmup(joint, sampler.init(jax.random.key(args.seed), joint, first), args.warmup)
    key = jax.random.key(args.seed + 1)
    if joint.log_psi.__self__.starts:
        solved = comb(lattice.n_sites // 2, args.baryons) if args.moving else 1
        joint, chains = lowest_superposition(args, joint, terms, sampler, chains.x, jax.random.fold_in(key, 0), solved)
    steps = (args.backflow_steps if start is None else args.large_steps) // 3
    block = args.refresh or 10
    sgd = cache(optax.sgd)  # `mc.minimize` compiles again for a new optimizer
    stages = ((0.02, 1e-2), (0.02, 1e-3), (0.005, 1e-3))
    columns = ["energy", "variance", *(f"acceptance_{k}" for k in range(len(sampler.blocks))), "seconds"]

    def optimizer(stage):
        return sgd(min(stages[stage][0], 0.8 * float(H.longest_step)), momentum=args.momentum or None)

    def without_keys(chains, key):
        """The random keys as numbers, since a file cannot hold them otherwise."""
        keys = jax.random.key_data(jnp.stack((key, chains.key)))
        return {"chains": chains._replace(key=keys[1]), "keys": keys}

    def advance(saved):
        """The next `block` steps, or fewer at the end of a stage."""
        clock = time.perf_counter()
        state = copy.replace(joint, params=saved["params"])
        key, chain_key = jax.random.wrap_key_data(saved["keys"])
        chains = saved["chains"]._replace(key=chain_key)
        stage, done = divmod(saved["done"], steps)
        if args.refresh:
            # Chains that only continue cannot see a second maximum of |psi|^2 at high energy, which then grows.
            key, k = jax.random.split(key)
            new = lattice.random(k, (len(links),))
            x = chains.x | {"link": chains.x["link"].at[::8].set(new[::8])}
            chains = sampler.warmup(state, chains._replace(x=x), args.warmup // 4)
        count = min(block, steps - done)
        state, chains, h, memory = mc.minimize(
            state,
            terms,
            sampler,
            chains,
            optimizer(stage),
            steps=count,
            draws=2 if start is None else 1,
            natural=True,
            shift=max(stages[stage][1], args.shift),
            chunk=args.chunk,
            single=args.single,
            memory=saved["memory"] if done else optimizer(stage).init(state),
            keep_memory=True,
        )
        energy = np.asarray(h.value) / lattice.n_sites
        seconds = (time.perf_counter() - clock) / count
        history = saved["history"].copy()
        rows = history[saved["done"] : saved["done"] + count]
        rows[:] = np.stack([energy, h.variance, *h.acceptance, np.full(count, seconds)], axis=1)
        done = saved["done"] + count
        print(f"backflow {energy.mean():.5f} after {done} steps, {seconds:.1f} s per step", flush=True)
        arrays = without_keys(chains, key)
        return {"done": done, "params": state.params, "memory": memory, "history": history, **arrays}

    saved = {"done": 0, "params": joint.params, "memory": optimizer(0).init(joint), **without_keys(chains, key)}
    saved["history"] = np.zeros((len(stages) * steps, len(columns)))

    def finished(saved):
        return saved["done"] == len(stages) * steps

    if checkpoint is None:
        while not finished(saved):
            saved = advance(saved)
    else:
        saved = ex.Run(checkpoint.parent).checkpointed(saved, advance, finished, checkpoint.name)
        ex.write_rows(checkpoint.with_suffix(".history.csv"), saved["history"], columns)
    joint, history = copy.replace(joint, params=saved["params"]), saved["history"][:, 0].reshape(len(stages), steps)

    def observe(state, c):
        total = sum(term.local(state, c) for term in terms)
        return {
            "energy": total.real / lattice.n_sites,
            "imaginary": total.imag / lattice.n_sites,
            "cos": jnp.mean(lattice.plaquette_traces(c["link"]).real),
            "onsite": args.mass * jnp.repeat(lattice.signs, colors) @ c["fermion"] / lattice.n_sites,
        }

    return joint, sampler, first, history, observe


def problem(args):
    """The lattice, the Hamiltonian and the first state."""
    lattice = GaugeLattice((args.L,) * args.dimension, group={2: SU2, 3: SU3}[args.colors](), staggered=True)
    magnetic = getattr(args, "lam", 4 / args.g2)  # `phase_diagram.py` sets it independently
    odd = np.flatnonzero(lattice.signs < 0)
    # Every baryon fills another site, and these are as far apart as possible.
    even = np.flatnonzero(lattice.signs > 0)
    added = [even[k * len(even) // max(args.baryons, 1)] for k in range(args.baryons)]
    occupied = tuple(sorted(int(x) for x in (*odd, *added)))
    species = () if args.pure else (occupied,)
    couplings = (jnp.asarray(v) for v in (args.g2, magnetic, args.t / 2, args.mass))
    H = KogutSusskind(lattice, *couplings, jnp.zeros(len(species)))
    if args.fermion_electric != 1:
        fields = (lattice, H.g2, H.magnetic, H.t, H.mass, H.mu)
        H = ScaledElectric(*fields, jnp.asarray(args.fermion_electric))
    smearing = Smearing(args.map_layers, args.map_width)
    maps = {"dressing": smearing} if args.maps else {}
    if args.maps and species:
        maps["backflow"] = smearing
    state = GaugeMatter(lattice, species, args.degree, **maps).state(
        hopping=args.t, flux=0.8 * min(1.0, magnetic / args.g2)
    )
    return lattice, H, state


def trace_fermions(args, lattice, H, state):
    """Minimize with the fermions traced. Returns the state, its chains, the history and the configurations to start from."""
    local, center = link_moves(lattice)
    sampler = mc.Metropolis([mc.Block(local, repeat=4 * lattice.n_links), mc.Block(center)])

    # Half of the chains start at cos B_p = 1 and half at random. Every stage and the final sampling start again.
    # Chains that only continue never visit most configurations, and a state with maps can grow a second maximum of
    # |Psi_G|^2 there, at high energy.
    key = jax.random.key(args.seed)

    def mixed(key):
        return lattice.random(key, (args.chains,)).at[::2].set(lattice.uniform(1))

    def start(state, stage, sweeps):
        a, b = jax.random.split(jax.random.fold_in(key, stage))
        return sampler.warmup(state, sampler.init(b, state, mixed(a)), sweeps)

    if args.smaller:  # the state comes from a smaller lattice
        return state, sampler, None, [], mixed
    if not args.steps:  # the fermions are sampled from the start
        return state, sampler, start(state, 0, args.warmup), [], mixed

    history = []
    for stage, (step, shift) in enumerate(((0.05, 1e-2), (0.1, 1e-2), (0.1, 1e-2), (0.03, 1e-3))):
        chains = start(state, stage, args.warmup)
        shift = max(shift, args.shift)
        optimizer = optax.sgd(min(step, 0.8 * float(H.longest_step)))
        state, chains, h = mc.minimize(
            state,
            (H,),
            sampler,
            chains,
            optimizer,
            steps=args.steps // 4,
            draws=1,
            thin=2,
            natural=True,
            shift=shift,
            chunk=args.chunk,
        )
        history.append(np.asarray(h.value))
        print(f"traced {history[-1][-10:].mean() / lattice.n_sites:.5f}", flush=True)
    return state, sampler, start(state, len(history), 2 * args.warmup), history, mixed


def file_name(args) -> str:
    """The name of the files of a calculation, without their extension."""
    kind = (
        f"_d{args.dimension}" * (args.dimension != 2)
        + "_pure" * args.pure
        + f"_su{args.colors}" * (args.colors != 2)
        + f"_b{args.baryons}" * bool(args.baryons)
        + "_maps" * args.maps
        + f"{args.map_layers}x{args.map_width}" * (args.maps and (args.map_layers, args.map_width) != (1, 4))
        + "_backflow" * args.backflow
    )
    kind += f"_n{args.backflow_steps}" * (args.backflow and args.backflow_steps != 450)
    kind += f"_mom{args.momentum:g}" * bool(args.momentum) + f"_shift{args.shift:g}" * bool(args.shift)
    kind += f"_h{args.width}" * (args.backflow and args.width != 16)
    kind += "_moving" * args.moving + "".join(f"_{s}" for s in args.starts) + f"_hops{args.hops}" * bool(args.hops)
    kind += f"_charges{'-'.join(map(str, args.charges))}" * bool(args.charges)
    kind += "_string" * args.string
    kind += f"_d{args.determinants}" * (bool(args.charges) and args.determinants != 4)
    kind += f"_r{args.refresh}" * bool(args.refresh)
    kind += f"_from{args.smaller}" * bool(args.smaller) + f"_w{args.fermion_electric:g}" * (args.fermion_electric != 1)
    return f"L{args.L}_g{args.g2:.4g}_t{args.t:g}_m{args.mass:g}{kind}_s{args.seed}"


def new_starts(state, chains, chunk):
    """Let the chains far below the others in ln|psi|^2 start again at the positions of others, and count them.

    A random start can lead to a region of high energy with a negligible weight that a chain does not leave in any time
    that we can afford. This is done within the warmup, so that no samples are selected.
    """
    log_p = np.asarray(mc.sampling.over_samples(state.log_probability, chains.x, chunk=chunk))
    spread = 1.4826 * np.median(np.abs(log_p - np.median(log_p)))
    low = log_p < np.median(log_p) - 10 * spread
    source = np.arange(len(log_p))
    source[low] = np.resize(np.flatnonzero(~low), low.sum())
    return chains._replace(x=jax.tree.map(lambda v: v[source], chains.x)), int(low.sum())


def checkpoint(args) -> Path:
    return args.out / f"{file_name(args)}.checkpoint"


def run(args) -> None:
    clock = time.perf_counter()
    key = jax.random.key(args.seed)
    lattice, H, state = problem(args)
    grown = None
    if args.smaller:
        small = argparse.Namespace(**vars(args) | {"L": args.smaller, "smaller": 0})
        little, h, first = problem(small)
        matter = first.matter
        if args.start:
            first = sampled_state(small, little, first)
            first = copy.replace(first, params=ex.Run(args.start.parent).load_state(first.params, args.start.name))
        else:
            first, _, chains, *_ = trace_fermions(small, little, h, first)
            first = sample_fermions(small, little, h, first, chains.x, checkpoint=checkpoint(small))[0]
        grown = first.params
        if args.smaller < args.L:
            grown = grown | {"control": state.matter.enlarged(grown["control"], matter)}
        print(f"smaller lattice {time.perf_counter() - clock:.0f} s", flush=True)
    state, sampler, chains, history, mixed = trace_fermions(args, lattice, H, state)

    if args.backflow:
        links = chains.x if grown is None else mixed(jax.random.fold_in(key, 99))
        state, sampler, x, history, observe = sample_fermions(args, lattice, H, state, links, grown, checkpoint(args))
        x["link"] = mixed(jax.random.fold_in(key, 100))
        chains = sampler.init(jax.random.fold_in(key, 101), state, x)
        chains, replaced = new_starts(state, sampler.warmup(state, chains, args.warmup), args.chunk)
        chains = sampler.warmup(state, chains, args.warmup)
        chunk = args.chunk
    else:
        chunk = args.chunk if args.pure else None

        def observe(state, links):
            terms = {k: jnp.sum(v) for k, v in H.densities(state, links).items() if k != "chemical"}
            total = sum(terms.values())
            gauge = state if args.pure else state.control
            slope = jax.grad(lambda s: gauge.log_psi(gauge.params, lattice.group.displace(links, s)))
            loops = ((1, 2), (2, 1), (2, 2)) if args.pure else ()
            electric = args.g2 / 2 * jnp.sum(slope(jnp.zeros((lattice.n_links, lattice.group.dimension))) ** 2)
            return {
                **{k: v.real / lattice.n_sites for k, v in terms.items()},
                "energy": total.real / lattice.n_sites,
                "imaginary": total.imag / lattice.n_sites,
                "electric_of_links": electric / lattice.n_sites,
                "cos": jnp.mean(lattice.plaquette_traces(links).real),
                **{f"loop_{a}{b}": jnp.mean(lattice.wilson_loops(links, a, b).real) for a, b in loops},
            }

    chains, values = sampler.run(state, chains, args.draws, thin=5, observe=observe, chunk=chunk)
    values = {k: np.asarray(v, float) for k, v in values.items()}
    if not args.backflow:
        # The released data of the paper contain only this sum.
        values["fermions"] = 0 * values["energy"] if args.pure else values["hopping"] + values["onsite"]
    row = {
        "dimension": args.dimension,
        "pure": args.pure,
        "L": args.L,
        "g2": args.g2,
        "t": args.t,
        "mass": args.mass,
        "colors": args.colors,
        "baryons": args.baryons,
        "maps": args.maps,
        "map_layers": args.map_layers if args.maps else 0,
        "map_width": args.map_width if args.maps else 0,
        "backflow": args.backflow,
        "backflow_steps": args.backflow_steps if args.backflow else 0,
        "momentum": args.momentum,
        "shift": args.shift,
        "width": args.width,
        "moving": args.moving,
        "starts": " ".join(args.starts),
        "hops": args.hops,
        "charges": " ".join(map(str, args.charges)),
        "determinants": args.determinants if args.charges else 1,
        "string": args.string,
        "refresh": args.refresh,
        "smaller": args.smaller,
        "large_steps": args.large_steps if args.smaller else 0,
        "single": args.single,
        "fermion_electric": args.fermion_electric,
        "replaced_starts": replaced if args.backflow else 0,
        "steps": 4 * (args.steps // 4),
        "chains": args.chains,
        "warmup": args.warmup,
        "draws": args.draws,
        "seed": args.seed,
    }
    for name, v in values.items():
        e = mc.estimate(v)
        row |= {name: e.mean, f"{name}_error": e.error, f"{name}_rhat": e.rhat}
    row["variance"] = float((np.var(values["energy"]) + np.mean(values["imaginary"] ** 2)) * lattice.n_sites**2)
    half = len(history[-1]) // 2
    drift = float(history[-1][:half].mean() - history[-1][half:].mean())
    row["drift_of_energy"] = drift if args.backflow else drift / lattice.n_sites
    row["seconds"] = round(time.perf_counter() - clock, 1)
    args.out.mkdir(parents=True, exist_ok=True)
    ex.Run(args.out).save_state(state.params, f"{file_name(args)}.eqx")
    (args.out / f"{file_name(args)}.json").write_text(json.dumps(row, indent=1) + "\n")
    print(json.dumps(row), flush=True)


def collect(args) -> None:
    """Write `results.csv`, with the released value of the paper after every quantity that has one."""
    key = lambda r: (
        int(r["L"]),
        int(r.get("dimension", 2)),
        bool(r.get("pure", False)),
        int(r.get("colors", 2)),
        int(r.get("baryons", 0)),
        r.get("charges", ""),
        *(f"{float(r[k]):.4g}" for k in ("g2", "t", "mass")),
    )
    published = {key(r): r for r in ex.read_rows(HERE / "published.csv")}
    # The largest space comes last and has the lowest energy.
    exact = {
        key(r): r for name in ("exact_charges", "exact", "exact_general") for r in ex.read_rows(HERE / f"{name}.csv")
    }
    compared = ("energy", "fermions", "electric_of_links", "magnetic", "cos")
    names = [
        "dimension",
        "pure",
        "colors",
        "baryons",
        "L",
        "g2",
        "t",
        "mass",
        "maps",
        "map_layers",
        "map_width",
        "backflow",
        "backflow_steps",
        "momentum",
        "shift",
        "width",
        "moving",
        "starts",
        "hops",
        "charges",
        "determinants",
        "string",
        "refresh",
        "smaller",
        "large_steps",
        "single",
        "fermion_electric",
        "steps",
        "chains",
        "warmup",
        "draws",
        "seed",
        "energy_rhat",
        "variance",
        "drift_of_energy",
        "electric",
    ]
    absent = {"fermion_electric": 1.0, "backflow": False, "backflow_steps": 0, "colors": 2, "baryons": 0}
    absent |= {"dimension": 2, "pure": False}
    absent |= {"charges": "", "determinants": 1, "string": False}
    absent |= {
        "width": 16,
        "momentum": 0.0,
        "shift": 0.0,
        "moving": False,
        "starts": "",
        "hops": 0,
        "refresh": 0,
        "smaller": 0,
        "large_steps": 0,
        "single": False,
    }
    rows = [absent | json.loads(p.read_text()) for p in sorted(args.data.glob("*.json"))]
    for r in rows:  # older files have no size of the maps, which was fixed
        r.setdefault("map_layers", 1 if r["maps"] else 0)
        r.setdefault("map_width", 4 if r["maps"] else 0)
    table = []
    for r in sorted(
        rows,
        key=lambda r: (
            r["dimension"],
            r["pure"],
            r["colors"],
            r["baryons"],
            r["L"],
            r["maps"],
            r["map_layers"],
            r["map_width"],
            r["backflow"],
            -r["fermion_electric"],
            -r["g2"],
            -r["t"],
            r["mass"],
            r["charges"],
            r["string"],
            r["starts"],
            r["seed"],
        ),
    ):
        reference = published.get(key(r), {})
        values = [r.get(k, "") for k in names]
        for k in compared:
            # Runs with sampled fermions measure only the energy and the plaquettes.
            values += [r.get(k, ""), r.get(f"{k}_error", ""), reference.get(k, "")]
        # The factor on the electric energy of the fermions belongs to no Hamiltonian.
        values += [exact.get(key(r), {}).get(k, "") if r["fermion_electric"] == 1 else "" for k in ("energy", "cos")]
        table.append([f"{v:.6g}" if isinstance(v, float) else v for v in values])
    columns = [
        *names,
        *(f"{k}{end}" for k in compared for end in ("", "_error", "_published")),
        "energy_exact",
        "cos_exact",
    ]
    ex.write_rows(args.data / "results.csv", table, columns)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(required=True)
    r = commands.add_parser("run")
    r.add_argument("--g2", type=float, required=True)
    r.add_argument("--t", type=float, default=1.0)
    r.add_argument("--mass", type=float, default=0.5)
    r.add_argument(
        "--baryons", type=int, default=0, help="number added to half filling, each with one fermion per color"
    )
    r.add_argument("--colors", type=int, choices=(2, 3), default=2)
    r.add_argument("--L", type=int, default=4)
    r.add_argument("--dimension", type=int, choices=(2, 3), default=2, help="number of dimensions of space")
    r.add_argument("--pure", action="store_true", help="no fermions")
    r.add_argument("--degree", type=int, default=6, help="degree of the polynomial of the hopping matrix")
    r.add_argument("--maps", action="store_true", help="add gauge-equivariant maps of the links")
    r.add_argument("--map-layers", type=int, default=1, help="with --maps, number of layers")
    r.add_argument("--map-width", type=int, default=4, help="with --maps, channels of the network; 0 for constants")
    r.add_argument("--backflow", action="store_true", help="orbitals that depend on the occupations")
    r.add_argument("--backflow-steps", type=int, default=450)
    r.add_argument(
        "--momentum", type=float, default=0.0, help="with --backflow, momentum; 0.9 needs --shift 0.01 to be stable"
    )
    r.add_argument("--shift", type=float, default=0.0, help="smallest regularization of the metric")
    r.add_argument(
        "--refresh", type=int, default=0, help="with --backflow, steps after which 1/8 of the chains start at random"
    )
    r.add_argument(
        "--moving",
        action="store_true",
        help="with --backflow, let the added baryons start at any even site, or with --hops jump to any empty site",
    )
    r.add_argument(
        "--starts",
        nargs="+",
        choices=("shifted", "pairs"),
        default=[],
        help="with --backflow, add determinants with all filled sites shifted by one site, or with the fermions of one "
        "odd site moved to an empty even site",
    )
    r.add_argument(
        "--hops", type=int, default=0, choices=(0, 1, 2), help="with --backflow, largest number of hops of whole sites"
    )
    r.add_argument(
        "--charges", type=int, nargs="+", default=[], help="with --backflow, sites of static charges of SU(2)"
    )
    r.add_argument("--string", action="store_true", help="with --charges, start from an unbroken string")
    r.add_argument("--determinants", type=int, default=4, help="with --charges, the number of determinants")
    r.add_argument("--smaller", type=int, default=0, help="with --backflow, optimize first on a lattice of this size")
    r.add_argument(
        "--start",
        type=Path,
        help="with --smaller, the .eqx file of its optimized state; the same size as --L continues a minimization",
    )
    r.add_argument("--large-steps", type=int, default=150, help="with --smaller, steps on the lattice of size L")
    r.add_argument("--single", action="store_true", help="minimize the backflow in single precision")
    r.add_argument("--width", type=int, default=16, help="channels of the network of the backflow")
    r.add_argument(
        "--fermion-electric", type=float, default=1.0, help="test: factor on the electric energy of the fermion state"
    )
    r.add_argument("--chains", type=int, default=512)
    r.add_argument("--warmup", type=int, default=200)
    r.add_argument(
        "--steps",
        type=int,
        default=200,
        help="steps with traced fermions, whose metric needs much memory with --maps in three dimensions; "
        "0 with --backflow samples them from the start",
    )
    r.add_argument("--draws", type=int, default=8)
    r.add_argument("--chunk", type=int, default=128)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--out", type=Path, default=HERE / "data")
    r.set_defaults(call=run)
    c = commands.add_parser("collect")
    c.add_argument("data", type=Path)
    c.set_defaults(call=collect)
    args = parser.parse_args()
    if args.call is run and (args.smaller or args.refresh or args.momentum) and not args.backflow:
        parser.error("--smaller, --refresh and --momentum need --backflow")
    if args.call is run and args.start and not args.smaller:
        parser.error("--start needs --smaller")
    if args.call is run and args.charges and not args.backflow:
        parser.error("--charges needs --backflow")
    if args.call is run and args.string and not args.charges:
        parser.error("--string needs --charges")
    if args.call is run and args.moving and (not args.backflow or not args.baryons or (args.smaller and not args.hops)):
        parser.error("--moving needs --backflow and --baryons, and with --smaller also --hops")
    if args.call is run and args.starts and (not args.backflow or args.smaller or args.charges):
        parser.error("--starts needs --backflow, and does not work with --smaller or --charges")
    if args.call is run and args.hops and (not args.backflow or args.starts or args.charges):
        parser.error("--hops needs --backflow, and does not work with --starts or --charges")
    if args.call is run and not (args.steps >= 4 or (args.steps == 0 and args.backflow)):
        parser.error("--steps is at least 4, or 0 with --backflow")
    if args.call is run and args.pure and (args.backflow or args.baryons or args.fermion_electric != 1):
        parser.error("--pure does not work with --backflow, --baryons or --fermion-electric")
    with jax.enable_x64():
        args.call(args)
