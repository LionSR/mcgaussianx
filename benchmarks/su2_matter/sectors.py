"""Compare two SU(3) states on 2x2 for every set of fermion numbers of the sites.

    python sectors.py --g2 2

One state has a single determinant. The other also has the determinants with one filled site moved (`--starts pairs`)
and is close to the exact ground state. The set 31|20 has 3 and 1 fermions on the odd sites and 2 and 0 on the even
ones; sets that differ by exchanging the two odd or the two even sites are added. Writes `sectors_g2_<g2>.csv` with

- `weight` and `weight_single`: the probabilities of the set in the two states,
- `overlap`: the overlap |<a|b>|^2 / (<a|a><b|b>) of the parts of the two states in the set. For sets that are added
  together it is the mean weighted by their probabilities in the second state,
- `samples`: the number of samples of the second state in the set.
"""

import argparse
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from gaussianx import experiment as ex
from su2_matter import problem, sample_fermions, trace_fermions

SETTINGS = {"L": 2, "colors": 3, "t": 1.0, "baryons": 0, "moving": False, "degree": 6, "maps": True, "backflow": True}
SETTINGS |= {"backflow_steps": 450, "width": 16, "single": True, "charges": [], "determinants": 4, "string": False}
SETTINGS |= {"smaller": 0, "large_steps": 150, "refresh": 0, "steps": 200, "chains": 512, "warmup": 200, "chunk": 128}
SETTINGS |= {"fermion_electric": 1.0, "momentum": 0.0, "shift": 0.0, "dimension": 2, "pure": False, "hops": 0}
SETTINGS |= {"map_layers": 1, "map_width": 4}


def solve(args):
    """For one determinant and for `pairs`: the optimized state, its sampler and chains for it."""
    args = argparse.Namespace(**SETTINGS, g2=args.g2, mass=args.mass, seed=args.seed)
    lattice, H, traced = problem(args)
    # The traced state does not depend on `starts`, so both states continue the same one.
    traced, _, first, _, mixed = trace_fermions(args, lattice, H, traced)
    for starts in ([], ["pairs"]):
        args.starts = starts
        state, sampler, x, *_ = sample_fermions(args, lattice, H, traced, first.x)
        x["link"] = mixed(jax.random.key(args.seed + 100))
        chains = sampler.init(jax.random.key(args.seed + 101), state, x)
        yield state, sampler, sampler.warmup(state, chains, 2 * args.warmup)


def samples(state, other, sampler, chains, draws):
    """The ratio of `other` to `state` and the fermion numbers of the sites, sampled from `state`."""

    @jax.jit
    def measure(x):
        log = [jax.vmap(lambda c, s=s: s.log_psi(s.params, c))(x) for s in (state, other)]
        return jnp.exp(log[1] - log[0]), x["fermion"].reshape(len(log[0]), 4, 3).sum(-1)

    out = []
    for _ in range(draws):
        chains = sampler.warmup(state, chains, 5)
        out.append(jax.tree.map(np.asarray, measure(chains.x)))
    return [np.concatenate(v) for v in zip(*out, strict=True)]


def overlap(ratio):
    return abs(ratio.mean()) ** 2 / np.mean(abs(ratio) ** 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--g2", type=float, required=True)
    parser.add_argument("--mass", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--draws", type=int, default=64)
    args = parser.parse_args()
    with jax.enable_x64():
        (single, *of_single), (many, *of_many) = solve(args)
        ratio, n = samples(many, single, *of_many, args.draws)
        _, n_single = samples(single, many, *of_single, args.draws)

    # The odd sites of the 2x2 lattice are 1 and 2.
    def names(numbers):
        parts = [[*sorted(a[[1, 2]])[::-1], *sorted(a[[0, 3]])[::-1]] for a in numbers]
        return np.array(["".join(map(str, p)) for p in parts])

    name, name_single = names(n), names(n_single)
    code = n @ 4 ** np.arange(4)
    rows, best = [], 0.0
    for k in np.unique(name):
        inside = sum(np.mean(code == c) * overlap(ratio[code == c]) for c in np.unique(code[name == k]))
        best += inside
        weight = np.mean(name == k)
        rows.append([f"{k[:2]}|{k[2:]}", weight, np.mean(name_single == k), inside / weight, int(np.sum(name == k))])
    rows.sort(key=lambda r: -r[1])
    print(f"overlap {overlap(ratio):.4f}, with the best factor for every set {best:.4f}")
    modulus = abs(ratio)
    print(f"with the phases of the second state {overlap(modulus):.4f}, with its moduli {overlap(ratio / modulus):.4f}")
    difference = abs(1 - np.mean(ratio.conj()) / np.mean(modulus**2) * ratio) ** 2
    small = modulus < np.median(modulus) / 2
    share = difference[small].sum() / difference.sum()
    print(f"samples with less than half of the median ratio: {small.mean():.4f}, with {share:.2f} of the difference")
    rows = [[f"{v:.4f}" if isinstance(v, float) else v for v in r] for r in rows]
    columns = ["odd|even", "weight", "weight_single", "overlap", "samples"]
    ex.write_rows(Path(__file__).parent / f"sectors_g2_{args.g2:g}.csv", rows, columns)


if __name__ == "__main__":
    main()
