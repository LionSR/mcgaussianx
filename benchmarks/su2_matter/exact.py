r"""Exact ground state of SU(2) or SU(3) links and one species of staggered fermions on the 2x2 torus.

The basis is gauge invariant: at every site, the invariant tensors of the four adjacent half-links and the
fermions of the site, found as the kernel of the raising operators. A link has one irreducible representation, shared by
its two ends. Hopping and plaquettes are products of invariant matrices of the sites, times the root of the ratio of
the dimensions for every link. The size of a representation is 2j for SU(2) and p + q for SU(3).

    python exact.py --g2 1.154701 --largest 2
    python exact.py --colors 3 --g2 4 --largest 1
    python exact.py --g2 4 --largest 4 --charges 0 3

With `--charges` two static charges of spin 1/2 are at the given sites, for SU(2). Their colors are part of the site.
"""

import argparse
import itertools
import time

import numpy as np
from scipy.linalg import null_space
from scipy.sparse import coo_array, csr_array, eye_array, kron
from scipy.sparse.linalg import LinearOperator, eigsh

# Sites 0..3 are (0,0), (0,1), (1,0), (1,1); link l = site for direction 0 and 4 + site for direction 1.
TO = [[2, 3, 0, 1], [1, 0, 3, 2]]
LINKS = [(x, TO[d][x]) for d in (0, 1) for x in range(4)]
# The half-links of a site: outgoing in the directions 0 and 1, then incoming ones.
HALF = [[x, 4 + x, LINKS.index((TO[0][x], x)), 4 + TO[1][x]] for x in range(4)]


class Representations:
    """Irreducible representations of SU(N) with real matrices of the raising operators, and their products with the fundamental one."""

    def __init__(self, colors, largest):
        self.labels = [
            tuple(sum(v[k:]) for k in range(colors))
            for v in itertools.product(range(largest + 1), repeat=colors - 1)
            for v in [(*v, 0)]
            if sum(v) <= largest
        ]  # rows of Young diagrams, the last of them empty
        self.size = np.array([m[0] for m in self.labels])
        self.boxes = np.array([sum(m) for m in self.labels])
        self.raising, self.weights = zip(*(self._matrices(m) for m in self.labels), strict=True)
        self.dimension = np.array([w.shape[1] for w in self.weights])
        N, k = colors, np.arange(1, colors + 1)
        self.casimir = np.array([(sum(m * (np.array(m) - 2 * k + N + 1)) - sum(m) ** 2 / N) / 2 for m in self.labels])
        fundamental = self._matrices((1,) + (0,) * (colors - 1))
        self.C = {}
        for J, a in enumerate(self.labels):
            for row in range(colors):
                b = np.array(a)
                b[row] += 1
                b = tuple(int(x) for x in b - b[-1])  # full columns are trivial
                if b in self.labels:
                    K = self.labels.index(b)
                    self.C[J, K] = self._product(fundamental, J, K)

    @staticmethod
    def _patterns(top):
        """Gelfand-Tsetlin patterns, from the row of length one to the row `top`. Those of `(1, 0, ...)` are the colors in order."""
        rows = [[top]]
        while len(rows[0][0]) > 1:
            rows = [
                [below, *p]
                for p in rows
                for below in itertools.product(*(range(a, b - 1, -1) for a, b in itertools.pairwise(p[0])))
            ]
        return [tuple(p) for p in rows]

    def _weights(self, top):
        """The differences of the numbers of neighbouring colors, zero for all of them in a singlet."""
        total = np.array([[0, *map(sum, p)] for p in self._patterns(top)])
        return -np.diff(np.diff(total, axis=1), axis=1).T

    def _matrices(self, top):
        patterns = self._patterns(top)
        index = {p: i for i, p in enumerate(patterns)}
        raising = np.zeros((len(top) - 1, len(patterns), len(patterns)))
        for p, i in index.items():
            shifted = [[m - j for j, m in enumerate(row)] for row in p]
            for k in range(len(top) - 1):
                for j, l in enumerate(shifted[k]):
                    new = [list(row) for row in p]
                    new[k][j] += 1
                    to = index.get(tuple(map(tuple, new)))
                    if to is None:
                        continue
                    below = shifted[k - 1] if k else []
                    value = np.prod([x - l for x in shifted[k + 1]]) * np.prod([x - l - 1 for x in below])
                    others = [(x - l) * (x - l - 1) for n, x in enumerate(shifted[k]) if n != j]
                    raising[k, to, i] = np.sqrt(abs(value / np.prod(others)))
        return raising, self._weights(top)

    def _product(self, fundamental, J, K):
        """Isometry `C[a, m, M]` from K to the product of the fundamental representation and J."""
        a, m, M = len(fundamental[0][0]), self.dimension[J], self.dimension[K]
        rows = []
        for f, j, k in zip(fundamental[0], self.raising[J], self.raising[K], strict=True):
            total = np.kron(f, np.eye(m)) + np.kron(np.eye(a), j)
            for x, y in ((total, k), (total.T, k.T)):
                rows.append(np.kron(x, np.eye(M)) - np.kron(np.eye(a * m), y.T))
        kernel = null_space(np.concatenate(rows))
        assert kernel.shape[1] == 1
        return kernel.reshape(a, m, M) * np.sqrt(M)


def create(colors):
    """Creation operators of the colors on one site, and the number of fermions in every state."""
    states = np.indices((2,) * colors).reshape(colors, -1)
    operators = np.zeros((colors, 2**colors, 2**colors))
    for a in range(colors):
        for source, n in enumerate(states.T):
            if not n[a]:
                operators[a, source + 2 ** (colors - 1 - a), source] = (-1.0) ** n[:a].sum()
    return operators, states.sum(0)


class Site:
    """Invariant tensors, and the matrices of invariant operators between them."""

    def __init__(self, irreps, colors, most, charged=False):
        self.irreps, self.colors, self.tensors, self.label = irreps, colors, {}, []
        self.creation, number = create(colors)
        raise_fermions = np.einsum("kij,klj->kil", self.creation[:-1], self.creation[1:])
        occupied = np.einsum("aij,aij->ai", self.creation, self.creation)
        weigh_fermions = occupied[:-1] - occupied[1:]
        if charged:  # the matter of the site is the product of the fermions and the colors of the static charge
            charge = irreps.labels.index((1,) + (0,) * (colors - 1))
            one, states = np.eye(colors), np.eye(2**colors)
            raise_fermions = np.kron(raise_fermions, one) + np.kron(states, irreps.raising[charge])
            weigh_fermions = np.repeat(weigh_fermions, colors, 1) + np.tile(irreps.weights[charge], 2**colors)
            self.creation, number = np.kron(self.creation, one), np.repeat(number, colors)
        full = len(number)
        for js in itertools.product(range(len(irreps.labels)), repeat=4):
            if sum(irreps.size[list(js)]) > most:
                continue
            flow = irreps.boxes[js[2]] + irreps.boxes[js[3]] - irreps.boxes[js[0]] - irreps.boxes[js[1]]
            for n in range(colors + 1):
                if (flow + n + charged) % colors:
                    continue
                keep = np.flatnonzero(n == number)
                # The outgoing half-links carry the conjugate representation.
                parts = [
                    -np.swapaxes(irreps.raising[j], 1, 2) if h < 2 else irreps.raising[j] for h, j in enumerate(js)
                ]
                weights = [-irreps.weights[j] if h < 2 else irreps.weights[j] for h, j in enumerate(js)]
                parts.append(raise_fermions[:, keep][:, :, keep])
                weights.append(weigh_fermions[:, keep])
                dims = [p.shape[1] for p in parts]
                size = np.prod(dims)
                raising, z = [csr_array((size, size)) for _ in range(colors - 1)], np.zeros((colors - 1, size))
                for h, (p, w) in enumerate(zip(parts, weights, strict=True)):
                    left, right = int(np.prod(dims[:h])), int(np.prod(dims[h + 1 :]))
                    for k in range(colors - 1):
                        raising[k] = raising[k] + kron(kron(eye_array(left), csr_array(p[k])), eye_array(right), "csr")
                        z[k] += np.kron(np.kron(np.ones(left), w[k]), np.ones(right))
                # A state of weight zero that cannot be raised is invariant.
                level = np.flatnonzero(np.all(abs(z) < 1e-9, axis=0))
                rows = [row[row.count_nonzero(axis=1) > 0] for row in (e[:, level].tocsr() for e in raising)]
                rows = np.concatenate([row.toarray() for row in rows])
                kernel = null_space(rows, lapack_driver="gesvd") if len(rows) else np.eye(len(level))
                if kernel.shape[1]:
                    v = np.zeros((size, kernel.shape[1]))
                    v[level] = kernel
                    tensor = np.zeros((*dims[:4], full, kernel.shape[1]))
                    tensor[:, :, :, :, keep] = v.reshape(*dims, -1)
                    self.tensors[js, n] = (len(self.label), tensor)
                    self.label += [(*js, n)] * kernel.shape[1]
        self.label = np.array(self.label)

    def raised(self, h, tensor, js, dagger):
        """Multiply half-link h by the components a of U, or of its complex conjugate. Yields representation and tensor[a, ...]."""
        for (J, K), C in self.irreps.C.items():
            if (K if dagger else J) == js[h]:
                C = np.swapaxes(C, 1, 2) if dagger else C
                yield (J if dagger else K), np.moveaxis(np.tensordot(C, tensor, (1, h)), 1, h + 1)

    def matrix(self, apply):
        """Entries (to, from, value) of an operator given by its action on one tensor."""
        rows = []
        for (js, n), (start, T) in self.tensors.items():
            for (ks, k), out in apply(js, n, T):
                if (ks, k) in self.tensors:
                    first, bra = self.tensors[ks, k]
                    M = np.tensordot(bra, out, (range(5), range(5)))
                    a, b = np.nonzero(abs(M) > 1e-12)
                    rows.append(np.stack((first + a, start + b, M[a, b]), 1))
        rows = np.concatenate(rows)
        return rows[:, 0].astype(int), rows[:, 1].astype(int), rows[:, 2]

    def hop(self, h, create):
        """Contract psi^dagger_a with U_a. at an outgoing half-link, or U_.b with psi_b at an incoming one."""

        def apply(js, n, T):
            k = n + 1 if create else n - 1
            for K, R in self.raised(h, T, js, False):
                F = self.creation if create else np.swapaxes(self.creation, 1, 2)
                yield ((*js[:h], K, *js[h + 1 :]), k), np.moveaxis(np.einsum("aij,a...jv->...iv", F, R), -2, 4)

        return self.matrix(apply)

    def corner(self, h, hd, i, di):
        """Contract U (or its conjugate) at half-link h with the same at half-link i."""

        def apply(js, n, T):
            for K, R in self.raised(h, T, js, hd):
                ks = (*js[:h], K, *js[h + 1 :])
                out = [list(self.raised(i, R[a], ks, di)) for a in range(self.colors)]
                for terms in zip(*out, strict=True):
                    yield ((*ks[:i], terms[0][0], *ks[i + 1 :]), n), sum(x[a] for a, (_, x) in enumerate(terms))

        return self.matrix(apply)


def grouped(entries, size):
    """Sparse columns: for every source the range of its entries."""
    to, source, value = entries
    order = np.argsort(source, kind="stable")
    count = np.bincount(source, minlength=size)
    return to[order], value[order], count, np.concatenate(([0], np.cumsum(count)[:-1]))


class Torus:
    def __init__(self, colors, largest, most, filling, charges=()):
        self.irreps, self.colors = Representations(colors, largest), colors
        charged = [x in charges for x in range(4)]
        kinds = {c: Site(self.irreps, colors, most, c) for c in set(charged)}
        self.sites = [kinds[c] for c in charged]
        D = len(self.irreps.labels)
        self.size = max(len(site.label) for site in kinds.values())
        # Join the sites one after the other on the links that they share.
        states = np.zeros((1, 0), int)
        for x in range(4):
            shared = [(h, y, HALF[y].index(l)) for h, l in enumerate(HALF[x]) for y in range(x) if l in HALF[y]]
            label = self.sites[x].label
            key = np.zeros(len(states), int)
            for i, (_, y, k) in enumerate(shared):
                key += self.sites[y].label[states[:, y], k] * D**i
            mine = sum((label[:, h] * D**i for i, (h, _, _) in enumerate(shared)), np.zeros(len(label), int))
            order = np.argsort(mine, kind="stable")
            low, high = np.searchsorted(mine[order], key), np.searchsorted(mine[order], key, "right")
            repeat = high - low
            index = np.repeat(np.arange(len(states)), repeat)
            offset = np.arange(len(index)) - np.repeat(np.cumsum(repeat) - repeat, repeat)
            states = np.column_stack((states[index], order[low[index] + offset]))
            states = states[self.numbers(states).sum(1) <= filling]
            # The total flux of the links that are already there, read at the first of their sites.
            ends = [(y, HALF[y].index(l)) for l in range(8) if (y := min(LINKS[l])) <= x]
            states = states[sum(self.irreps.size[self.sites[y].label[states[:, y], h]] for y, h in ends) <= most]
        states = states[self.numbers(states).sum(1) == filling]
        code = self.encode(states)
        order = np.argsort(code)
        self.states, self.code = states[order], code[order]

    def numbers(self, s):
        """Number of fermions on every site that the states `s` describe."""
        return np.stack([self.sites[x].label[s[:, x], 4] for x in range(s.shape[1])], 1)

    def encode(self, s):
        return ((s[:, 0] * self.size + s[:, 1]) * self.size + s[:, 2]) * self.size + s[:, 3]

    def representation(self, s, l):
        """Number of the representation of link `l`."""
        x = LINKS[l][0]
        return self.sites[x].label[s[:, x], HALF[x].index(l)]

    def product(self, factors, power, chunk):
        """Matrix of a product of site operators.

        `power` maps every link that the product changes to 1 for U and -1 for its conjugate.
        """
        factors, d = [(x, grouped(f, len(self.sites[x].label))) for x, f in factors], self.irreps.dimension
        rows, columns, values = [], [], []
        for start in range(0, len(self.states), chunk):
            source = np.arange(start, min(start + chunk, len(self.states)))
            s, v = self.states[source].copy(), np.ones(len(source))
            done = []
            for x, (to, value, count, first) in factors:
                old = s[:, x]
                r = count[old]
                i = np.repeat(np.arange(len(s)), r)
                e = first[old[i]] + np.arange(len(i)) - np.repeat(np.cumsum(r) - r, r)
                s, v, source = s[i], v[i] * value[e], source[i]
                s[:, x] = to[e]
                done.append(x)
                keep = np.ones(len(s), bool)
                # Once both ends of a link are changed, their spins must agree.
                for l in power:
                    a, b = LINKS[l]
                    if x in (a, b) and a in done and b in done:
                        keep &= (
                            self.sites[a].label[s[:, a], HALF[a].index(l)]
                            == self.sites[b].label[s[:, b], 2 + HALF[b][2:].index(l)]
                        )
                s, v, source = s[keep], v[keep], source[keep]
            for l, p in power.items():
                v = v * np.sqrt(d[self.representation(self.states[source], l)] / d[self.representation(s, l)]) ** p
            code = self.encode(s)
            row = np.minimum(np.searchsorted(self.code, code), len(self.code) - 1)
            inside = self.code[row] == code  # the others have more than the largest total flux
            row, source, v = row[inside], source[inside], v[inside]
            rows.append(row.astype(np.int32)), columns.append(source.astype(np.int32)), values.append(v)
        n = len(self.states)
        return coo_array(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))), shape=(n, n)
        ).tocsr()

    def terms(self, chunk=20000):
        """Electric energy, plaquettes, hopping and staggered number, each summed over the lattice."""
        s, sites = self.states, self.sites
        n = self.numbers(s)
        electric = sum(self.irreps.casimir[self.representation(s, l)] for l in range(8))
        mass = n @ np.array([1, -1, -1, 1])
        hopping = 0
        for l, (x, y) in enumerate(LINKS):
            # Jordan-Wigner sign: sites between the two, and the order of the site operators.
            hx, hy = HALF[x].index(l), 2 + HALF[y][2:].index(l)
            A = self.product([(y, sites[y].hop(hy, False)), (x, sites[x].hop(hx, True))], {l: 1}, chunk)
            low, high = min(x, y), max(x, y)
            sign = (-1.0) ** n[:, low:high].sum(1)  # of the source state, the column
            if x > y:  # psi_y acts first and removes one fermion below x
                sign = -sign
            if l >= 4 and x >= 2:  # the staggered sign of links along axis 1
                sign = -sign
            A.data *= sign[A.indices]
            hopping = hopping + A
        # tr U_0(x) U_1(x+0) U_0(x+1)^dagger U_1(x)^dagger
        flux = 0
        for x in range(4):
            right, up = TO[0][x], TO[1][x]
            far = TO[1][right]
            corners = [
                (x, sites[x].corner(0, False, 1, True)),
                (right, sites[right].corner(2, False, 1, False)),
                (far, sites[far].corner(3, False, 2, True)),
                (up, sites[up].corner(3, True, 0, True)),
            ]
            # The conjugate of U has the transposed matrix, so its weight is the inverse ratio.
            flux = flux + self.product(corners, {x: 1, 4 + right: 1, up: -1, 4 + x: -1}, chunk)
        flux.data /= self.colors  # in place, since the matrix is large
        return electric, flux, hopping, mass


def hamiltonian(diagonal, flux, hop, lam, t):
    """The Hamiltonian applied term by term. Summed matrices with their Hermitian conjugates take several times the memory.

    All entries are real, so the transpose is the Hermitian conjugate.
    """

    def apply(x):
        x = x.ravel()
        return diagonal * x - lam / 2 * (flux @ x + flux.T @ x) - t / 2 * (hop @ x + hop.T @ x)

    return LinearOperator(flux.shape, matvec=apply, dtype=float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--g2", type=float, nargs="+", required=True)
    p.add_argument("--lam", type=float, nargs="+", help="magnetic couplings, instead of 4/g2")
    p.add_argument("--colors", type=int, choices=(2, 3), default=2)
    p.add_argument("--largest", type=int, default=2, help="largest representation of a link: 2j, or p + q")
    p.add_argument("--flux", type=int, default=10**6, help="largest sum of the sizes over all links")
    p.add_argument("--fermions", type=int, help="their number, half filling if it is not given")
    p.add_argument("--charges", type=int, nargs=2, default=(), help="sites of two static charges, for SU(2)")
    p.add_argument("--count", action="store_true", help="only print the number of states")
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--mass", type=float, default=0.5)
    a = p.parse_args()
    if a.charges and a.colors != 2:
        p.error("static charges are written for SU(2), where a charge is its own conjugate")
    if a.charges and (len(set(a.charges)) != 2 or not set(a.charges) <= set(range(4))):
        p.error("--charges needs two different sites from 0 to 3")
    clock = time.time()
    torus = Torus(a.colors, a.largest, a.flux, 2 * a.colors if a.fermions is None else a.fermions, a.charges)
    print(
        f"SU({a.colors}) largest {a.largest} flux {a.flux}: {torus.size} tensors at a site, "
        f"{len(torus.states)} states, {time.time() - clock:.0f} s",
        flush=True,
    )
    if a.count:
        return
    electric, flux, hop, mass = torus.terms()
    for name, A in (("flux", flux), ("hopping", hop)):
        print(name, "entries", A.nnz, flush=True)
    for g2, lam in [(x, y) for x in a.g2 for y in a.lam or [4 / x]]:
        H = hamiltonian(g2 / 2 * electric + a.mass * mass + 4 * lam, flux, hop, lam, a.t)
        w, v = eigsh(H, k=1, which="SA", tol=1e-8)
        v = v[:, 0]
        e = lambda A, v=v: (v.conj() @ (A @ v)).real
        sizes = np.array([torus.irreps.size[torus.representation(torus.states, l)] for l in range(8)])
        edge = np.sum(abs(v[sizes.sum(0) >= a.flux - 1]) ** 2)
        top = sizes.max(0) == a.largest
        parts = {"hopping": -a.t * e(hop)}  # the same as the mean with its conjugate
        parts["mass"] = a.mass * np.sum(abs(v) ** 2 * mass)
        parts["electric"] = g2 / 2 * np.sum(abs(v) ** 2 * electric)
        print(
            f"g2 {g2:.6f} lambda {lam:.6f} energy/site {w[0] / 4:.6f} cos {e(flux) / 4:.6f}",
            *(f"{name} {value / 4:.6f}" for name, value in parts.items()),
            f"weight at the largest {np.sum(abs(v[top]) ** 2):.1e} at the largest sum {edge:.1e}",
            f"{time.time() - clock:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
