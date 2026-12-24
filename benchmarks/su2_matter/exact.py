r"""Exact ground state of SU(2) links and one species of staggered fermions on the 2x2 torus at half filling.

The basis is gauge invariant: at every site, the invariant tensors of the four adjacent half-links and the
fermions of the site, found as the kernel of the generators. A link has one spin j <= jmax, shared by its two ends.
Hopping and plaquettes are products of invariant matrices of the sites, times sqrt((2j+1)/(2j'+1)) for every link.

    python exact.py --g2 1.154701 --twice-jmax 2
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


def spin(J):
    """Matrices x, y, z of the spin J/2, with m = J/2, J/2 - 1, ..."""
    j = J / 2
    m = j - np.arange(J + 1)
    up = np.diag(np.sqrt(j * (j + 1) - m[1:] * (m[1:] + 1)), 1)
    return np.array([(up + up.T) / 2, (up - up.T) / 2j, np.diag(m)])


def clebsch(J, K):
    """Isometry `C[a, m, M]` from spin K/2 to spin 1/2 times spin J/2, for K = J +- 1, real."""
    s, j = spin(1), spin(J)
    plus = lambda v: v[0] + 1j * v[1]
    total = np.kron(plus(s), np.eye(J + 1)) + np.kron(np.eye(2), plus(j))
    z = np.kron(s[2], np.eye(J + 1)) + np.kron(np.eye(2), j[2])
    top = np.diag(np.isclose(np.diag(z), K / 2).astype(float))
    kernel = np.linalg.svd(np.concatenate((total, np.eye(2 * J + 2) - top)))[2][-1].conj()
    kernel = (kernel / kernel[np.argmax(abs(kernel))]).real
    states = [kernel / np.linalg.norm(kernel)]
    for _ in range(K):
        v = (total.conj().T @ states[-1]).real
        states.append(v / np.linalg.norm(v))
    return np.array(states).T.reshape(2, J + 1, K + 1)


# Fermions of a site: |0>, up|0>, down|0>, up down|0>.
CREATE = np.zeros((2, 4, 4))
CREATE[0][1, 0] = CREATE[0][3, 2] = 1
CREATE[1][2, 0], CREATE[1][3, 1] = 1, -1
NUMBER = np.array([0, 1, 1, 2])


class Site:
    """Invariant tensors, and the matrices of invariant operators between them."""

    def __init__(self, D, most):
        self.D, self.tensors, self.label = D, {}, []
        fermion = np.einsum("aij,cab,bkj->cik", CREATE, spin(1), CREATE)
        plus = lambda J: csr_array((J[0] + 1j * J[1]).real)
        for js in itertools.product(range(D), repeat=4):
            for n in range(3):
                if (sum(js) + n) % 2 or sum(js) > most:
                    continue
                keep = np.flatnonzero(n == NUMBER)
                parts = [-np.swapaxes(spin(j), 1, 2) if h < 2 else spin(j) for h, j in enumerate(js)]
                parts.append(fermion[:, keep][:, :, keep])
                dims = [p.shape[1] for p in parts]
                size = np.prod(dims)
                raising, z = csr_array((size, size)), np.zeros(size)
                for h, p in enumerate(parts):
                    left, right = int(np.prod(dims[:h])), int(np.prod(dims[h + 1 :]))
                    raising = raising + kron(kron(eye_array(left), plus(p)), eye_array(right), "csr")
                    z += np.kron(np.kron(np.ones(left), np.diag(p[2]).real), np.ones(right))
                # A state with z = 0 that cannot be raised is invariant.
                level = np.flatnonzero(abs(z) < 1e-9)
                up = np.flatnonzero(abs(z - 1) < 1e-9)
                kernel = null_space(raising[up][:, level].toarray()) if len(up) else np.eye(len(level))
                if kernel.shape[1]:
                    v = np.zeros((size, kernel.shape[1]))
                    v[level] = kernel
                    full = np.zeros((*dims[:4], 4, kernel.shape[1]))
                    full[:, :, :, :, keep] = v.reshape(*dims, -1)
                    self.tensors[js, n] = (len(self.label), full)
                    self.label += [(*js, n)] * kernel.shape[1]
        self.label = np.array(self.label)
        self.C = {(J, K): clebsch(J, K) for J in range(D) for K in (J - 1, J + 1) if 0 <= K < D}

    def raised(self, h, tensor, js, dagger):
        """Multiply half-link h by the components a of U, or of its complex conjugate. Yields spin and tensor[a, ...]."""
        J = js[h]
        for K in (J - 1, J + 1):
            if 0 <= K < self.D:
                C = np.swapaxes(self.C[K, J], 1, 2) if dagger else self.C[J, K]
                yield K, np.moveaxis(np.tensordot(C, tensor, (1, h)), 1, h + 1)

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
                F = CREATE if create else np.swapaxes(CREATE, 1, 2)
                yield ((*js[:h], K, *js[h + 1 :]), k), np.moveaxis(np.einsum("aij,a...jv->...iv", F, R), -2, 4)

        return self.matrix(apply)

    def corner(self, h, hd, i, di):
        """Contract U (or its conjugate) at half-link h with the same at half-link i."""

        def apply(js, n, T):
            for K, R in self.raised(h, T, js, hd):
                ks = (*js[:h], K, *js[h + 1 :])
                out = [list(self.raised(i, R[a], ks, di)) for a in (0, 1)]
                for (L, x), (_, y) in zip(*out, strict=True):
                    yield ((*ks[:i], L, *ks[i + 1 :]), n), x[0] + y[1]

        return self.matrix(apply)


def grouped(entries, size):
    """Sparse columns: for every source the range of its entries."""
    to, source, value = entries
    order = np.argsort(source, kind="stable")
    count = np.bincount(source, minlength=size)
    return to[order], value[order], count, np.concatenate(([0], np.cumsum(count)[:-1]))


class Torus:
    def __init__(self, D, most, filling=4):
        self.site = site = Site(D, most)
        label = site.label
        self.size = len(label)
        # Join the sites one after the other on the links that they share.
        states = np.zeros((1, 0), int)
        for x in range(4):
            shared = [(h, y, HALF[y].index(l)) for h, l in enumerate(HALF[x]) for y in range(x) if l in HALF[y]]
            key = sum((label[states[:, y], k] * D**i for i, (_, y, k) in enumerate(shared)), np.zeros(len(states), int))
            mine = sum((label[:, h] * D**i for i, (h, _, _) in enumerate(shared)), np.zeros(self.size, int))
            order = np.argsort(mine, kind="stable")
            low, high = np.searchsorted(mine[order], key), np.searchsorted(mine[order], key, "right")
            repeat = high - low
            index = np.repeat(np.arange(len(states)), repeat)
            offset = np.arange(len(index)) - np.repeat(np.cumsum(repeat) - repeat, repeat)
            states = np.column_stack((states[index], order[low[index] + offset]))
            states = states[label[states, 4].sum(1) <= filling]
            # The total flux of the links that are already there, read at the first of their sites.
            ends = [(y, HALF[y].index(l)) for l in range(8) if (y := min(LINKS[l])) <= x]
            states = states[sum(label[states[:, y], h] for y, h in ends) <= most]
        states = states[label[states, 4].sum(1) == filling]
        code = self.encode(states)
        order = np.argsort(code)
        self.states, self.code = states[order], code[order]

    def encode(self, s):
        return ((s[:, 0] * self.size + s[:, 1]) * self.size + s[:, 2]) * self.size + s[:, 3]

    def spins(self, s, l):
        x = LINKS[l][0]
        return self.site.label[s[:, x], HALF[x].index(l)]

    def product(self, factors, power, chunk):
        """Matrix of a product of site operators.

        `power` maps every link that the product changes to 1 for U and -1 for its conjugate.
        """
        factors = [(x, grouped(f, self.size)) for x, f in factors]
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
                            self.site.label[s[:, a], HALF[a].index(l)]
                            == self.site.label[s[:, b], 2 + HALF[b][2:].index(l)]
                        )
                s, v, source = s[keep], v[keep], source[keep]
            for l, p in power.items():
                v = v * np.sqrt((self.spins(self.states[source], l) + 1) / (self.spins(s, l) + 1.0)) ** p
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
        s, site = self.states, self.site
        n = site.label[s, 4]
        electric = sum(self.spins(s, l) / 2 * (self.spins(s, l) / 2 + 1) for l in range(8))
        mass = n @ np.array([1, -1, -1, 1])
        hopping = 0
        for l, (x, y) in enumerate(LINKS):
            # Jordan-Wigner sign: sites between the two, and the order of the site operators.
            hx, hy = HALF[x].index(l), 2 + HALF[y][2:].index(l)
            A = self.product([(y, site.hop(hy, False)), (x, site.hop(hx, True))], {l: 1}, chunk)
            low, high = min(x, y), max(x, y)
            sign = (-1.0) ** n[:, low:high].sum(1)  # of the source state, the column
            if x > y:  # psi_y acts first and removes one fermion below x
                sign = -sign
            A.data *= sign[A.indices]
            hopping = hopping + A
        # tr U_0(x) U_1(x+0) U_0(x+1)^dagger U_1(x)^dagger
        flux = 0
        for x in range(4):
            right, up = TO[0][x], TO[1][x]
            far = TO[1][right]
            corners = [
                (x, site.corner(0, False, 1, True)),
                (right, site.corner(2, False, 1, False)),
                (far, site.corner(3, False, 2, True)),
                (up, site.corner(3, True, 0, True)),
            ]
            # The conjugate of U has the transposed matrix, so its weight is the inverse ratio.
            flux = flux + self.product(corners, {x: 1, 4 + right: 1, up: -1, 4 + x: -1}, chunk)
        flux.data /= 2  # in place, since the matrix is large
        return electric, flux, hopping, mass


def hamiltonian(diagonal, flux, hop, lam, t):
    """The Hamiltonian applied term by term. Summed matrices with their Hermitian conjugates take several times the memory.

    All entries are real, so the transpose is the Hermitian conjugate.
    """

    def apply(x):
        x = x.ravel()
        return diagonal * x + lam / 2 * (flux @ x + flux.T @ x) - t / 2 * (hop @ x + hop.T @ x)

    return LinearOperator(flux.shape, matvec=apply, dtype=float)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--g2", type=float, nargs="+", required=True)
    p.add_argument("--twice-jmax", type=int, default=2)
    p.add_argument("--flux", type=int, default=10**6, help="largest sum of 2j over all links")
    p.add_argument("--count", action="store_true", help="only print the number of states")
    p.add_argument("--t", type=float, default=1.0)
    p.add_argument("--mass", type=float, default=0.5)
    a = p.parse_args()
    clock = time.time()
    torus = Torus(a.twice_jmax + 1, a.flux)
    print(
        f"jmax {a.twice_jmax / 2} flux {a.flux}: {torus.size} tensors, {len(torus.states)} states, {time.time() - clock:.0f} s",
        flush=True,
    )
    if a.count:
        return
    electric, flux, hop, mass = torus.terms()
    for name, A in (("flux", flux), ("hopping", hop)):
        print(name, "entries", A.nnz, flush=True)
    for g2 in a.g2:
        lam = 4 / g2
        H = hamiltonian(g2 / 2 * electric + a.mass * mass + 4 * lam, flux, hop, lam, a.t)
        w, v = eigsh(H, k=1, which="SA", tol=1e-8)
        v = v[:, 0]
        e = lambda A, v=v: (v.conj() @ (A @ v)).real
        spins = np.array([torus.spins(torus.states, l) for l in range(8)])
        edge = np.sum(abs(v[spins.sum(0) >= a.flux - 1]) ** 2)
        top = spins.max(0) == a.twice_jmax
        parts = {"hopping": -a.t * e(hop)}  # the same as the mean with its conjugate
        parts["mass"] = a.mass * np.sum(abs(v) ** 2 * mass)
        parts["electric"] = g2 / 2 * np.sum(abs(v) ** 2 * electric)
        print(
            f"g2 {g2:.6f} energy/site {w[0] / 4:.6f} cos {-e(flux) / 4:.6f}",
            *(f"{name} {value / 4:.6f}" for name, value in parts.items()),
            f"weight at jmax {np.sum(abs(v[top]) ** 2):.1e} at the largest flux {edge:.1e}",
            f"{time.time() - clock:.0f} s",
            flush=True,
        )


if __name__ == "__main__":
    main()
