r"""Local fermion operators under a unitary, without a matrix of the many-body space.

A density matrix $U\rho U^\dagger$ with $U=e^{\theta S}$ and $S^\dagger=-S$ has the purity of $\rho$ and the energy of
$\rho$ in the operator $U^\dagger HU$. For local $H$ and $S$ the series

$$U^\dagger HU=H+\theta\,[H,S]+\frac{\theta^2}{2}\,[[H,S],S]+\dots$$

consists of local terms, so its cost does not depend on the size of the many-body space. `rotate` returns the
terms and `connected_states` the elements of one row, which is what `renyi_flow` needs.

An operator is a dictionary from terms to coefficients. The term $(A,B,C)$ is
$\prod_{a\in A}c_a^\dagger\prod_{b\in B}c_b\prod_{c\in C}n_c$ with ascending modes, and each set is an integer
whose bit $k$ stands for mode $k$. The three sets are disjoint, which makes the terms unique.
"""

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

__all__ = ["commutator", "connected_states", "local_terms", "rotate", "sum_images"]

Terms = dict[tuple[int, int, int], complex]


def _modes(bits: int) -> list[int]:
    """Return the set bits in ascending order."""
    modes = []
    while bits:
        lowest = bits & -bits
        modes.append(lowest.bit_length() - 1)
        bits ^= lowest
    return modes


def _parity(bits: int) -> int:
    return 1 - 2 * (bits.bit_count() % 2)


def _times(terms: Mapping, k: int, dagger: bool) -> Terms:
    r"""Multiply from the right by $c_k^\dagger$ or $c_k$."""
    out, bit = defaultdict(float), 1 << k
    for (A, B, C), v in terms.items():
        # Signs of moving the new operator to its place among the ascending modes of A or of B.
        to_B = v * _parity(B >> k + 1)
        to_A = v * _parity(A >> k + 1) * (-1) ** B.bit_count()
        if dagger:
            if A & bit:
                continue
            if B & bit:
                out[A, B ^ bit, C] += to_B
                out[A, B ^ bit, C | bit] -= to_B
            else:
                out[A | bit, B, C & ~bit] += to_A
        elif A & bit:
            out[A ^ bit, B, C | bit] += to_A
        elif not (B | C) & bit:
            out[A, B | bit, C] += to_B
    return out


def _product(left: Mapping, term: tuple[int, int, int]) -> Terms:
    A, B, C = term
    word = [(k, True) for k in _modes(A)] + [(k, False) for k in _modes(B)]
    word += [(k, dagger) for k in _modes(C) for dagger in (True, False)]
    for k, dagger in word:
        left = _times(left, k, dagger)
    return left


def local_terms(words: Mapping[Sequence[tuple[int, int]], complex]) -> Terms:
    """Return the terms of a sum of words ((mode, dagger), ...), the format of `FermionOperator2nd.operators` in NetKet."""
    out = defaultdict(float)
    for word, v in words.items():
        terms = {(0, 0, 0): v}
        for k, dagger in word:
            terms = _times(terms, int(k), bool(dagger))
        for t, w in terms.items():
            out[t] += w
    return {t: v for t, v in out.items() if v != 0}


def commutator(X: Mapping, Y: Mapping) -> Terms:
    """Return $[X,Y]$ for an operator $Y$ whose terms contain an even number of fermion operators.

    Coefficients up to 1e-13 are dropped.
    """
    near = defaultdict(set)
    for t in Y:
        if (t[0] | t[1]).bit_count() % 2:
            raise ValueError("the terms of Y must contain an even number of fermion operators")
        for k in _modes(t[0] | t[1] | t[2]):
            near[k].add(t)
    out = defaultdict(float)
    for t, v in X.items():
        # Terms without a common mode commute.
        for s in set().union(*(near[k] for k in _modes(t[0] | t[1] | t[2]))):
            for u, w in _product({t: v * Y[s]}, s).items():
                out[u] += w
            for u, w in _product({s: v * Y[s]}, t).items():
                out[u] -= w
    return {t: v for t, v in out.items() if abs(v) > 1e-13}


def rotate(operator: Mapping, generator: Mapping, angle: float, *, order: int = 3) -> Terms:
    r"""Return the terms of $e^{-\theta S}\,O\,e^{\theta S}$ up to the given order in the angle $\theta$.

    A generator that removes the coupling of a hopping $K$ to doublons is $S=[D,K]$ with the number of doublons $D$.
    For $H=K+UD$ this happens to first order at $\theta=-1/U$.
    On a lattice with translations, rotate the terms of one site and use `sum_images`.
    """
    total, term = defaultdict(float, operator), operator
    for k in range(1, order + 1):
        term = {t: v * angle / k for t, v in commutator(term, generator).items()}
        for t, v in term.items():
            total[t] += v
    return dict(total)


def sum_images(terms: Mapping, permutations: Iterable[Sequence[int]], *, cutoff: float = 1e-9) -> Terms:
    """Return the sum of the images under permutations that send mode `k` to `p[k]`.

    Coefficients of the sum up to `cutoff` are dropped.
    """
    sets = [([_modes(bits) for bits in t], v) for t, v in terms.items()]
    out = defaultdict(float)
    for p in permutations:
        p = [int(k) for k in p]
        for (a, b, c), v in sets:
            image, sign = [], 1
            for modes in (a, b):
                bits = 0
                for k in modes:
                    # The images are put in ascending order one by one.
                    sign *= _parity(bits >> p[k] + 1)
                    bits |= 1 << p[k]
                image.append(bits)
            out[*image, sum(1 << p[k] for k in c)] += sign * v
    return {t: v for t, v in out.items() if abs(v) > cutoff}


def connected_states(
    terms: Mapping, n_modes: int, *, largest: int | None = None, drawn: int = 0
) -> Callable[[Array], tuple[Array, Array]]:
    r"""Return the function `connected(x)` of the states $y$ and elements $O(x,y)$ of a Hermitian operator.

    A state may appear more than once, and its elements then add. Padding has zero elements and $y=x$.

    Parameters
    ----------
    largest
        Number of states kept with their exact elements, those with the largest $|O(x,y)|$. `None` keeps all.
    drawn
        Number of further states, drawn from the others with probabilities proportional to $|O(x,y)|$, which makes
        sums over the row unbiased. The random numbers are a function of the occupations $x$, so a row is always the
        same, and its error averages out only over different $x$.
    """
    terms = terms or {(0, 0, 0): 0.0}
    order = sorted(terms)
    coefficients = jnp.asarray(1.0 * np.array([terms[t] for t in order]))
    moves = sorted({t[:2] for t in order})
    number = {move: i for i, move in enumerate(moves)}
    segment = jnp.asarray([number[t[:2]] for t in order])
    n_words = -(-n_modes // 32)

    def split(sets):
        words = b"".join(s.to_bytes(4 * n_words, "little") for s in sets)
        return jnp.asarray(np.frombuffer(words, "<u4").reshape(-1, n_words))

    # The sign of a move is the parity of the occupied modes in `below`, up to a constant from the moved modes.
    below, constant = [], []
    for A, B in moves:
        state, sign, mask = B, 1, 0
        for k in _modes(B)[::-1] + _modes(A)[::-1]:
            sign *= _parity(state & (1 << k) - 1)
            state ^= 1 << k
            mask ^= (1 << k) - 1
        below.append(mask)
        constant.append(sign * _parity(B & mask))
    below, constant = split(below), jnp.asarray(constant)
    created, removed = split([A for A, _ in moves]), split([B for _, B in moves])
    occupied = split([t[2] for t in order])
    keep = len(moves) if largest is None else min(largest, len(moves))
    modes = np.arange(n_modes)
    bits = jnp.asarray(1 << (modes % 32), jnp.uint32)

    def amplitudes(state):
        """Elements O(y,x) of all moves, without the signs."""
        present = jnp.all(state & occupied == occupied, 1)
        sums = jax.ops.segment_sum(jnp.where(present, coefficients, 0), segment, len(moves), indices_are_sorted=True)
        return jnp.where(jnp.all((state & removed == removed) & (state & created == 0), 1), sums, 0)

    def connected(x):
        state = jax.ops.segment_sum(jnp.where(x > 0.5, bits, 0).astype(jnp.uint32), modes // 32, n_words)
        a = amplitudes(state)
        _, move = jax.lax.top_k(jnp.abs(a), keep)
        element = a[move]
        if drawn and keep < len(moves):
            key = jax.random.key(0)
            for word in state:
                key = jax.random.fold_in(key, word)
            sums = jnp.cumsum(jnp.abs(a).at[move].set(0))
            rest = sums[-1]
            # One random offset for equally spaced points gives less noise than independent draws.
            points = (jax.random.uniform(key, dtype=sums.dtype) + jnp.arange(drawn)) / drawn * rest
            other = jnp.clip(jnp.searchsorted(sums, points, side="right"), 0, len(moves) - 1)
            size = jnp.abs(a[other])
            weight = jnp.where(rest > 0, a[other] / jnp.where(size > 0, size, 1) * rest / drawn, 0)
            move, element = jnp.concatenate((move, other)), jnp.concatenate((element, weight))
        parity = jnp.sum(jax.lax.population_count(state & below[move]), 1) % 2
        # Moves with a zero element may be impossible, and return x itself.
        y = jnp.where((element == 0)[:, None], state, state ^ (created[move] | removed[move]))
        y = (y[:, modes // 32] & bits != 0).astype(x.dtype)
        return y, jnp.conj(element) * constant[move] * jnp.where(parity == 1, -1, 1)

    return connected
