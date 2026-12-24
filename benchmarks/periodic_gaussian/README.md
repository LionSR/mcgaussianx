# Complex periodic Gaussian states for compact QED

Ground states and real-time evolution of U(1) gauge theory without fermions in 2+1 dimensions, after Bender, Emonts, Zohar and Cirac ([arXiv:2006.10038](https://arxiv.org/abs/2006.10038)), with `mcgaussianx.gauge.PeriodicGaussian`.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+\frac1{g^2}\sum_p(1-\cos\theta_p)
$$

![String tension, and Wilson loops and electric fields after quenches](figure.webp)

The state is a Gaussian in the electric basis, made periodic by a sum over integers. It has one complex parameter for every momentum. The sum converges quickly over heights at strong coupling and over windings of the plaquettes at weak coupling. Between them we enumerate the most important heights and sample the others. Energy, gradient and metric come from the same list of configurations, so the evolution conserves the energy as long as one list is used. A jump of the energy at a change of the list measures the error of the sum.

## Ground states

- **One plaquette.** The largest relative error of the energy is 0.55%, at $g^2=0.7$. The paper states about 0.5% near the same coupling.
- **Energy on 8×8.** The energies agree with those of the same states in the later paper [arXiv:2304.05916](https://arxiv.org/abs/2304.05916) within 0.05% at all 39 common couplings.
- **Infinite lattice.** The energies per plaquette agree with the published ones within 0.0002 for $g^2\le0.6$ and $g^2\ge1.7$, and within 0.004 between them. The paper does not state the sizes of the fit for $g^2=0.8$ and 0.9 apart from the largest, 14; we use 10, 12 and 14.
- **String tension at the two ends.** For $0.3\le g^2\le0.6$ the Wilson loops give the published values within 0.0001. For $g^2\ge3.4$ the static potential gives them within 0.0015.
- **Static potential, $1\le g^2\le3.2$.** Our tension is higher by about 1% to 11%. At $g^2=2$ the potential at distances 1 to 4 is 1.053, 2.125, 3.163 and 4.186, and the published one is 1.055, 2.127, 3.149 and 4.147. Three seeds differ by at most 0.006 at distance 4. The difference there is 0.1% of the total energy.
- **Wilson loops, $0.7\le g^2\le1$: not reproduced.**

| $g^2$ | lattice | ours, three seeds | published |
|---|---|---|---|
| 0.7 | 20×20 | 0.130, 0.134, 0.132 | 0.080 |
| 0.8 | 14×14 | 0.229, 0.231, 0.231 | 0.149 |
| 0.9 | 14×14 | 0.391, 0.320, 0.376 | 0.218 |
| 1 | 8×8 | 0.355, 0.332, 0.332 | 0.286 |

- **Weak-coupling law.** The paper fits $\sigma=c\sqrt{g^2/\pi^2}\,e^{-\nu_0\pi^2/g^2}$ for $0.5\le g^2\le0.9$ and finds $c=23.53$ and $\nu_0=0.318$, close to the theoretical 0.321. The same fit to the published points gives 23.52 and 0.318, so we read and fit them correctly. Our tensions give $\nu_0=0.376$ to 0.391.
- **A possible reason.** On 20×20 at $g^2=0.7$ the sum over windings with at most one pair gives a tension of 0.079, close to the published 0.080. The complete sum has a lower energy per plaquette, 0.8682 instead of 0.8695. The published value may therefore miss higher orders. This is our inference. The same truncation does not give the published values at 0.8 and 0.9. The output of this test is not stored here.

## Quenches without charges

Largest difference of the Wilson loops from the published curves:

| lattice | $g^2$ | largest difference | variation of our energy, relative |
|---|---|---|---|
| 3×3 | 2.5 → 4 | 0.0001 | $10^{-5}$ |
| 8×8, loops 1×1 to 4×4 | 0.5 → 4 | 0.0001 | $10^{-5}$ |
| 8×8, 10×10, 12×12 | 0.8 → 0.5 | 0.0005, 0.0009, 0.0007 | up to $9\times10^{-4}$ |
| 16×16, 18×18, 20×20 | 0.6 → 0.3 | 0.0020 | $2\times10^{-7}$ |

The 0.0020 of the last row is at $t=0$, in the ground state at $g^2=0.6$. We do not know its origin.

On 3×3 we also evolve the exact state. The $\mathbb Z_3$ theory reproduces the curve that the paper compares with. For U(1), heights up to 1 and up to 2 differ by 0.001. The variational Wilson loop differs from the exact U(1) one by at most 0.013, and the $\mathbb Z_3$ one by 0.025. The comparison with U(1) is not in the paper.

## Quench with two charges

Charges at distance 4 on 8×8, $g^2$ from 4 to 0.5. The first column gives the range of three runs with two seeds and two limits for renewing the configurations.

| quantity | ours | published |
|---|---|---|
| field on the string, $t=0$ | 0.986 to 0.987 | 0.996 |
| field on the string, $t=0.1$ | 0.861 to 0.868 | 0.867 |
| field on the string, $t=0.2$ | 0.654 to 0.658 | 0.595 |
| field on the string, $t\ge1$ | 0.322 | 0.322 |
| Wilson loop 1×1, $t=1.5$ | 0.720 | 0.728 |
| Wilson loop 1×1, $t=4$ | 0.368 to 0.369 | 0.406 |

The string dissolves and the field reaches the Coulomb value in both. Between $t=0.15$ and 0.4 our field is higher by up to 0.06, and the Wilson loop at later times is lower by up to 0.04. Our energy varies by less than 0.1%, and the paper states about 1% for this quench. Earlier runs with looser limits had an energy drift of 1% and a field lower by up to 0.2, so this quench is sensitive to the sum in the crossover. We trust our curve more for this reason, but this is no proof.

## Not done

- The comparison of the ground state on 3×3 with exact $\mathbb Z_3$ energies, and the variance of the electric field.
- The maps of the electric field after the quench with charges.
- Only the couplings 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 2.5 and 3 have three seeds. The others that need samples have one.

## Commands

```sh
python ground_states.py plaquette
python ground_states.py lattice --g2 0.5 --out raw     # up to three hours on one A100 near g2 = 0.7
python ground_states.py collect raw
python quenches.py run weak_12 --size 131072
python quenches.py run string --points 1201 --strict 4 --size 524288    # 8 minutes on one A100
python quenches.py exact
python quenches.py compare
python plot.py data figure.pdf
```

`published.csv` and `published_static.csv` hold the numbers read from the vector graphics of the paper, by the commands `published` of the two scripts. `data/lattice.csv` has all energies and Wilson loops, and `data/ground_states.csv` the fits. `data/string_seed1.csv` is the run with the second seed, and `data/string_strict12.csv` the one with stricter limits.
