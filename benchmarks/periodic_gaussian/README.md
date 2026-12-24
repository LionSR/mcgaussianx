# Complex periodic Gaussian states for compact QED

Ground states and real-time evolution of U(1) gauge theory without fermions in 2+1 dimensions, after Bender, Emonts, Zohar and Cirac ([arXiv:2006.10038](https://arxiv.org/abs/2006.10038)), with `mcgaussianx.gauge.PeriodicGaussian`.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+\frac1{g^2}\sum_p(1-\cos\theta_p)
$$

![String tension, and Wilson loops and electric fields after quenches](figure.webp)

The state is a Gaussian in the electric basis, made periodic by a sum over integers. It has one complex parameter for every momentum. The sum converges quickly over heights at strong coupling and over windings of the plaquettes at weak coupling. Between them we enumerate the most important heights and sample the others. Energy, gradient and metric come from the same list of configurations, so the evolution conserves the energy as long as one list is used. A jump of the energy at a change of the list measures the error of the sum.

## Ground states

- **One plaquette.** The largest relative error of the energy is 0.55%, at $g^2=0.7$. The paper states about 0.5% near the same coupling.
- **Energy on 8×8.** The energies agree with those of the same states in the later paper [arXiv:2304.05916](https://arxiv.org/abs/2304.05916) within 0.06% at all 39 common couplings.
- **Infinite lattice.** The energies per plaquette agree with the published ones within 0.0002 for $g^2\le0.6$ and $g^2\ge1.7$, and within 0.004 between them. The paper does not state the sizes of the fit for $g^2=0.8$ and 0.9 apart from the largest, 14; we use 10, 12 and 14.

### String tension

The paper fits the static potential on 8×8 with $V(d)=\sigma d+bV_\mathrm{Coul}(d)$, and the Wilson loops with $\ln W=c-\sigma R_1R_2-2a(R_1+R_2)$ for sides up to half the lattice that differ by at most one. We take $V_\mathrm{Coul}=2E_C/g^2$ with the Coulomb energy $E_C$ of its appendix. This choice gives the stated $\sigma=1.001$ and $b=0.146$ from the published points at $g^2=2$. At $g^2=0.5$ our Wilson loops give $\sigma=0.0128$, $a=0.132$ and $c=0.349$, and the paper states 0.013, 0.132 and 0.349.

**The two methods agree with the paper where the sums converge quickly. The crossover is not reproduced.**

| $g^2$ | static potential, ours | published | Wilson loops, ours | published |
|---|---|---|---|---|
| 0.3 to 0.5 | 0.0000 | 0.0000 to 0.0001 | within 0.0001 of the paper | 0.007 to 0.013 |
| 0.6 | 0.001 | 0.003 | 0.0182 | 0.0182 |
| 0.7 | 0.009 | 0.104 | 0.103, 0.089, 0.110 | 0.080 |
| 0.8 | 0.110, 0.094, 0.100 | 0.332 | 0.191, 0.199, 0.190 | 0.149 |
| 0.9 | 0.386, 0.380, 0.380 | 0.383 | 0.293, 0.240, 0.298 | 0.218 |
| 1 | 0.496, 0.485, 0.496 | 0.441 | 0.355, 0.332, 0.332 | 0.286 |
| 1.2 | 0.618, 0.620, 0.623 | 0.595 | 0.554, 0.586, 0.599 | 0.459 |
| 1.5 | 0.811, 0.806, 0.778 | 0.747 | 0.905, 0.849, 0.882 | 0.837 |
| 2 | 1.028, 1.030, 1.025 | 1.001 | 1.174, 1.180, 1.241 | 1.210 |
| 3 | 1.490, 1.484, 1.485 | 1.482 | 1.592 | 1.491 |
| 4 | 1.982 | 1.989 | 1.867 | 2.009 |

Several values are three seeds. The paper prefers the Wilson loops up to $g^2=1.4$ and the potential above.

- **Potential, $g^2\ge1.5$.** Our tension is higher by up to 9% below $g^2=2$ and by at most 3% between 2 and 3.2. From 3.3 on it is lower by 0.4% to 0.7%. At $g^2=2$ the potential at distances 1 to 4 is 1.053, 2.125, 3.163 and 4.186 for the first seed, and the published one is 1.055, 2.127, 3.149 and 4.147. Our three seeds differ by at most 0.006 at distance 4. The difference there is 0.1% of the total energy.
- **Potential, $g^2=0.7$ and 0.8.** The published values are 3 to 12 times ours. The paper does not use them for its result.
- **Wilson loops, $0.7\le g^2\le1.4$.** Ours are higher by 10% to 37% up to $g^2=1.3$, and lower by 32% at 1.4. The fit is poorly determined here: loops below $10^{-4}$ are noisy, and without them the tension at 0.7 is 0.130 to 0.134 (`sigma_large_loops`). The fit also depends on the lattice. The independent audit of this record found 0.04 to 0.05 on 10×10 and 12×12 at $g^2=0.7$ with these large loops only, in runs that are not stored here.
- **Weak-coupling law.** The paper fits $\sigma=c\sqrt{g^2/\pi^2}\,e^{-\nu_0\pi^2/g^2}$ to the Wilson loops for $0.5\le g^2\le0.9$ and finds $c=23.53$ and $\nu_0=0.318$, close to the theoretical 0.321. The same fit to the published points gives 23.52 and 0.318. Our tensions give $\nu_0=0.341$ to 0.359 and $c=36$ to 51.
- **Cause.** We do not know it. The energies of these states agree with the paper, and the audit found the same energies and loops with a separate program. Noise in the small loops of either calculation is possible.
- **Convergence.** For $0.7\le g^2\le3.3$ the parameters come from samples. The column `largest_force` then holds their relative scatter, up to 0.17 for the least important ones.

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
| Wilson loop 1×1, $t=0$ | 0.029 | 0.027 |
| field on the string, $t=0.1$ | 0.861 to 0.868 | 0.867 |
| field on the string, $t=0.2$ | 0.654 to 0.658 | 0.595 |
| field on the string, $t\ge1$ | 0.322 | 0.322 |
| Wilson loop 1×1, $t=1.5$ | 0.720 | 0.728 |
| Wilson loop 1×1, $t=4$ | 0.368 to 0.369 | 0.406 |

The string dissolves and the field reaches the Coulomb value in both. Between $t=0.15$ and 0.4 our field is higher by up to 0.06, and the Wilson loop at later times is lower by up to 0.04. Our energy varies by less than 0.1%, and the paper states about 1% for this quench. Earlier runs with looser limits had an energy drift of 1% and a field lower by up to 0.2, so this quench is sensitive to the sum in the crossover. Those runs are not stored here. We trust our curve more for this reason, but this is no proof.

The ground state before this quench is optimized with all heights that have at most three nonzero entries. Moving the whole string by one row needs four, which the check of the list cannot see. The audit estimates an error of the energy of about 0.001.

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

`published.csv` and `published_static.csv` hold the numbers read from the vector graphics of the paper, by the commands `published` of the two scripts. `data/lattice.csv` has all energies and Wilson loops, and `data/ground_states.csv` the fits. `data/string_seed1.csv` is the run of the charges with `--seed 1`, and `data/string_strict12.csv` the one with `--strict 12`. All quenches without charges use `--size 131072` and the other defaults.
