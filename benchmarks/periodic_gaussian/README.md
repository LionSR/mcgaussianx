# Complex periodic Gaussian states for compact QED

Ground states and real-time evolution of U(1) gauge theory without fermions in 2+1 dimensions, after Bender, Emonts, Zohar and Cirac ([arXiv:2006.10038v2](https://arxiv.org/abs/2006.10038v2)), with `mcgaussianx.gauge.PeriodicGaussian`. It follows the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) of gaussianx.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+\frac1{g^2}\sum_p(1-\cos\theta_p)
$$

![String tension, and Wilson loops and electric fields after quenches](figure.webp)

The state is a Gaussian in the electric basis, made periodic by a sum over integers. It has one complex parameter for every momentum. The sum converges quickly over heights at strong coupling and over windings of the plaquettes at weak coupling. Between them we enumerate the most important heights and sample the others. Energy, gradient and metric come from the same list of configurations, so the evolution conserves the energy as long as one list is used. A jump of the energy at a change of the list measures the error of the sum.

## Scope

The list was written on 2027-01-01, after all runs of this record. It follows the numbers of the figures in version 2.

| Target | What the authors calculate | Here |
|---|---|---|
| Fig. 1 | one plaquette against the exact energy | repeated, without reading its points |
| Fig. 2 | energy on the infinite lattice | repeated |
| Fig. 3 | extrapolation of the energy in the size | partial: the same fit enters Fig. 2, and its points are not compared |
| Fig. 4 | static potential at $g^2=2$ | repeated |
| Fig. 5 | Wilson loops at $g^2=0.5$ on 20×20 | partial: the fit is compared, not every loop |
| Figs. 6, 7 | string tension by both methods, and its law at weak coupling | repeated |
| Fig. 8 | 3×3 against exact $\mathbb Z_3$ energies, and the variance of the electric field | repeated |
| Fig. 9 | quench on 3×3 against $\mathbb Z_3$ | repeated |
| Figs. 10 to 12 | quenches without charges | repeated as listed below |
| Fig. 13 | quench with two charges | repeated; the curves differ at intermediate times |
| Fig. 14 | maps of the electric field after this quench | repeated; the maps differ at $t=0.2$ |
| Tables I, II | parameters of the 8×8 states at $g^2=1.1$ and 1.2 | repeated |
| text | times for which the evolution is meaningful on each lattice, and a check on 7×7 | missing |
| Figs. 15, 16 | size of the terms in their approximation of the sums | excluded: our sums are evaluated in another way |

The reproduction is **partial**, because of the targets that are missing or compared in part. All differences are ours minus the published value.

## Ground states

- **One plaquette.** The largest relative error of the energy is 0.55%, at $g^2=0.7$. The paper states about 0.5% near the same coupling.
- **Energy on 8×8.** The energies agree with those of the same states in the released data of the later paper [arXiv:2304.05916](https://arxiv.org/abs/2304.05916) within 0.05% at all 39 common couplings. Those data and the comparison are not stored here.
- **Parameters.** All 63 parameters of Table I agree within 0.6%, with a root mean square of 0.2%. Those of Table II agree within 1.2% for all three seeds, with a root mean square of 0.4% to 0.5%. Entries for momenta that are equal by symmetry differ by up to 0.2% in Table I and 1.3% in Table II, so the difference in Table II is that of the sums on both sides (`data/parameters.csv`).
- **Infinite lattice.** The energies per plaquette agree with the published ones within 0.0002 for $g^2\le0.6$ and $g^2\ge1.7$, and within 0.0032 between them. The paper does not state the sizes of the fit for $g^2=0.8$ and 0.9 apart from the largest, 14; we use 10, 12 and 14.

### 3×3 lattice

![Energy per plaquette on 3×3, and variance of the electric field](small.webp)

The exact $\mathbb Z_3$ energies agree with the published ones within $10^{-5}$ at all 40 couplings. The variational ones agree within $2\times10^{-5}$, apart from $1\le g^2\le1.4$. There our energies per plaquette are lower, by 0.0012 at $g^2=1$, 0.0004 at 1.1 and less above, and the variance is higher by up to 0.006. At $g^2=1$ the same state has the energy 0.779542 from all heights up to 2 and from the windings with up to three pairs, so our sum is converged, and the published 0.7808 is not the minimum. These are the couplings where the paper changes between its two approximations of the sum. That they cause the difference was not tested.

At weak coupling the energy of $\mathbb Z_3$ is far below that of U(1), since three values of the electric field do not describe its large fluctuations there.

### String tension

The paper fits the static potential on 8×8 with $V(d)=\sigma d+bV_\mathrm{Coul}(d)$, and the Wilson loops with $\ln W=c-\sigma R_1R_2-2a(R_1+R_2)$ for sides up to half the lattice that differ by at most one. We take $V_\mathrm{Coul}=2E_C/g^2$ with the Coulomb energy $E_C$ of its appendix. This choice gives the stated $\sigma=1.001$ and $b=0.146$ from the published points at $g^2=2$. At $g^2=0.5$ our Wilson loops give $\sigma=0.0128$, $a=0.132$ and $c=0.349$, and the paper states 0.013, 0.132 and 0.349.

**The fits agree with those of the paper: from the Wilson loops up to $g^2=1.4$ within 4%, apart from 7% at 0.9, and from the static potential above, within 4% from $g^2=1.7$ on and within about 8% at 1.5 and 1.6.** The two methods do not agree with each other in the crossover, and the tension from the loops is not converged there, as explained below.

Selected couplings; `data/ground_states.csv` has all:

| $g^2$ | static potential, ours | published | Wilson loops, ours | published |
|---|---|---|---|---|
| 0.3 to 0.5 | 0.0000 | 0.0000 to 0.0001 | within 0.0001 of the paper | 0.007 to 0.013 |
| 0.6 | 0.001 | 0.003 | 0.0182 | 0.0182 |
| 0.7 | 0.009 | 0.104 | 0.082, 0.082, 0.083 | 0.080 |
| 0.8 | 0.097, 0.112, 0.071 | 0.332 | 0.150, 0.150, 0.149 | 0.149 |
| 0.9 | 0.370, 0.399, 0.373 | 0.383 | 0.231, 0.231, 0.232 | 0.218 |
| 1 | 0.485, 0.499, 0.488 | 0.441 | 0.283, 0.282, 0.291 | 0.286 |
| 1.2 | 0.624, 0.617, 0.622 | 0.595 | 0.459, 0.460, 0.457 | 0.459 |
| 1.4 | 0.747 | 0.678 | 0.636 | 0.633 |
| 1.5 | 0.804, 0.808, 0.778 | 0.747 | 0.726, 0.713, 0.711 | 0.837 |
| 2 | 1.030, 1.033, 1.027 | 1.001 | 1.047, 1.071, 1.061 | 1.210 |
| 3 | 1.491, 1.488, 1.489 | 1.482 | 1.552, 1.557, 1.547 | 1.491 |
| 4 | 1.992 | 1.989 | 1.874 | 2.009 |

Several values are three seeds. At $g^2=0.7$ the potential comes from an enumerated list, so the seeds agree exactly.

- **Large loops need their own samples.** The mean of a large loop comes from heights near half the loop, which are rare in the state itself. A sample of the state then gives values that are too small, or dominated by a few configurations. An earlier version of this record did that and found tensions up to 37% too high in the crossover. `log_wilson_loop` integrates the logarithm of the norm over the offsets instead, with chains for every offset. Its errors of $\ln W$ are at most 0.039. An independent program that shifts the plaquettes of the loop one after another gave the same $\ln W$ within 1.5 standard errors at $g^2=0.9$, 1.2 and 4. Its results and the earlier version are not stored here.
- **The tension from the loops depends on the range of the fit.** At $g^2=0.9$ on 14×14 it is 0.36, 0.33, 0.28 and 0.23 for loops with sides up to 4, 5, 6 and 7, and at 1.2 on 8×8 it is 0.64 and 0.46 for sides up to 3 and 4. The residuals at 0.9 reach 0.28 in $\ln W$, about ten times the largest error, so an area and a perimeter do not describe these loops. The table compares the same fit of the same loops. It does not give a converged tension, nor does the law below.
- **Potential.** The energies with charges have a statistical error of 0.01 to 0.03, which gives an error of the tension of the same size for a single seed. For $1\le g^2\le1.6$ our tension is 4% to 13% higher than the published one. The difference falls to 3% at $g^2=2$ and below 0.5% from 3.3 on. At $g^2=2$ the potential at distances 1 to 4 is 1.054, 2.125, 3.163 and 4.190 for the first seed, and the published one is 1.055, 2.127, 3.149 and 4.147. The second coefficient of this fit differs more: $b=0.073$, 0.066 and 0.083 for our seeds, and 0.146 in the paper. It follows from small deviations of the four energies from a line, and our errors of 0.01 to 0.03 allow no better comparison. At $g^2=0.7$ and 0.8 the published values are 3 to 12 times ours; the paper does not use them.
- **Wilson loops, $g^2\ge1.5$.** The two calculations differ by 4% to 16%, mostly with a lower value here, and by 7% at $g^2=4$. The published values are not smooth in $g^2$, and the paper uses the potential here. We do not know the cause.
- **Weak-coupling law.** The paper fits $\sigma=c\sqrt{g^2/\pi^2}\thinspace e^{-\nu_0\pi^2/g^2}$ to the Wilson loops for $0.5\le g^2\le0.9$ and finds $c=23.53$ and $\nu_0=0.318$. Our three seeds give $\nu_0=0.323$ to 0.324 and $c=25.7$ to 25.9. The theoretical value of $\nu_0$ is 0.321. The same fit to the published points gives 23.52 and 0.318.
- **Charges.** Next to a string, whole columns of heights matter, which a list of configurations with three excited heights lacks. Minimizing the energy of such a list makes them likely. States with charges therefore use samples, whose moves include rows and columns, or windings for $g^2\le0.7$.
- **Convergence.** Without charges, the parameters come from windings at weak coupling, from samples in the crossover, on 8×8 for $0.8\le g^2\le2.5$, and from enumerated heights above. At $g^2=0.7$ only the lattices from 16×16 on need samples. With charges, samples are used from 0.8 on. For samples the column `largest_force` holds their relative scatter, up to 0.17 for the least important ones. The largest values belong to the 8×8 states without charges at $g^2=1.6$ (0.17), 2 (0.15) and 1.9 (0.14), whose energy is subtracted in the potential.

## Quenches without charges

Difference of the Wilson loops from the published curves, where it is largest:

| lattice | $g^2$ | largest difference | variation of our energy, relative |
|---|---|---|---|
| 3×3 | 2.5 → 4 | −0.0001 | $10^{-5}$ |
| 8×8, loops 1×1 to 4×4 | 0.5 → 4 | −0.0001 | $10^{-5}$ |
| 8×8, 10×10, 12×12 | 0.8 → 0.5 | −0.0005, −0.0009, −0.0007 | up to $9\times10^{-4}$ |
| 16×16, 18×18, 20×20 | 0.6 → 0.3 | −0.0004, −0.0004, −0.0005 | $2\times10^{-7}$ |

An earlier version of this record gave 0.0020 for the last row, at $t=0$. That was an error in reading the figure: a tick mark of the inset was taken for one of the axis.

On 3×3 we also evolve the exact state. The $\mathbb Z_3$ theory reproduces the curve that the paper compares with. For U(1), heights up to 1 and up to 2 differ by 0.001. The variational Wilson loop differs from the exact U(1) one by at most 0.013. The $\mathbb Z_3$ theory differs from U(1) by 0.025, and the variational loop from $\mathbb Z_3$ by 0.033. The comparison with U(1) is not in the paper.

## Quench with two charges

Charges at distance 4 on 8×8, $g^2$ from 4 to 0.5. The first column gives the range of four runs with three seeds, two limits for renewing the configurations, and in one run four times the samples.

| quantity | ours | published |
|---|---|---|
| field on the string, $t=0$ | 0.995 | 0.996 |
| Wilson loop 1×1, $t=0$ | 0.026 | 0.027 |
| field on the string, $t=0.1$ | 0.883 to 0.890 | 0.867 |
| field on the string, $t=0.2$ | 0.660 to 0.667 | 0.595 |
| field on the string, $t\ge1$ | 0.322 | 0.322 |
| Wilson loop 1×1, $t=1.5$ | 0.719 to 0.720 | 0.728 |
| Wilson loop 1×1, $t=4$ | 0.372 to 0.377 | 0.406 |

The ground state agrees with the paper, the string dissolves, and the field reaches the Coulomb value in both. **Between them the curves differ.** Our field falls later and is higher by up to 0.08 near $t=0.2$, and our Wilson loop is lower by up to 0.034 near $t=4$. The run with four times the samples agrees with the others within 0.007 in the field and 0.005 in the loop, so noise of our samples does not explain the difference. An independent program with another sampler and its own integration agrees with our field within 0.009 up to $t=0.25$, where the difference to the paper is largest; later times were not checked in this way, and the results of that program are not stored here. Our energy varies by about 0.1%, and the paper states about 1% for this quench. Earlier runs of ours with looser limits, not stored here, also had a drift of 1% and a field lower by up to 0.2. This suggests the error of the sum in the paper as the cause, but it is no proof.

![Electric field on every link at three times after the quench, ours and published](maps.webp)

The maps show the same on all 128 links. We read the published values from the colors, to about 0.01. At $t=0$ and $t=2$ the two agree within this. At $t=0.2$ our field is larger by 0.05 to 0.06 on the string, and differs by as much on the two links that continue it beyond the charges.

## Not done

- The quenches without charges on 10×10 and 12×12 were computed before the moves of rows and columns were added to the sampler, so the commands reproduce them only within the statistical error.
- Only the couplings 0.7, 0.8, 0.9, 1, 1.2, 1.5, 2, 2.5 and 3 have three seeds. The others that need samples have one.

## Cost

One A100 per run, in double precision, with all repeated runs and earlier versions:

| Runs | GPU hours |
|---|---|
| ground states, 77 jobs | 56 |
| quenches with charges, 22 jobs | 6 |
| quenches without charges, 9 jobs | 0.5 |

One coupling takes from 20 minutes to two hours, and a quench with charges half an hour with 524288 configurations. The one plaquette and the 3×3 lattice run on a CPU.

## Audit

An independent agent checked this record before the merge and wrote neither the code nor the text. It read the published curves again, recomputed the fits, and repeated five calculations, which agree with the stored ones to about $10^{-10}$. It found the error in the reading of Fig. 11, the different coefficient $b$ of the potential, results without stored data, and the targets that were missing. The text above contains the corrections. The comparisons with Tables I and II and with Figs. 8 and 14 were added after the audit.

## Commands

```sh
python ground_states.py plaquette
python ground_states.py lattice --g2 0.5 --out raw     # two hours on one A100 at g2 = 0.7
python ground_states.py collect raw
python ground_states.py parameters raw
python quenches.py run weak_12 --size 131072
python quenches.py run string --points 1201 --strict 4 --size 524288    # half an hour on one A100
python quenches.py small    # Fig. 8
python quenches.py run string --points 401 --end 2 --strict 4 --size 524288 --maps 0 0.2 2    # Fig. 14
python quenches.py exact
python quenches.py compare
python plot.py data figure.pdf    # or small.pdf and maps.pdf for Figs. 8 and 14
```

`published.csv`, `published_static.csv`, `published_small.csv`, `published_maps.csv` and `published_tables.csv` hold the numbers read from the vector graphics of the paper, by the commands `published` of the two scripts. `data/lattice.csv` has all energies and Wilson loops, and `data/ground_states.csv` the fits. `data/string_seed1.csv` is the run of the charges with `--seed 1`, `data/string_strict12.csv` the one with `--strict 12`, and `data/string_large.csv` the one with `--seed 2 --size 2097152`, which took one and a half hours. All quenches without charges use `--size 131072` and the other defaults.
