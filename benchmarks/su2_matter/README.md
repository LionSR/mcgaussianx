# SU(2) and SU(3) gauge theory with staggered fermions

Variational Monte Carlo for SU(2) links and one species of staggered fermions with two colors, after [arXiv:2607.26131](https://arxiv.org/abs/2607.26131), on the line $\lambda=4/g^2$ with $t=1$, $m=0.5$.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+\lambda\sum_p(1-\cos B_p)+\frac t2\thinspace (\text{hopping with staggered signs})+m\sum_x(-1)^x n_x
$$

## Scope

This record follows the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) of gaussianx. The table was written on 2027-01-01, after the calculations, when the record was brought into this form. The versions are v1 of all three papers.

| Target | What the authors calculate | Here |
|---|---|---|
| [2607.26131](https://arxiv.org/abs/2607.26131), Fig. 9 | four terms of the energy, $L=4$, 6, 8, along $\lambda=4/g^2$ | compared, except $g^2=0.1$ and one row with wrong labels |
| Fig. 6 | total energy during the training, $L=4$, 6, 8 | compared for the final energies at its two couplings, 0.632 and 2.828, and at two more from the released files |
| Table I | energies at $g^2=20$ on 4×4 | compared |
| Figs. 4, 5 | flux on a grid of $g^2$ and $\lambda$, two starts | partial: a few of these points next to the values of 2607.26132, and not the released grid |
| Figs. 3, 7 | profiles in space on 4×4 | missing |
| Figs. 1, 2, 8 | test of Gauss's law, training, variance | excluded: properties of their code and states |
| [2607.26132](https://arxiv.org/abs/2607.26132), Fig. 2 | flux of two branches and their energies, $L=4$, 6 | compared for (a) and (b), and (c) missing since we find no two branches |
| Fig. 3 | observables along $\lambda=4/g^2$, $L=4$, 6, 8 | partial: (a) and (b) without $g^2=0.1$; the correlation function of mesons in (c) is missing |
| [2612.19469](https://arxiv.org/abs/2612.19469), Figs. 5 (left), 10 | energy and its terms, $L=4$ to 14, ten couplings | partial: the total energy, nine couplings on 4×4, four on 8×8, one on 14×14 |
| Fig. 3, Table II | strong coupling on 4×4 against perturbation theory, and fermions in fixed links | partial: four of the six rows at $g^2=20$, without $(t,m)=(0.2,0.5)$ and $(0.1,0.5)$, and the free fermions; the figure was not drawn |
| Fig. 4 | correlation function of mesons and its screening mass, $L=4$ to 26 | missing |
| Figs. 2, 6 to 9, 11 | training, gauge invariance, timing, variance | excluded: properties of their code and states |
| Fig. 5 (right) | terms of the energy next to a calculation without fermions | missing |

All three reproductions are **partial**. No panel counts as matched, since our ansatz differs from theirs. The references are the released numbers, and a difference is ours minus theirs. Exact energies, added baryons, static charges and SU(3) are our own calculations and not part of a paper.

## Comparison with the released data

At weak and intermediate coupling on 8×8 the single terms agree within 3%, except for the electric energy. The total energies and the strong-coupling results do not agree.

Values on the 8×8 torus, energies per site, this package / [released data](https://doi.org/10.5281/zenodo.21649862) of Fig. 9. Statistical errors of this package are at most 0.0025.

| $g^2$ | $\langle\cos B_p\rangle$ | magnetic energy | electric energy of $\Psi_G$ | mass and hopping |
|---|---|---|---|---|
| 0.365 | 0.863 / 0.859 | 1.503 / 1.530 | 1.255 / 1.158 | −1.084 / −1.061 |
| 0.632 | 0.764 / 0.764 | 1.492 / 1.494 | 1.088 / 1.035 | −1.078 / −1.060 |
| 1.155 | 0.568 / 0.564 | 1.498 / 1.484 | 0.737 / 0.728 | −1.064 / −1.054 |
| 2.828 | 0.166 / 0.158 | 1.179 / 1.195 | 0.119 / 0.104 | −1.010 / −1.038 |
| 6.325 | 0.035 / 0.040 | 0.610 / 0.611 | 0.011 / 0.011 | −0.915 / −1.026 |
| 20 | 0.003 / −0.002 | 0.199 / 0.199 | 0.000 / 0.002 | −0.713 / −0.961 |

- On 8×8 and for $g^2\le2.8$ the fermion terms agree within 3% and $\langle\cos B_p\rangle$ within 0.01. The electric energy of $\Psi_G$ is 1% to 14% higher here.
- For $g^2\ge6.3$ the released fermion energies on 8×8 are 12% and 35% lower than ours. At $g^2=20$ ours is −0.713 for all three sizes and agrees with perturbation theory below.
- On 4×4 the differences are larger at $g^2=1.155$ and below, and smaller above. At $g^2=1.155$ we find 0.570 / 0.525 for $\langle\cos B_p\rangle$, 0.731 / 0.586 for the electric energy of $\Psi_G$ and 1.489 / 1.647 for the magnetic energy.
- The released row for 4×4 and $g^2=20$ carries the labels $t=0.1$ and $m=1$, but its values do not fit these parameters. We do not use it. We did not compute the released points at $g^2=0.1$.

### Total energy

The column `E_total_n` of Fig. 9 is the sum of the three energies above and leaves out the electric energy from derivatives of the fermion state. The full energy is released with Fig. 6. The table has ours without maps / the mean of the last five cycles there, per site and with the constant $\lambda$:

| $g^2$ | 4×4 | 6×6 | 8×8 |
|---|---|---|---|
| 0.365 | 1.680 / 1.691 | 1.696 / 1.649 | 1.697 / 1.638 |
| 0.632 | 1.537 / 1.540 | 1.541 / 1.498 | 1.541 / 1.481 |
| 1.155 | 1.233 / 1.269 | 1.234 / 1.196 | 1.235 / 1.178 |
| 2.828 | 0.414 / 0.387 | 0.415 / 0.322 | 0.415 / 0.304 |

**The energies at $g^2=2.8$ disagree, and we do not know why.** On 4×4 the released energy is 0.387. Our state with maps has 0.4125, and its local energy has a standard deviation of only 0.004 per site, so a ground state at 0.387 is very unlikely for the Hamiltonian above. The released energies per site also fall with the size of the lattice, by 0.08 from 4×4 to 8×8, while ours change by less than 0.001. At weaker coupling the released energies on 8×8 are 3% to 5% below ours. There a better ansatz could explain it, because our maps lower the energy on 4×4 by a similar amount.

## Strong coupling

Energies per site for $g^2=20$ on 4×4, without the constant $\lambda$:

| $t$ | $m$ | this package | second order in $t$ | Table I, algorithm | Table I, perturbation theory |
|---|---|---|---|---|---|
| 0.5 | 1.0 | −1.0265 | −1.0263 | −1.0626(53) | −1.0668 |
| 0.2 | 1.0 | −1.0045 | −1.0042 | −1.0104(9) | −1.0107 |
| 0.1 | 1.0 | −1.0014 | −1.0011 | −1.0026(2) | −1.0027 |
| 0.5 | 0.5 | −0.5296 | −0.5294 | −0.5756(95) | −0.5669 |

The column "second order" is $-m-t^2/(3g^2/8+2m)$ from the Hamiltonian above. We checked the shift of one link by a separate exact diagonalization, which is not part of this folder. It is half of the published formula when $m\ll g^2$: the state $U_{ab}|0\rangle$ has norm $1/\sqrt2$, and Appendix C of the paper treats it as normalized.

The energies of the algorithm in Table I are 5 to 7 standard errors below ours. They agree within 1.2 standard errors with $-m-t^2/(3g^2/32+2m)$, in which the electric energy of a link is four times smaller. This may be a hint to the origin of both disagreements. The next section tests such a factor against the released data of Figs. 6 and 9. The points of Table I were not computed again with it.

Spriggs et al. ([arXiv:2612.19469](https://arxiv.org/abs/2612.19469)) study the same Hamiltonian with an independent code and also obtain a different formula. Their energies on 4×4 in Table 2, −1.02651(123), −1.00525(154), −1.00141(232) and −0.52878(120) in the order of the rows above, agree with ours within one standard error. This supports our values and not those of Table I.

## Test: a quarter of the electric energy of the fermions

The electric energy has a part from the derivatives of $\Psi_G$ and one from the derivatives of the fermion state. With `--fermion-electric 0.25` the second part is multiplied by 1/4 and all parameters are optimized again. This energy does not belong to the Hamiltonian above. Values on 8×8, energies per site with the constant $\lambda$:

| $g^2$ | energy, ours | energy, with 1/4 | energy, released | mass and hopping, ours | with 1/4 | released |
|---|---|---|---|---|---|---|
| 0.365 | 1.697 | 1.681 | 1.638 | −1.084 | −1.085 | −1.061 |
| 0.632 | 1.541 | 1.513 | 1.481 | −1.078 | −1.080 | −1.060 |
| 1.155 | 1.235 | 1.178 | 1.178 | −1.064 | −1.070 | −1.054 |
| 2.828 | 0.415 | 0.298 | 0.304 | −1.010 | −1.049 | −1.038 |
| 6.325 | −0.143 | −0.316 | not released | −0.915 | −1.030 | −1.026 |
| 20 | −0.416 | −0.578 | not released | −0.713 | −0.946 | −0.961 |

- On 8×8 the factor removes most of the difference of the total energies at 1.155 and 2.828, which then agree within 0.001 and 0.006, and of the fermion terms at 6.3 and 20, within 0.4% and 2%. Not every term improves: at 1.155 the fermion terms move from 1.0% to 1.5% below the released value.
- At 0.365 and 0.632 the released energies stay 2% to 3% lower. The sum of the magnetic energy and the electric energy of $\Psi_G$ is lower there by 0.07 and 0.05. A better $\Psi_G$ could explain this, but we did not test it.
- On 4×4 the factor does not help. The released energies there, 1.269 at 1.155 and 0.387 at 2.828, lie above ours with 1/4, 1.180 and 0.298. We did not run 6×6 with the factor.
- The energies with the factor at 6.3 and 20 are not converged. Their local energy has a large variance, and 4×4 and 8×8 differ by 0.005 and 0.03 per site, against less than 0.0001 without the factor.

The electric energy of the fermions in the released data is the total energy of Fig. 6 minus the other terms of Fig. 9. Divided by ours without the factor, it is

| $g^2$ | 4×4 | 6×6 | 8×8 |
|---|---|---|---|
| 0.365 | 1.02 | 0.46 | 0.44 |
| 0.632 | 1.11 | 0.35 | 0.30 |
| 1.155 | 0.56 | 0.36 | 0.32 |
| 2.828 | 0.49 | 0.41 | 0.34 |

Our values change by less than 3% between the lattices at 2.828. **So the released data contain less electric energy of the fermions on the larger lattices, but no constant factor describes them, and we do not know the cause.** The formulas in the paper contain no such factor, its perturbation theory uses the usual electric energy of a link, and the released files hold data and plotting scripts but no code of the simulation.

## Equivariant maps

With `--maps`, the fermions and $\Psi_G$ see links from a gauge-equivariant network. This goes beyond the paper. Energies per site on 4×4, with the constant $\lambda$, and the variance of the total energy:

| $g^2$ | without maps | with maps | variance without | variance with |
|---|---|---|---|---|
| 0.632 | 1.5370(18) | 1.4745(7) | 3.4 | 0.54 |
| 1.155 | 1.2331(12) | 1.2012(4) | 1.6 | 0.2 |
| 2.828 | 0.41439(22) | 0.41248(6) | 0.048 | 0.0036 |
| 6.325 | −0.14304(3) | −0.14313(2) | 0.001 | 0.00052 |
| 20 | −0.41560(1) | −0.41560(1) | 6.3e-06 | 6.7e-06 |

At $g^2=0.632$ three seeds agree within their errors. At $g^2=0.365$ there is no valid result with maps. In all three seeds some chains that start at random configurations stay in a region of high energy where $|\Psi_G|^2$ of the network is as large as in the normal region. Their rows in `data/results.csv` have R-hat above 9. Chains that only continue from the optimization do not show this.

## Exact energies on 2×2

`exact.py` diagonalizes the Hamiltonian on the 2×2 torus with four fermions in a basis of gauge-invariant states. A site has one basis state for every way to couple its four links and its fermions to a singlet. The largest spin $j$ of a link, or the sum of $2j$ over the eight links, is limited. The lowest eigenvalue comes from the Lanczos solver of SciPy. Every limit gives an upper bound of the energy, so the values fall toward the exact one.

| $g^2$ | limit | gauge-invariant states | energy per site | $\langle\cos B_p\rangle$ | weight at the limit |
|---|---|---|---|---|---|
| 1.155 | $\sum 2j\le14$ | 848,042 | 1.0137 | 0.565 | 2.3e-2 |
| 1.155 | $\sum 2j\le16$ | 2,318,076 | 0.9796 | 0.592 | 1.0e-2 |
| 1.155 | $\sum 2j\le18$ | 5,730,132 | 0.9642 | 0.607 | 3.9e-3 |
| 2 | $\sum 2j\le14$ | 848,042 | 0.64947 | 0.3489 | 6e-4 |
| 2 | $\sum 2j\le16$ | 2,318,076 | 0.64911 | 0.3500 | 8e-5 |
| 2.828 | $j\le1$ | 95,252 | 0.36147 | 0.1824 | 2.4e-2 |
| 2.828 | $j\le3/2$ | 1,866,348 | 0.36055 | 0.1849 | 2.9e-4 |
| 6.325 | $j\le3/2$ | 1,866,348 | −0.16448 | 0.0357 | 2e-7 |
| 20 | $j\le3/2$ | 1,866,348 | −0.42098 | 0.0034 | 5e-12 |

The energies for $g^2\ge2$ are converged to about 0.0001. **At $g^2=1.155$ the energy still falls by 0.015 in the last step, after 0.034 in the step before, so there is no exact reference at this or weaker coupling.** `exact.csv` has all values.

## Backflow

With `--backflow`, the orbitals also depend on the number of fermions on every site. Then the fermions are no longer Gaussian at fixed links, and links and fermions are sampled together. Gauss's law stays exact. This goes beyond the paper too. Energies per site on 2×2, with the constant $\lambda$:

| $g^2$ | neither | maps | backflow | maps and backflow | exact |
|---|---|---|---|---|---|
| 1.155 | 1.0730(40) | 1.0117(32) | 0.9602(3), 0.9612(4), 0.9612(3) | 0.95616(7), 0.95616(6) | below 0.9642 |
| 2 | | | | 0.64946(8), 0.64926(13) | 0.64911 |
| 2.828 | 0.3891(18) | 0.3848(19) | 0.3627(2), 0.3624(2), 0.3625(2) | 0.36137(11), 0.36130(11) | 0.36055 |
| 6.325 | −0.1494(12) | −0.1510(14) | −0.1640(1), −0.1637(1), −0.1639(2) | −0.16389(9), −0.16367(13) | −0.16448 |

- Where the exact energy is known, maps and backflow together are 0.0001 to 0.0009 per site above it. At $g^2=2.828$ this is 3% of the error of the state without networks.
- No energy lies below an exact one that is converged.
- At $g^2=6.325$ the maps add nothing to the backflow.

There is no exact value on 4×4:

| $g^2$ | neither | maps | backflow | maps and backflow |
|---|---|---|---|---|
| 1.155 | 1.2331(12) | 1.2012(4) | 1.2135(3), 1.2138(3), 1.2131(3) | 1.19690(7), 1.19690(7), 1.19688(7) |
| 2.828 | 0.41439(22) | 0.41248(6) | 0.41180(9), 0.41186(9), 0.41182(9) | 0.41026(6), 0.41027(5), 0.41029(5) |
| 6.325 | −0.14304(3) | −0.14313(2) | −0.14650(6), −0.14651(6), −0.14652(5) | −0.1461(3) |

- Several values in one cell are different random seeds. At $g^2=1.155$, three times as many steps with the backflow alone give 1.2124(3).
- The released energy at $g^2=2.828$, 0.387, is still 0.023 below the best state. The disagreement above remains.

### Larger lattices

The networks do not depend on the size of the lattice. With `--smaller 4` they start from the parameters of 4×4 (2×2 for the 4×4 values at 1.155 and 2.828), with 150 further steps. These are not quite enough: the 4×4 value at 1.155 is 0.0011 above that of the long minimization. The larger lattices may have a similar error.

| $g^2$ | 4×4 | 6×6 | 8×8, two seeds |
|---|---|---|---|
| 0.2, `--refresh 10` on 8×8 | 1.6581(3) to 1.6583(3) | | 1.6978(3), 1.6927(3) |
| 0.2, `--refresh 10 --large-steps 600` on 8×8 | | | 1.6882(2), 1.6904(2) |
| 0.4, `--refresh 10` on 8×8 | 1.5688(3) to 1.5696(3) | | 1.5955(3), 1.5955(2) |
| 1, `--refresh 10` on 8×8 | 1.2786(3) | | 1.2822(1), 1.2823(1) |
| 1.155 | 1.1980(3) | 1.1998(2) | 1.1993(1), 1.1993(1) |
| 2 | 0.7474(2), 0.7477(2) | 0.7479(2) | 0.7479(1), 0.7479(1) |
| 2.828 | 0.4114(3) | 0.4107(2) | 0.4109(2), 0.4110(1) |

For $g^2\ge1$ the variance of the total energy grows from about 0.1 on 4×4 to 0.5 on 8×8. This is about the same per site.

**At weak coupling the 8×8 runs are not converged.** At $g^2=0.2$ the two seeds differ by 0.005 after 150 steps on 8×8, and by 0.002 after 600 steps. Both are about eight or more statistical errors. The 600 steps lower the energy by 0.010 and 0.002. The variance per site falls from 0.031 and 0.019 to 0.009 and 0.014, against 0.008 on 4×4. In the last stage of the first long run the mean energy per site is 0.007 higher in the second half of the steps than in the first (`drift_of_energy`). We did not look for the cause. At 0.4 the seeds agree, but the variance per site, 0.019, is higher than on 4×4, where it is 0.005 to 0.008. So the energy of 8×8 minus that of 4×4, 0.030 at $g^2=0.2$, contains an error of the minimization and is not a pure effect of the size.

### Comparison with another neural-network calculation

Spriggs et al. ([arXiv:2612.19469](https://arxiv.org/abs/2612.19469), [data](https://doi.org/10.5281/zenodo.24990134)) use the same Hamiltonian, with networks for the links and traced fermions. Energies per site on 4×4:

| $g^2$ | maps and backflow | arXiv:2612.19469 |
|---|---|---|
| 0.2 | 1.6581(3) to 1.6583(3) | 1.7892(56) |
| 0.4 | 1.5688(3) to 1.5696(3) | 1.6305(33) |
| 0.7 | 1.4278(3) to 1.4287(3) | 1.4473(17) |
| 1 | 1.2786(3) | 1.2947(16) |
| 2 | 0.7474(2) | 0.7560(12) |
| 4 | 0.1215(3) | 0.1258(19) |
| 7 | −0.1893(5) | −0.1855(8) |
| 10 | −0.3031(4) | −0.2970(23) |
| 20 | −0.4160(4) | −0.4146(23) |

All of ours are lower, at $g^2=4$ and 20 by no more than about two of their standard errors. At $g^2=2$ ours is lower by 0.006 on 6×6 and 8×8 too. `published_2612.19469.csv` has the released energies.

On larger lattices:

| $g^2$, on 8×8 unless noted | maps and backflow | arXiv:2612.19469 | difference |
|---|---|---|---|
| 0.2, 150 steps on 8×8 | 1.6978(3), 1.6927(3) | 1.8050(29) | −0.107 to −0.112 |
| 0.2, 600 steps on 8×8 | 1.6882(2), 1.6904(2) | 1.8050(29), R-hat 1.09 | −0.115 to −0.117 |
| 0.4 | 1.5955(3), 1.5955(2) | 1.6376(17) | −0.042 |
| 0.4, `--hops 2` | 1.5899(1) | 1.6376(17) | −0.048 |
| 1 | 1.2822(1), 1.2823(1) | 1.2958(7) | −0.014 |
| 1, `--hops 2` | 1.28154(5) | 1.2958(7) | −0.014 |
| 2 | 0.7479(1), 0.7479(1) | 0.7541(19) | −0.006 |
| 1, `--hops 2`, 14×14 | 1.28141(3) | 1.2949(6) | −0.0135 |

**12×12 and 14×14.** With `--hops 2`, momentum, 450 steps and the parameters of 8×8 at the start, the energy per site is the same on all larger lattices within 0.001:

| $g^2$ | 8×8 | 12×12 | 14×14 | variance per site, 8×8, 12×12, 14×14 |
|---|---|---|---|---|
| 0.4 | 1.58993(8) | 1.59083(5), 1.59071(5) | the measurement failed | 0.007, 0.009 |
| 1 | 1.28154(5) | 1.28139(3), 1.28146(3) | 1.28141(3) | 0.0036, 0.0034, 0.0034 |

- At $g^2=0.4$ the runs with two hops have an energy on 8×8 that is lower by 0.006, and a variance per site of 0.007 instead of 0.019. They also have momentum and 600 steps instead of 150, so this is not the effect of the hops alone. At $g^2=0.2$ they do not help: 1.6923(1), and 1.6895(1) with a regularization of 0.03, next to 1.6882(2) without hops.
- On 14×14 at $g^2=0.4$ one of 256 new chains did not leave a region of high energy, which spoils the mean (R-hat 49). The minimization itself ended at 1.591. Such chains have a far lower $|\Psi|^2$ than the others. The program now replaces starts that are more than ten robust standard deviations below the median, and the file of this run is from before this change.
- On 12×12 at $g^2=0.4$, 150 steps instead of 450 give 1.5909(1), and four times the chains 1.59086(4) (`data/repeated`).

**Both calculations use the same Hamiltonian.** All prefactors and constants of their Eq. (1) agree with ours. Phases on the sites and signs of the links turn their hopping matrix into ours. For $U=1$ and $m=0.5$ on 4×4 the fermions have the energy −16.94427190999916 here and −16.944271909999316 in their Table 2. We also evaluated their released states with their released code and with the Hamiltonian of this package, on 128 of their 1024 samples on 4×4 at $g^2=0.2$, 0.4 and 1. The real part of every term agrees sample by sample, within $10^{-5}$ per site. The means are 1.784(13), 1.627(7) and 1.297(4), in agreement with their published energies. So the difference is one of the wavefunctions. Theirs has 68 parameters. The imaginary part of the electric energy differs by up to 0.002 per site for single samples, and we did not look for the cause. This comparison is not part of this folder.

**Failures at weak coupling.** At $g^2=0.4$ and 0.7, half of six runs developed a second maximum of $|\Psi|^2$ at high energy, where chains that start at random stay. Their R-hat is above 7. With `--refresh 10`, one eighth of the chains starts at random again after every ten steps. Then one of six runs failed, with an R-hat of 5.4. The ranges in the table are the valid runs. In the last stage of two of them, one at 0.4 and one at 0.7, the mean energy per site changed by 0.034 (`drift_of_energy`), against 0.001 in the others. All rows are in `data/results.csv`.

## Phase diagram with an independent plaquette coupling

`phase_diagram.py` follows [arXiv:2607.26132](https://arxiv.org/abs/2607.26132), where $\lambda$ does not depend on $g^2$, and compares with its [released data](https://doi.org/10.5281/zenodo.21649858) (CC-BY-4.0). The states have maps of the links and traced fermions on the scans of the flux, and no maps on the line $\lambda=4/g^2$.

![Flux of the two branches, and chiral condensate](figure.webp)

**We do not find the hysteresis of the flux.** The paper starts the optimization near $\cos B_p=1$ and near $-1$ and finds two branches. Ours end at nearly the same flux and energy:

| lattice | $g^2$ | $\lambda$ | $\langle\cos B_p\rangle$ from −1 / +1, released | ours | energies per site, ours |
|---|---|---|---|---|---|
| 4×4 | 0.2 | −0.2 | −0.76 / −0.66 | −0.263 / −0.211 | −1.2514 / −1.2497 |
| 4×4 | 0.2 | −0.05 | −0.64 / 0.63 | −0.032 / 0.006 | −1.0805 / −1.0805 |
| 4×4 | 0.5 | −0.2 | −0.60 / −0.47 | −0.107 / −0.095 | −1.2163 / −1.2155 |
| 6×6 | 0.2 | −0.05 | −0.56 / 0.57 | −0.033 / 0.006 | −1.0803 / −1.0802 |
| 6×6 | 0.2 | 0 | −0.44 / 0.65 | 0.047 / 0.089 | −1.0316 / −1.0316 |
| 6×6 | 0.5 | 0 | −0.35 / 0.39 | 0.029 / 0.032 | −1.0085 / −1.0085 |

- The energies of our two starts differ by at most 0.0018 on 4×4 and 0.0005 on 6×6. At $g^2=0.2$ the flux still depends on the start by up to 0.05, many times the statistical error. We attribute this to incomplete optimization, with 200 steps and one seed.
- At $g^2=0$ the published branches are not converged, and we think that this holds for $g^2>0$ too. The released files have their energies only for $g^2=0$ on 6×6, where the exact minimum is that of the classical links (`static`). Both branches lie above it at every $\lambda$, as they must:

  | $\lambda$ | −0.2 | −0.1 | −0.05 | 0 | 0.05 | 0.1 |
  |---|---|---|---|---|---|---|
  | minimum | −1.4145 | −1.2145 | −1.1151 | −1.0959 | −1.0959 | −1.0959 |
  | released, from −1 | −1.4012 | −1.2054 | −1.1093 | −1.0274 | −0.9937 | −1.0098 |
  | released, from +1 | −1.3701 | −1.1224 | −1.0920 | −1.0855 | −1.0834 | −1.0814 |

  For $g^2>0$ only the fluxes can be compared. There the variational principle gives an indirect test. A state with flux $c$ at $\lambda$ has the energy $E(\lambda')=E(\lambda)+(\lambda'-\lambda)(1-c)$ at $\lambda'$, which cannot be below the ground state. If our energies at $\lambda'$ are close to that of the ground state, the released states at $g^2=0.2$ and $\lambda=-0.05$ lie 0.075 or more per site above ours on 4×4, and 0.025 and 0.050 on 6×6. This is an estimate and not a bound, since our energies are upper bounds themselves.
- At $g^2=0$ (`static`) the uniform configurations with $\cos B_p=\pm1$ cross at $\lambda=-0.048$, −0.041 and −0.040 for 4×4, 6×6 and 8×8. Between them other fluxes have a lower energy, so there is no direct jump on these lattices. The paper finds the crossing of the energies on 6×6 at −0.039, which agrees.

**Fermions along $\lambda=4/g^2$.** The flux agrees within 0.045 on 4×4 and 0.02 on the larger lattices. The chiral condensate does not. At $g^2=20$ ours is −0.974 on all three lattices, and the released values are −0.845 on 6×6 and −0.804 on 8×8. The point on 4×4, −0.979, has the wrong labels described above and is not in the figure. Second order in $t$ gives $-1+2t^2/(3g^2/8+2m)^2=-0.972$ for every size. The released files list 30 optimization cycles for 6×6 and 5 for 8×8, so the size dependence may come from the length of the runs. The square of the color charge and the structure factor differ in the same way. At $g^2=0.1$ the chains disagree on the fermions on 4×4 and 6×6 (R-hat 1.36 and 1.16), so those values are not reliable, and the figure leaves them out. `phase_line.csv`, `phase_flux.csv` and `phase_static.csv` have all values, `published_phase.csv` the released ones.

## Added fermions

`--baryons` adds baryons to half filling, each with one fermion of every color on one site. For SU(2) the weight of the traced fermions stays positive, so this case is only a test. Without `--moving` the baryons start at fixed sites. With it the state is a superposition of one determinant for every choice of even sites. The energy is a ratio of two quadratic forms in the amplitudes, so the best ones for given orbitals come from a generalized eigenvalue problem with sampled matrices. It gives the amplitudes at the start of the minimization, which then changes them together with the orbitals. With `--starts pairs` only the sets without an exchanged pair of sites have amplitudes at the start. The sampled matrices are noisy, so the problem is not solved again later: on 4×4 with SU(3) a second solution between two stages raised the energy of single runs by up to 0.18 per site. The runs in the tables below were made before this change and solved it at the start of each of the three stages. With `--hops`, `--moving` gives no superposition. Instead, the fermions of an added baryon can also hop from their site to any empty site, with free amplitudes that are zero at the start. This works with `--smaller` too, where these amplitudes start again at zero on the larger lattice.

Energies per site for SU(2), two seeds for the moving pairs:

| lattice | pairs | $g^2$ | fixed sites | moving | exact |
|---|---|---|---|---|---|
| 2×2 | 1 | 2 | 1.1531(8), 1.1531(4) | 1.1332(2), 1.1326(2) | 1.1327 |
| 2×2 | 1 | 2.828 | 0.8069(3), 0.8070(3) | 0.7828(2), 0.7830(1) | 0.7829 |
| 2×2 | 1 | 6.325 | 0.2178(3), 0.2172(6) | 0.2003(2), 0.2006(2) | 0.2005 |
| 4×4 | 1 | 2 | 0.8542(3) | 0.8431(1), 0.8435(1) | |
| 4×4 | 1 | 2.828 | 0.5141(3) | 0.5047(1), 0.5040(1) | |
| 4×4 | 1 | 6.325 | −0.0530(3) | −0.0580(1), −0.0582(1) | |
| 4×4 | 2 | 2 | 0.9659(3) | 0.9435(1), 0.9434(1) | |
| 4×4 | 2 | 2.828 | 0.6197(3) | 0.6018(1), 0.6012(1) | |
| 4×4 | 2 | 6.325 | 0.0417(5) | 0.0317(1), 0.0321(1) | |

- **A pair must be able to move.** On 2×2 the superposition removes the error of 0.017 to 0.024 per site. At $g^2=6.325$ the fixed pair has the mean energy of the two lowest exact levels, 0.2005 and 0.2359. On 4×4 the energies fall by 0.005 to 0.022.
- On 4×4 the two seeds differ by up to 0.0007, several statistical errors. The minimization is converged only to this accuracy.
- The number of determinants is the number of ways to choose the sites, 28 for two baryons on 4×4. This limits the method to few baryons. The rows with four pairs in `data/results.csv` have fixed sites.

## Static charges and the breaking of a string

`--charges a b` puts two static charges of spin 1/2 on the sites `a` and `b`, for SU(2) at half filling. A static charge is a fermion that cannot leave its site, so it adds rows to the determinants. The state is a superposition of four determinants (`--determinants`). $V$ is the energy with charges minus the energy without them, for the whole lattice.

At strong coupling a string costs $3g^2/8$ per link. It breaks when two fermions can screen the charges for less, which costs $2m$ if the charges are on different sublattices.

### Exact results on 2×2

`exact_charges.csv` has the energies for $g^2=2$, 4 and 8, ten masses from 0 to 4, and charges on neighbouring and on opposite corners. At $g^2=2$ the largest allowed flux still has a weight of up to 0.02, so these rows are not converged. For opposite corners:

| $g^2$ | $m$ | $V$ | added fermions and holes | change of the magnetic energy |
|---|---|---|---|---|
| 4 | 0.5 | 1.749 | 1.65 | −0.087 |
| 4 | 1 | 2.314 | 0.64 | −0.213 |
| 4 | 2 | 2.585 | 0.11 | −0.251 |
| 8 | 0.5 | 2.235 | 3.19 | 0.000 |
| 8 | 1.5 | 5.004 | 1.75 | −0.049 |
| 8 | 4 | 5.788 | 0.03 | −0.125 |

The string forms smoothly as the mass grows. There is no jump between these masses.

### 4×4, $g^2=4$, charges at distance 3

The minimization has two starts: near a broken string, and with `--string` near the vacuum times the sum of all shortest strings. $V$ for two seeds, with statistical errors:

| $m$ | from a broken string | from an unbroken string |
|---|---|---|
| 0.5 | 1.626(3), 1.629(3) | |
| 1.5 | 3.389(1), 3.388(1) | 3.411(2), 3.861(6) |
| 1.75 | 3.856(1), 3.856(1) | 4.064(2), 4.124(3) |
| 2 | 4.328(1), 4.327(1) | 4.140(2), 4.143(3) |
| 2.5 | | 4.152(2), 4.155(3) |

- **The two energies cross at $m\approx1.90$**, from a straight line between 1.75 and 2 for the broken string and the energy at $m=2$ for the other. Strong coupling alone would give $3\cdot3g^2/16=2.25$.
- **The states differ clearly.** The broken string has 1.6 to 1.9 added fermions and holes, and its magnetic energy is that of the vacuum within 0.02(2). At $m\ge2$ the unbroken string has at most 0.05 of them and lowers the magnetic energy by 0.33(2).
- At $m=1.5$ and 1.75 the runs from an unbroken string turn partly or fully into the broken one, so their energies there are not those of a string.
- **Both starts are needed.** At $m=2.5$ a run from a broken string with eight determinants stayed at 5.28, above the bound $9g^2/8=4.5$ that a string on top of the vacuum gives. Determinants of both kinds in one state gave 4.37 there, because the wrong ones did not disappear. Both runs are in `data/repeated`, the second with an R-hat of 1.06.

### Accuracy

On 2×2 with opposite corners, the error of the energy per site at $g^2=4$ is 0.005 with four determinants at $m=0.5$, 0.003 at $m=1.5$ and 0.002 to 0.003 at $m=4$. At $g^2=8$ and $m=0.5$ it is 0.019 with the default settings and 0.002 with eight determinants and four times the steps.

On 4×4 there is no reference. The two kinds of states can mix near the crossing, which separate minimizations do not show, and the error of each energy shifts the crossing. There is one coupling, one distance and one lattice size, so this is not yet a statement about the limit of large lattices.

## SU(3)

With `--colors 3` the links are SU(3) matrices and every site holds up to three fermions. The center of SU(3) has no element −1, so the staggered signs stay in the hopping.

The determinant of one staggered species in given links in imaginary time is never negative for SU(2), at any real chemical potential: the hopping matrix commutes with $\sigma_2K$, whose square is −1. For SU(3) it is complex, also at half filling with $m\neq0$. Here the fermions are part of a wavefunction, and its weight is positive for every group and filling.

Energies per site on 2×2 with the constant $\lambda$. In the exact ones the sum of $p+q$ over the links is at most 8, and $p+q\le2$ on every link:

| $g^2$ | baryons added | no networks | maps and backflow | exact |
|---|---|---|---|---|
| 2 | 0 | 0.6792(10) | 0.6689(4) | 0.6684 |
| 2 | 1 | 1.2936(11) | 1.2808(17) | 1.2816 |
| 4 | 0 | −0.1285(8) | −0.1312(7) | −0.13141 |
| 4 | 1 | 0.4250(8) | 0.4227(3) | 0.42141 |
| 8 | 0 | −0.4793(5) | −0.4800(3) | −0.48067 |
| 8 | 1 | 0.0081(6) | 0.0080(2) | 0.00713 |

At $g^2=4$ and 8 a change of the limit from 6 to 8 moves them by at most 0.00002. At $g^2=2$ they still fall by 0.0019 at half filling and by 0.0012 with one baryon. The two lowest levels with one baryon are degenerate on 2×2, so a baryon that starts at a fixed site costs no energy there. `exact_general.csv` has all values, also those of SU(2) with an added pair.

With `--moving`, one baryon has 1.2820(4) and 1.2824(4) at $g^2=2$, 0.4230(10) and 0.4211(13) at 4, and 0.0079(2) and 0.0077(3) at 8, the same as with a fixed site within the errors.

On 4×4 there is no exact value. Energies per site with maps and backflow, two seeds except for the fixed sites:

| $g^2$ | baryons | fixed sites | moving |
|---|---|---|---|
| 2 | 0 | 0.6808(1), 0.6808(1) | |
| 2 | 1 | 0.8298(3) | 0.8308(1), 0.8304(1) |
| 2 | 2 | 0.9835(3) | 0.9824(1), 0.9825(1) |
| 4 | 0 | −0.1265(1), −0.1269(1) | |
| 4 | 1 | 0.0101(3) | 0.0107(1), 0.0106(1) |
| 4 | 2 | 0.1478(4) | 0.1483(1), 0.1482(1) |
| 8 | 0 | −0.4792(1), −0.4794(1) | |
| 8 | 1 | −0.3575(2) | −0.3576(1), −0.3577(1) |
| 8 | 2 | −0.2360(3) | −0.2358(1), −0.2359(1) |

- **For SU(3) the superposition changes little at these couplings.** One baryon has the same energy within 0.001, and so have two at $g^2=4$ and 8. At $g^2=2$ two baryons gain 0.001, three statistical errors. The fixed sites are not exactly a special case of the superposition: the norms of the determinants differ by a function of the links.
- **Agreement of the seeds does not prove convergence.** At $g^2=2$ with two baryons an earlier run of the same state, with one more solve for the amplitudes at the end (`solved` in `data/repeated`), reached 0.9805(1), which is 0.002 lower than both seeds in the table.
- **There is no result about the force between baryons.** With the means of the seeds, the total energy $E_2-2E_1+E_0$ is 0.03, 0.01 and 0.00 at $g^2=2$, 4 and 8. The lower energy of the earlier run alone would change the first number to 0.00.

### Small mass

At $m=0.1$ an added baryon changes the vacuum more than at $m=0.5$. The exact energies on 2×2 for $g^2$ from 2 to 20 and $m$ from 0 to 2 are smooth, without a crossing of levels. The energy that one baryon adds, minus its mass $3m$, is 1.15 at $g^2=2$ and $m=0.1$ and 0.51 at $m=2$, with a sum of $p+q$ of at most 6.

**One determinant is less accurate here.** Energies per site on 2×2 at $m=0.1$, two seeds. The exact ones have a sum of $p+q$ of at most 8. From 6 to 8 they fall by 0.0042 at $g^2=2$ without a baryon, so that value is not converged, and the variational energies below it are no contradiction:

| $g^2$ | baryons | one start | `--starts shifted` | `--starts pairs` | both | exact |
|---|---|---|---|---|---|---|
| 2 | 0 | 1.0907(3), 1.0914(4) | 1.0849(3), 1.0843(3) | 1.0818(1), 1.0816(1) | 1.0809(1), 1.0811(1) | 1.0819 |
| 4 | 0 | 0.3824(3), 0.3824(4) | 0.3806(5), 0.3820(4) | 0.3778(1), 0.3777(1) | 0.3774(1), 0.3774(1) | 0.3773 |
| 2 | 1 | 1.4520(3), 1.4513(3) | 1.4472(1), 1.4475(1) | | | 1.4478 |
| 4 | 1 | 0.6662(3), 0.6662(3) | 0.6622(2), 0.6620(1) | | | 0.6614 |

The runs with a baryon have `--moving`. `--starts shifted` adds the determinants with all full sites moved by one site, which start from the other of the two vacua of the staggered fermions. `--starts pairs` adds those with one full site exchanged for an empty one. With one baryon on 2×2, `shifted` already gives all sets of three full sites.

- **The network is not the limit.** Four times the channels (`--width 64`) or four times the steps change the energies of one determinant by at most 0.0015, and never close the gap of 0.004 to 0.009.
- **One determinant is much too small at a few configurations.** `sectors.py` compares it with the state of `--starts pairs`. Their overlap is 0.974 at $g^2=2$ and 0.992 at $g^2=4$. With the correct phases it would be 0.981 and 0.993, and with the correct moduli 0.987 and 0.998, so both are wrong. In 2.5% and 1.1% of the samples the ratio of the determinant to the other state is below half of its median, and these samples carry 53% and 62% of the squared difference. This fits zeros at the wrong places, which no factor in front of a determinant can move. The zeros themselves were not located.
- **These samples belong to sets of fermion numbers where several fermions have moved.** The weight of the set where three fermions left one odd site for the same even site is 0.003 instead of 0.013 at $g^2=4$, and 0.010 instead of 0.019 at $g^2=2$. The best factor for every set would raise the overlap only to 0.996 and 0.980.
- **Other forms of a single determinant did not help.** We tried orbitals that start at another site when most fermions of their site have moved there, coefficients that also depend on the start of an orbital, and matrices of the plaquettes next to a site. With two seeds each, all energies at half filling on 2×2 are at least 1.0906 at $g^2=2$ and 0.3815 at $g^2=4$, against 1.0819 and 0.3773. On 4×4 only an earlier form of the first one was run, which moves the start only if a site is empty and its neighbor full. Its energies, 1.1200 and 1.1240 at $g^2=2$, are higher than those in the table below. These options and their runs are not part of the package.

**With momentum the minimization of one determinant is more accurate at the same cost.** `--momentum 0.9 --shift 0.01` replaces plain steps in the direction of imaginary time. Energies per site on 4×4 at $m=0.1$. The runs with baryons have `--moving` in all columns. `pairs` with momentum has one seed:

| $g^2$ | baryons | plain steps | with momentum | `--starts pairs`, plain steps | `--starts pairs`, with momentum |
|---|---|---|---|---|---|
| 2 | 0 | 1.1184(1), 1.1181(1) | 1.1175(1), 1.1177(1) | 1.1158(1), 1.1157(1) | 1.1154(1) |
| 2 | 1 | 1.2043(1), 1.2051(1) | 1.2032(1), 1.2026(1) | 1.2020(1), 1.2023(1) | 1.2004(1) |
| 2 | 2 | 1.2926(1), 1.2955(1) | 1.2911(1), 1.2908(1) | 1.2894(1), 1.2892(1) | failed |
| 2 | 4 | 1.4846(2), 1.4833(2) | | | |
| 4 | 0 | 0.3893(1), 0.3893(1) | 0.3881(1), 0.3884(1) | 0.3876(1), 0.3876(1) | 0.3875(1) |
| 4 | 1 | 0.4607(2), 0.4606(2) | 0.4581(1), 0.4580(1) | 0.4588(1), 0.4587(1) | 0.4576(1) |
| 4 | 2 | 0.5327(3), 0.5310(2) | 0.5291(1), 0.5292(1) | 0.5280(1), failed | 0.5270(1) |
| 4 | 4 | 0.6795(2), 0.6784(2) | | | |

- **The metric needs the larger regularization.** With the default, which falls to 0.001, all runs with momentum diverged. Four times the steps or four times the chains without momentum give 1.1176(1) at $g^2=2$, for two and three times the total time (`data/repeated`).
- **One determinant is now converged, and not exact.** At $g^2=2$ without baryons, runs with four times the steps, four times the channels or a regularization of 0.1 end between 1.1175 and 1.1178 (`data/repeated`), above `pairs`. A straight line in the variance through the runs with one determinant and `pairs` ends near 1.115, a rough estimate of the exact energy.
- **`pairs` is a reference for small lattices only.** One moved baryon among many sites is a small part of a state where they move everywhere. The state needs corrections to the determinant at many places independently of each other.

**The accuracy of one determinant does not decrease with the size of the lattice.** Energies per site without baryons, and variance of the energy per site. Two seeds on 4×4, one on the others. The runs at $m=0.1$ have momentum, and those at $m=0.5$ have not:

| lattice | $m$ | $g^2=2$ | variance | $g^2=4$ | variance |
|---|---|---|---|---|---|
| 4×4 | 0.1 | 1.1175(1), 1.1177(1) | 0.011 | 0.3881(1), 0.3884(1) | 0.007 |
| 6×6 | 0.1 | 1.1174(1) | 0.010 | 0.3881(1) | 0.006 |
| 8×8, `--smaller 4` | 0.1 | 1.1180(1) | 0.017 | 0.3881(1) | 0.007 |
| 4×4 | 0.5 | 0.6808(1), 0.6808(1) | 0.006 | −0.1265(1), −0.1269(1) | 0.007 |
| 6×6 | 0.5 | 0.6810(1) | 0.008 | −0.1267(1) | 0.010 |
| 8×8 | 0.5 | 0.6811(1) | 0.007 | −0.1265(1) | 0.010 |

At $g^2=2$ and $m=0.1$ the 8×8 run, with only 150 steps on that lattice, is less converged than the others. An error of the wavefunction that is the same per site on every lattice would not be visible here.

**Hops of whole sites correct one determinant, up to 12×12.** `--hops 1` adds to the determinant those in which all fermions of one full site of the start have hopped to an empty neighbor, and `--hops 2` also those with two such hops. The amplitude of a hop depends on the occupations of its two sites, and the network adds to it. Energies per site at $m=0.1$ without baryons. Several values are different seeds:

| lattice | $g^2$ | one determinant | `--hops 1` | `--hops 2` | `--starts pairs` |
|---|---|---|---|---|---|
| 4×4 | 2 | 1.1175(1), 1.1177(1) | 1.11550(4), 1.11544(4) | 1.11539(4), 1.11541(4) | 1.1154(1) |
| 6×6 | 2 | 1.1174(1) | 1.11557(4) | 1.11549(3), 1.11547(3) | |
| 8×8, `--smaller 4` | 2 | 1.1180(1) | 1.11576(3) | 1.11557(4), 1.11561(4) | |
| 12×12, `--smaller 8` | 2 | | | 1.11597(3) | |
| 4×4 | 4 | 0.3881(1), 0.3884(1) | 0.38741(3), 0.38748(4) | 0.38743(4), 0.38744(5) | 0.3875(1) |
| 6×6 | 4 | 0.3881(1) | 0.38759(3) | 0.38740(2), 0.38743(2) | |
| 8×8, `--smaller 4` | 4 | 0.3881(1) | 0.38785(4) | 0.38744(3), 0.38752(3) | |
| 12×12, `--smaller 8` | 4 | | | 0.38762(3) | |

The variance of the energy per site at $g^2=2$ and 4, means of the seeds:

| lattice | one determinant | `--hops 1` | `--hops 2` |
|---|---|---|---|
| 4×4 | 0.011, 0.007 | 0.0013, 0.0009 | 0.0011, 0.0012 |
| 6×6 | 0.010, 0.006 | 0.0022, 0.0016 | 0.0012, 0.0008 |
| 8×8, `--smaller 4` | 0.017, 0.007 | 0.0032, 0.0031 | 0.0019, 0.0014 |
| 12×12, `--smaller 8` | | | 0.0043, 0.0030 |

- **The energy of `pairs` is reached with far fewer amplitudes, at a cost that is a polynomial in the volume.** On 4×4 all of the gain of `pairs` comes from exchanges between neighbors: with only these 32 exchanges the energies were 1.1154 and 0.3875, and with only the 32 others 1.1177 and 0.3883, one seed each. All 32 amplitudes had nearly the same modulus. That option and its runs are not part of the package.
- **With `--hops 1` the variance per site grows with the lattice.** This is expected, although part of it on 8×8 may come from the short minimization. The state has at most one corrected place, while the number of places that need it grows with the volume. With `--hops 2` it is constant up to 6×6 and is four times larger on 12×12, where the energy per site is higher by 0.0004 at $g^2=2$ and 0.0002 at 4. Still larger lattices will need more hops, at a cost that grows as $V^h$.
- The 8×8 runs without hops and with `--hops 1` have only 150 steps on that lattice, and their energy still fell in the last stage. Those with `--hops 2` have 600, and 450 on 12×12.
- **A product of independent corrections is not allowed.** It would correct distant places independently, but it is not linear in the determinants, so it violates Gauss's law. The test of the gauge symmetry in `tests/test_joint.py` fails for it.

**An added baryon needs hops from its site to every empty site.** All neighbors of an added baryon are full, so it cannot leave its site by hops along links. Energies per site with one baryon on 4×4 at $m=0.1$, two seeds each, one for `pairs`:

| $g^2$ | `--hops 2` | `--hops 2 --moving` | `--starts pairs --moving` |
|---|---|---|---|
| 2 | 1.2010(1), 1.2011(1) | 1.2000(1), 1.1999(1) | 1.2004 |
| 4 | 0.4573(1), 0.4573(1) | 0.4574(1), 0.4574(1) | 0.4576 |

At $g^2=2$ this lowers the energy by 0.001 per site, below that of `pairs`. At $g^2=4$ there is no difference. The number of amplitudes grows with the volume, not with a power of it.

**Energy of one added baryon**, $E_1-E_0$ for the whole lattice at $m=0.1$, with statistical errors, and with the means of the seeds on 4×4:

| lattice | $g^2=2$ | $g^2=4$ |
|---|---|---|
| 2×2, exact | 1.46 | 1.136 |
| 4×4 | 1.365(2) | 1.117(2) |
| 6×6 | 1.381(5) | 1.124(4) |
| 4×4, `pairs` with momentum, one seed | 1.360(2) | 1.122(1) |
| 4×4, `--hops 2 --moving` | 1.353(1) | 1.120(1) |
| 6×6, `--hops 2 --moving` | 1.379(2) | 1.123(2) |
| 8×8, `--hops 2 --moving` | 1.378(3) | 1.123(2) |
| 12×12, `--hops 2 --moving` | 1.365(7) | 1.129(7) |

**With `--hops 2` the energy of a baryon does not depend on the size from 6×6 on, within 0.014.** At $g^2=2$ it is 0.026 larger than on 4×4. The rows with one determinant are less accurate, since their seeds on 4×4 differ by up to 0.0006 per site. On 4×4 `pairs` changes the values by 0.005 if both forms are minimized with momentum. With plain steps `pairs` gives 1.382 and 1.139, so most of that difference comes from the minimization. `pairs` was not run on 6×6. The exact value at $g^2=2$ is not converged in the flux. At $m=0.5$ the single 6×6 run with one baryon has 0.7477(1) and −0.0656(1) per site at $g^2=2$ and 4.

### Three dimensions

`--dimension 3` has the same Hamiltonian and ansatz on a cubic lattice, with $\lambda=4/g^2$ for the plaquettes of all three planes and the staggered signs of three dimensions. Energies per site on 4×4×4 at $m=0.1$ with `--hops 2`, 300 steps and two seeds:

| $g^2$ | no baryon | one baryon | $E_1-E_0$, whole lattice | variance per site |
|---|---|---|---|---|
| 2 | 4.79860(7), 4.79870(5) | 4.82505(10), 4.82504(7) | 1.689(5) | 0.004, 0.007 |
| 4 | 2.19561(11), 2.19576(7) | 2.21819(14), 2.21815(10) | 1.439(7) | 0.006, 0.011 |

Another 450 steps for the second seed change the energies per site by at most 0.00014 and $E_1-E_0$ to 1.681(5) and 1.434(8) (`data/repeated`). There is no reference for these numbers. A baryon costs about 0.3 more than on the square lattice at the same couplings. The two files with `n30` are short tests.

### Two baryons

- **These energies do not show whether baryons attract or repel.** The table has $E_2-2E_1+E_0$ for the whole lattice, with statistical errors. On 4×4 it changes with the wavefunction, also in sign, and on 6×6 it is zero within two errors. Two baryons on 6×6 have 1.1945(1) and 0.4506(1) per site at $g^2=2$ and 4, one seed each.

| lattice | wavefunction | $g^2=2$ | $g^2=4$ |
|---|---|---|---|
| 4×4 | one determinant, momentum | 0.044(4) | 0.020(4) |
| 4×4 | `pairs`, plain steps | 0.013(3) | −0.032(3) |
| 4×4 | `pairs`, momentum | failed | −0.011(3) |
| 6×6 | one determinant, momentum | 0.012(10) | 0.003(9) |

- **Larger forms of one determinant did not help on 4×4 either.** At $g^2=2$, a sum of two or four determinants that each have a network gives 1.1181(1) and 1.1178(1) without momentum, although it lowers the energies on 2×2 by 0.005 and 0.007. With momentum, hops around the plaquettes next to a link, with amplitudes from the network, give 1.1177(1) and 1.1181(1) for two seeds, and 1.1176(1) with four times the steps. On 2×2, hidden fermions with extra rows and columns of the determinant did not change the energies. These options and their runs are not part of the package. On 2×2 two links join the same neighbors, so it is a poor test for larger lattices.
- **Two moving baryons needed a better formula for small determinants.** Earlier versions took the second derivatives of the 6×6 determinants of the superposition from a factorization. For a few samples in $10^5$ they were wrong by orders of magnitude, in double precision too. In one test with 81920 samples the variance of the energy was 557 instead of 0.14, and minimizations with momentum diverged. Up to six rows the determinants are now sums of products. All runs above with two or more baryons, except those with momentum, are from before this change. Their final variances have no such outliers except in the failed run at $g^2=4$ with `pairs`, 11(11) per site, but their minimization may have been disturbed: the energies during the last stage of both seeds with `pairs` at $g^2=4$ have large outliers (`drift_of_energy`), so 0.5280(1) is less certain than its error. Three or more moving SU(3) baryons, four or more of SU(2), and two moving SU(3) baryons with `pairs`, which need 9×9 determinants, still use the factorization. The last case with momentum failed at $g^2=2$: the final mean is 1.7×10¹⁰ per site, although the energies during the minimization were regular and ended at 1.2881. At $g^2=4$ the final measurement is regular, but the energies during the minimization had large outliers, so 0.5270 may not be the minimum. For random 9×9 matrices with three small singular values the second derivatives from the factorization are less accurate, by up to $10^{-6}$ of their size. That this caused the failure was not tested on the samples of the run.
- **Failed runs.** With `shifted` and one baryon at $g^2=4$ both seeds ended at 0.677 and 0.673, 0.21 above the other runs, with the fermions of the wrong vacuum. Without a baryon `shifted` gives 1.1180(1) and 1.1200(7) at $g^2=2$, the second with an R-hat of 1.21, and 0.3893(1) and 0.3901(1) at $g^2=4$, no better than one set. An earlier version of the program failed with `pairs` at $g^2=4$, with 0.398(2) and 0.531 (`earlier` in `data/repeated`). The runs in the table are from the current sampler of the fermions.

## Audit

An independent agent checked this record before the merge and wrote neither the code nor the text. It compared all published values with the released files, recomputed the tables from `data`, and repeated one exact energy. It found a lower bound that is only an estimate, a comparison of runs with different settings, results without stored runs, and targets with too good a status. The text above contains the corrections. It did not check the overlaps from `sectors.py`, the evaluation of the released states of arXiv:2612.19469, or the cost, and it repeated no Monte Carlo run.

## Cost

One A100 per run up to 8×8, and the four of one node for 12×12, 14×14 and the second seed in three dimensions, in double precision. GPU hours contain compilation, repeated and failed runs, but not the development of the ansatz:

| Runs | GPU hours |
|---|---|
| SU(2) with fermions, up to 8×8 | 94 |
| SU(2), 12×12 | 111 |
| SU(2), 14×14, two runs | 61 |
| SU(3), 2×2 and 4×4 | 263 |
| SU(3), 6×6 and 8×8 | 231 |
| SU(3), 12×12, four runs | 211 |
| SU(3), 4×4×4 | 151 |

## Commands

```sh
python su2_matter.py run --g2 2.828427 --L 8       # about 140 s on one A100
python su2_matter.py run --g2 2.828427 --L 4 --maps
python su2_matter.py run --g2 2.828427 --L 8 --fermion-electric 0.25    # the test, no Hamiltonian
python su2_matter.py run --g2 2.828427 --L 4 --maps --backflow    # about 17 minutes
python su2_matter.py run --g2 2 --L 8 --maps --backflow --single --smaller 4 --chunk 32    # 50 minutes
python su2_matter.py run --g2 0.7 --L 4 --maps --backflow --single --refresh 10
python su2_matter.py run --colors 3 --baryons 1 --g2 4 --L 4 --maps --backflow --single --chunk 32    # 35 minutes
python su2_matter.py run --colors 3 --baryons 2 --moving --g2 4 --L 4 --maps --backflow --single --chunk 32 --draws 64    # 85 minutes
python su2_matter.py run --colors 3 --g2 4 --mass 0.1 --L 6 --maps --backflow --single --momentum 0.9 --shift 0.01 --chunk 32 --draws 64    # 2.3 hours
python su2_matter.py run --colors 3 --g2 4 --mass 0.1 --L 8 --smaller 4 --maps --backflow --single --momentum 0.9 --shift 0.01 --chunk 16 --draws 16    # 3 hours
python su2_matter.py run --colors 3 --hops 2 --g2 4 --mass 0.1 --L 4 --maps --backflow --single --momentum 0.9 --shift 0.01 --chunk 8 --draws 64    # 1 hour
python su2_matter.py run --colors 3 --hops 2 --g2 4 --mass 0.1 --L 12 --smaller 8 --start data/<name of the 8x8 run>.eqx --maps --backflow --single --momentum 0.9 --shift 0.01 --chunk 4 --draws 64
python su2_matter.py run --colors 3 --starts pairs --g2 4 --mass 0.1 --L 2 --maps --backflow --single --draws 64    # 8 minutes
python sectors.py --g2 4    # 10 minutes
python su2_matter.py run --g2 4 --mass 2 --L 4 --charges 0 9 --string --maps --backflow --single --chunk 32 --draws 64    # 55 minutes
python su2_matter.py run --colors 3 --dimension 3 --hops 2 --g2 4 --mass 0.1 --L 4 --maps --backflow --backflow-steps 300 --single --momentum 0.9 --shift 0.01 --chunk 8 --draws 64    # 2.6 hours on four A100
python su2_matter.py collect data
python phase_diagram.py flux --g2 0.2 --lam -0.05 --start 1 --L 6 --maps --chunk 64    # 10 minutes
python plot.py figure.pdf
python exact.py --largest 2 --g2 2.828427          # j <= 1, seconds on a CPU
python exact.py --largest 4 --flux 10 --mass 2 --g2 4 --charges 0 3    # 4 minutes
python exact.py --colors 3 --largest 2 --flux 6 --g2 4 --fermions 9    # SU(3) with one baryon added
python exact.py --largest 5 --flux 16 --g2 2       # 40 minutes and 123 GB with an earlier version that stored the whole matrix
```

With traced fermions, every stage of the optimization and the final sampling start new chains, half of them at random configurations. With `--backflow` the chains continue through the optimization, except with `--refresh`, and only the final sampling starts new ones. `phase_diagram.py flux` starts all chains in the sector of `--start` and continues them. It then measures again from both sectors (`*_both`). One random seed per point, except where noted.

With `--backflow` the optimized parameters are saved next to the results as `.eqx`, and `--start` continues from them on a larger lattice. A run that was stopped continues, up to ten steps earlier, when the same command is given again. The energy, variance, acceptances and time of every step are in `.history.csv`. The times above were measured before the kinetic energies became faster. A step of the SU(3) minimization on 8×8 with `--hops 2` and 256 samples now takes 16 s on one A100, and 4.8 s on the four of one node.

`published.csv` and `published_phase.csv` contain numbers from the released data (CC BY 4.0).
