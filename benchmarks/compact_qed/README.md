# Compact QED in 2+1 dimensions

Variational Monte Carlo for U(1) gauge fields and staggered fermions after Bender, Emonts and Cirac ([arXiv:2304.05916v1](https://arxiv.org/abs/2304.05916v1)) with `mcgaussianx.gauge`. It follows the [reproduction protocol](https://sirui-lu.com/gaussianx/benchmarks/protocol/) of gaussianx.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+g_\mathrm{mag}\sum_p(1-\cos\theta_p)-t\sum_{\ell\alpha}(\psi^\dagger_\alpha e^{i\theta}\psi_\alpha+\mathrm{h.c.})
$$

![Energies without fermions, and flux with two species](figure.webp)

## Scope

The list was written on 2027-01-01. The runs for Figs. 5, 6 and 9 are older than it, and those for Figs. 7 and 8 are newer.

| Target in version 1 | What the authors calculate | Here |
|---|---|---|
| Fig. 3 | violation of Gauss's law at random parameters, 12×12 | not repeated as a figure: a test checks that the terms of the energy do not change under gauge transformations |
| Fig. 4 | the flux at $g^2=0$, which is $\pi$ | excluded: the exact limit, which this ansatz contains |
| Fig. 5 | energy without fermions, 8×8, 39 values of $g^2$ | compared: all values |
| Fig. 6 | $\langle\cos\theta_p\rangle$ with two species, $L=8$ to 16 | compared: all five sizes at the 17 values of $g^2>0$ |
| Fig. 7 | correlation ratio $r_\mathrm{AFM}$, $L=8$ to 16, and its crossings | compared: all five sizes at the 17 values of $g^2>0$. The published values do not follow from the definition in the paper for the state that we use, and the reason is **open** |
| Fig. 7, right | critical coupling 0.15(2) from the crossings | compared for the crossings; we do not extrapolate |
| Fig. 8 | spin correlations on 16×16 at $g^2=0.1$ and 0.85 | compared: both values |
| Fig. 9 | energies at finite chemical potential, 8×8 | partial: five values of $\mu$ for each of two masses, and an inferred mass |
| Fig. 10 | acceptance of their moves | excluded: a property of their sampler |

The reproduction is **partial**. No panel counts as matched, since the states differ in two points:

- **Reference state.** The unitary of the paper acts on a strong-coupling state. For two species at half filling its appendix takes a non-Gaussian one, from spin-wave theory for the Heisenberg model, while its main text assumes a Gaussian state "for simplicity of the discussion". Ours is the Néel state.
- **Orbitals.** The paper has parameters for pairs of levels of the hopping matrix. We take a polynomial of degree 6 of this matrix.

Figs. 1 and 2 have no data. Determinantal Monte Carlo is shown in the paper for comparison and is not repeated.

Rules for Figs. 7 and 8:

1. The state has no network, as in the paper, and the polynomial of the orbitals has degree 6. Published values come from the vector graphics in the arXiv source (`published_spins.csv`). The error bars of Fig. 7 are at most 0.0003 on the left, and those of the crossings are in the table below.
2. The published $g^2$ is half of ours, as inferred below from Fig. 6. Fig. 7 tests this independently: on 8×8 we also compute the same numerical values of $g^2$ without the factor and report which agrees better.
3. We give signed differences, ours minus published, with the jackknife error over the chains. R-hat of the flux and energy must be below 1.01 and the rest is marked. The older runs for Figs. 5, 6 and 9 had no such rule. Their R-hat is below 1.025, and above 1.01 in 17 of them (`data/results.csv`).
4. The normalization of the correlations in Fig. 8 is not stated beyond Eq. (37). If one common factor is needed, it is reported as a fit.
5. Crossings come from linear interpolation between the values of $g^2$, for our and the published curves in the same way.

## Spin correlations with two species, $g_\mathrm{mag}=1/g^2$

![Figs. 7 and 8 of the paper with our values](spins.webp)

Solid lines and crosses are ours and open symbols are published. The crosses at $g^2=0$ are exact. [`data/spins.csv`](data/spins.csv), [`data/crossings.csv`](data/crossings.csv) and [`data/decay.csv`](data/decay.csv) have all values, made by `spins.py`.

**Fig. 6, all sizes.** Our flux is lower than the published one by 0.002 to 0.020 at every size and coupling, many times our errors ([`data/flux.csv`](data/flux.csv)).

**Fig. 8 has the same shape, with differences up to 16%.** On 16×16, along an axis:

- At $g^2=0.1$ the full correlations differ by at most 3% and the connected ones by 7% up to $r=3$. At $r=5$ and 7, where they are below $10^{-3}$, the differences reach 16%.
- At 0.85 the connected part agrees within 13%, and the plateau of the full part is 0.0317 here and 0.0353 in the paper.
- Full minus connected at $g^2=0.1$ is $5.4\times10^{-5}$ at every distance here. In the paper it falls from $1.1\times10^{-3}$ at $r=1$ to $1.0\times10^{-4}$ at $r=7$.

**Fig. 7 does not agree.** The published ratio is lower than ours by 0.002 to 0.10, mostly far more than both errors.

- **At $g^2=0$ the fermions of our state are free**, in the flux $\pi$ and with the boundary of lowest energy. Wick's theorem then gives the ratio of Eqs. (37) and (38), and the published one is a third lower:

| $L$ | 8 | 10 | 12 | 14 | 16 |
|---|---|---|---|---|---|
| exact for free fermions, $g^2=0$ | 0.0998 | 0.0713 | 0.0537 | 0.0420 | 0.0338 |
| ours, $g^2=0.05$ of the paper | 0.1062 | 0.0767 | 0.0584 | 0.0461 | 0.0375 |
| published, $g^2=0$ | 0.0666 | 0.0477 | 0.0365 | 0.0295 | 0.0242 |
| free fermions, equal sites counted twice | 0.0666 | 0.0475 | 0.0358 | 0.0280 | 0.0226 |

- **The reason is open.** Two candidates:
  - *The term of equal sites in Eq. (37) is counted twice.* This gives the published values at $g^2=0$ for $L=8$ and 10, but is 7% too low for 16, and up to 0.06 too low between 0.2 and 0.5.
  - *The reference state from spin waves.* It is not Gaussian, so the fermions need not be free at $g^2=0$. We did not test it. Free fermions have the lowest energy there, so a state with the published ratio would have a higher one.
- **A rough test with Fig. 8.** Our connected part together with the published rest gives 0.053 to 0.055 for $L=16$ at $g^2=0.1$ and 0.866 at 0.85. We find 0.045 and 0.854, and Fig. 7 has 0.037 and 0.787. It is a mixture of both calculations and not a value of the paper.

These tests were made after the results were known. [`data/checks.csv`](data/checks.csv) has their numbers.

**Crossings**, in the published units:

| sizes | 8, 10 | 10, 12 | 12, 14 | 14, 16 |
|---|---|---|---|---|
| ours | 0.2952(7) | 0.2346(5) | 0.1970(7) | 0.1587(4) |
| published | 0.286(20) | 0.211(9) | 0.210(16) | 0.200(14) |

The first and third agree within the published errors, and the others differ by 2.6 and 2.9 of them. The published crossings change little beyond $L=10$ and give the critical coupling 0.15(2). Ours fall with every size, below 0.16 already at the last pair. Four sizes are too few to extrapolate, and the error of the state is unknown for this quantity.

**The factor of two in $g^2$.** With Eq. (38) as it stands, one factor for all sizes fits best at 1.76, with a root mean square difference of 0.017. With the equal-site term twice it is 2.11 and 0.016. Without a factor the difference is 0.22 or more. This supports the factor two of Fig. 6 but does not fix it independently. Fig. 8 was compared only with this factor.

**Convergence and cost.** All 94 runs have R-hat below 1.005. The points took 1 to 20 minutes each on one A100 in double precision, 13 GPU hours in total. The first six runs had wrong errors and were repeated with the same seeds. The older runs took 0.6 GPU hours without fermions, 9.7 with two species and 1.6 at finite density.

## Without fermions, $g_\mathrm{mag}=1/g^2$

- Our energies agree with the published ones within 1.1% at all 39 couplings. Above $g^2=2$ they equal those of the complex periodic Gaussian states of [arXiv:2006.10038](https://arxiv.org/abs/2006.10038), the other data set of Fig. 5, within 0.03%.
- At $g^2=0.4$ to 0.6 our energies are 0.1% to 0.3% above the published ones, more than the errors. For some couplings above 2.3 the published points lie up to 0.3% below second-order perturbation theory in $1/g^4$, which ours follow, so their own error is of this size.
- Between $g^2=0.7$ and 1.4 our energies are lower than both published variational energies, by at least 1.0% at $g^2=0.8$.
- With equivariant maps of the links in $\Psi_G$ (`--maps`, not in the paper) the energies at the six computed couplings are the lowest of all. The variance of the local energy falls by a factor of 4.5 to 16.

## Two species at half filling, $t=1$, $g_\mathrm{mag}=-1$

Values of $\langle\cos\theta_p\rangle$ on 8×8:

| $g^2$ | this package | with maps | published, at $2g^2$ | determinantal Monte Carlo |
|---|---|---|---|---|
| 0.3 | −0.7660(6) | −0.7625(6) | −0.757 |  |
| 0.5 | −0.6858(8) |  | −0.671 | −0.684 |
| 0.6 | −0.6494(9) | −0.6621(8) | −0.633 |  |
| 0.75 | −0.5995(10) |  |  | −0.601 |
| 1 | −0.5209(11) | −0.5431(11) | −0.502 | −0.512 |
| 1.25 | −0.4530(11) |  |  | −0.437 |
| 1.5 | −0.3939(12) | −0.4264(12) | −0.387 | −0.374 |
| 1.75 | −0.3480(13) |  |  | −0.322 |

- **Coupling.** The $g^2$ of the published flux figure is half of the $g^2$ in the Hamiltonian above. The paper compares its figure with determinantal Monte Carlo by Xu et al. ([arXiv:1807.07574](https://arxiv.org/abs/1807.07574)), whose electric term $\frac{JN_f}{8}\sum L^2$ means $J=2g^2$ for two species. The published points match these data for $J=4g^2$, the factor that the paper quotes. The table, the figure and `results.csv` therefore show the published points at $2g^2$. This is our inference and not a statement of the paper. The energy in its study of the chemical potential supports it: the figure labelled $g^2=0.2$ shows about −207.5 for the same Hamiltonian at half filling, and we find −220.9 at $g^2=0.2$ and −208.0 at 0.4. The figure without fermions needs no change.
- **Published state.** Without maps our flux is lower than the published one by 0.002 to 0.021 at the 17 common couplings.
- **Monte Carlo.** Without maps the difference is at most 0.009 up to $g^2=1$ and grows to 0.026 at 1.75. The Monte Carlo data were read from a figure and have an error from the time step. If the step is 0.2, as stated for another figure of that paper, this error can be as large as the difference: exact 2×2 calculations at $g^2=1$ give a shift of about 0.01. This comparison therefore cannot decide which state has the better flux.
- **Maps.** They lower the energy by 0.4% at $g^2=0.3$ and 0.9% at $g^2=1$, with 150 steps instead of 300. A lower energy does not imply a better flux, as the exact results below show.

### Exact results on 2×2

Two species on the 2×2 torus, by exact diagonalization in the electric basis (an independent audit repeated it with its own program, and neither program is stored here) with $|E_\ell|\le5$ ($g^2=0.3$) and $\le4$ ($g^2=1$). The last unit of the cutoff changed the energies by about 0.001, and one more changes them by less than 0.0001.

| $g^2$ | state | energy | $\langle\cos\theta_p\rangle$ |
|---|---|---|---|
| 0.3 | exact | −16.599 | −0.796 |
| | without maps | −16.170(7) | −0.808(1) |
| | with maps | −16.536(6) | −0.802(1) |
| 1 | exact | −14.450 | −0.633 |
| | without maps | −13.699(12) | −0.644(2) |
| | with maps, 300 steps | −14.247(14) | −0.666(2) |
| | with maps, 1500 steps | −14.260(13) | −0.669(2) |

The maps remove 73% to 85% of the error of the energy. At $g^2=1$ they increase the error of the flux from 0.012 to 0.036. On 8×8 the shifts of the flux have the same signs.

### Orbitals that depend on the occupations

At fixed links the fermions above are free, so the state misses the correlations between the species. With `--backflow` (not in the paper) a network of gauge-invariant quantities changes the orbitals of `GaugeBackflow`: the occupations of all sites, the plaquettes and the closed lines around the torus. Links and fermions are then sampled together, and Gauss's law stays exact. The run continues from the state with traced fermions. Two seeds for the backflow:

| Lattice | $g^2$ | without networks | with maps of the links | with backflow | exact |
|---|---|---|---|---|---|
| 2×2 | 0.3 | −16.170(7) | −16.536(6) | −16.5982(4), −16.5965(6) | −16.599 |
| 2×2 | 1 | −13.699(12) | −14.247(14) | −14.4483(3), −14.4480(3) | −14.450 |
| 4×4 | 0.3 | −54.120(4) | −54.425(4) | −54.719(1), −54.713(1) |  |
| 4×4 | 0.6 | −50.037(6) | −50.567(5) | −50.994(1), −50.983(2) |  |
| 4×4 | 1 | −46.237(6) | −46.856(6) | −47.434(2), −47.430(2) |  |
| 8×8 | 0.3 | −213.81(2) | −214.745(12) | −214.944(13), −214.953(13) |  |
| 8×8 | 1 | −184.38(2) | −186.079(16) | −186.475(18), −186.487(18) |  |

- **2×2.** The backflow removes more than 99% of the error of the energy. The flux at $g^2=1$ is −0.632(1), and the exact value is −0.633. At this coupling the maps of the links had made the flux worse.
- **4×4.** The energy falls by 1.1% to 2.6%, about twice as much as with the maps. The variance of the local energy falls by a factor of 6 to 14, although that of the traced state is already averaged over the fermions. There is no exact energy to compare with. The two seeds differ by up to 0.011, several times the statistical error, so the optimization is not fully converged.
- **8×8.** These are our lowest energies on this lattice, below the state without networks by 0.5% and 1.1%. The gain over the maps is only 0.1% and 0.2%, smaller than on 4×4. The network is first optimized on 4×4 (`--smaller 4`) and then for 900 steps on 8×8. The two seeds agree within the errors, but the energy still fell by 0.005 to 0.008 between the two halves of the last measured steps. The flux is −0.762(1) at $g^2=0.3$ and −0.550(1) at $g^2=1$, close to the values with maps. At $g^2=1$ it is farther from the determinantal Monte Carlo value −0.512 than without networks, although the energy is lower. One run takes 94 minutes on one A100.
- **Local energies are not clipped.** With a limit of five standard deviations, common in neural quantum states, the script of the example, with `clip=5.0` in its last calls of `minimize`, gave −16.585(2) and −16.562(12) at $g^2=0.3$ (output not stored here). A few chains then visited a region with closed lines of the wrong sign, where the wavefunction is poor and the local energy high. Our explanation is that the limit weakens the force that removes this region.
- **Moves.** On 2×2 the links move one at a time, apart from shifts of closed lines and of the flux. Hamiltonian moves of all links with few single ones left chains in that region, with R-hat of 1.4 and 1.6 in two runs at $g^2=0.3$ that are not stored here. On 4×4 Hamiltonian moves change all links together, and R-hat stays below 1.01. At $g^2=0.3$ all chains start at the ordered configuration, so R-hat cannot show missed sectors of the flux there.
- **Cost.** A run on 4×4 takes nine minutes on one A100: 450 steps with traced fermions, 450 with the backflow, and the final sampling. The run without networks, with 300 steps, takes 1.5 minutes. In a separate timing that is not stored here, one local energy on 8×8 costs 2.7 ms per sample. The runs of the table used an earlier version of the code, which took 7.1 ms.

## Finite density, $t=1$, $g_\mathrm{mag}=-1$

The paper adds $-\frac\mu2(N_1-N_2)$ for one fermion per site and compares the energies for $\Delta N=N_1-N_2=0,2,\dots,8$. We use two kinds of states at $g^2=0.4$, the published value 0.2 in our convention:

- **Fixed number:** each species is a determinant, and up to four sites move from species 2 to species 1.
- **Mixed species** (`GaugeMatter(..., canted=True)`): one determinant mixes the species. Only the mean of $\Delta N$ is fixed.

Lowest energy at every $\mu$, with the mean of two seeds for the mixed states. Statistical errors are at most 0.015.

| $m$ | $\mu$ | mean $\Delta N$, mixed | energy, mixed | energy, fixed number | energy, published, minus $64m$ |
|---|---|---|---|---|---|
| 0 | 0.5 | 0.68 | −208.04 | −207.97 | −207.55 |
| 0 | 1 | 1.86 | −208.36 | −207.97 | −208.05 |
| 0 | 1.5 | 3.49 | −209.02 | −208.14 | −208.55 |
| 0 | 2 | 6.07 | −210.19 | −208.80 | −209.74 |
| 0 | 2.5 | 10.14 | −212.18 | −209.80 | −211.60 |
| 0.5 | 0.5 | 0.30 | −213.02 | −212.98 | −213.45 |
| 0.5 | 1 | 0.87 | −213.15 | −212.98 | −213.45 |
| 0.5 | 1.5 | 2.04 | −213.52 | −212.98 | −213.45 |
| 0.5 | 2 | 4.22 | −214.26 | −213.11 | −213.92 |
| 0.5 | 2.5 | 7.91 | −215.74 | −213.87 | −215.39 |

At $m=0$ and $\mu=2.5$ the mean of the mixed state is beyond the largest published $\Delta N=8$.

The rows with $m=0.5$ are compared with $m=1$ of the paper, see below. The transitions between two values of $\Delta N$ do not depend on a constant in the energy. Each is the crossing of two neighbouring sectors. For fixed number at $m=0.5$ the last two are in the wrong order, so $\Delta N=6$ is never the lowest there. For the mixed states the table has the $\mu$ at which the mean of $\Delta N$ is half way, from linear interpolation:

| $m$ | state | 0 → 2 | 2 → 4 | 4 → 6 | 6 → 8 |
|---|---|---|---|---|---|
| 0 | published | 0.42 | 1.56 | 1.75 | 2.14 |
| | mixed species | 0.64 | 1.35 | 1.79 | 2.11 |
| | fixed number | 1.33 | 1.84 | 2.51 | 2.57 |
| 0.5 | published | 1.59 | 1.94 | 2.12 | 2.41 |
| | mixed species | 1.05 | 1.72 | 2.11 | 2.38 |
| | fixed number | 1.87 | 2.23 | 2.76 | 2.74 |

- **The published states do not seem to conserve $\Delta N$.** The figure shows $E_0-\mu\Delta N/2$ against $\mu$ for every sector. The slopes of its lines give $\Delta N=2.000$, 4.016, 5.989, 8.006 at $m=0$ and 2.000, 4.000, 5.996, 8.014 in the massive case, with an error of the reading of about 0.0002. A state of fixed number gives integers, so these look like measured means. The appendix of the paper allows parameters that mix the species, but its text treats $\Delta N$ as a conserved number. That only the mean is fixed is our inference.
- **Energies at $m=0$.** The mixed states lie 0.3 to 0.6 below the published energies at every $\mu$, similar to the 0.5 at $\Delta N=0$. Our states of fixed number lie above the published ones for $\Delta N\ge2$, by up to 1.9 at $\Delta N=8$. They are not the best states of fixed number: the extra fermions start on at most four chosen sites, which breaks the translation symmetry.
- **Transitions.** The last two of the mixed states agree with the published ones within 0.1 for both masses. The values depend on the interpolation between five values of $\mu$.
- **Not explained.** The first two transitions differ by 0.2 to 0.54. At $m=0.5$ and $\mu\le1$ the published energies are 0.3 to 0.4 below ours.
- **Mass and constant.** The paper states $m=1$ for its massive case. We compare it with $m=0.5$ and subtract 32 from the published energies, half the number of sites. With $m=1$ in the Hamiltonian above, the first transition of our states of fixed number is at 2.5, far from the published 1.59; these runs are not part of this folder. This is also our inference, and the difference of the energies at small $\mu$ may mean that it is incomplete.

## Limits

- With maps, the optimization is less stable than without. On 2×2 at $g^2=1$ one of two seeds diverged in the 1500-step run and left no data, when the regularization of the metric was reduced to $10^{-3}$.
- Networks can also create a second maximum of $|\Psi_G|^2$ that the training chains never visit. All points with maps were therefore sampled again with half of the chains started at random configurations (`mixed_start` in `results.csv`), and R-hat stays below 1.03.
- Without maps, half of the chains start at random for $g^2\ge0.4$. Below that all start at the ordered configuration, because random starts can get stuck there. R-hat cannot show missed sectors of the flux at these couplings.
- One random seed per point, except where noted.

## Audit

An independent agent checked this record before the merge and wrote neither the code nor the text. It read all figures again with its own program and found the same published values, calculated the free fermions and the exact 2×2 energies independently, and recomputed the tables. It found the other reference state and orbitals, a wrong number in the test with Fig. 8, the missing error bars and the unread sizes of Fig. 6. The text above contains the corrections. It did not repeat a run on a GPU.

## Commands

```sh
python compact_qed.py run two_flavors --g2 1.0           # about 100 s on one A100
python compact_qed.py run pure_gauge --g2 0.5 --maps
python compact_qed.py run two_flavors --g2 0.3 --maps --steps 150 --mixed-above 0
python compact_qed.py run two_flavors --g2 1.0 --L 2 --chains 2048 --maps --step 0.03
python compact_qed.py run two_flavors --g2 0.3 --L 2 --chains 1024 --backflow --steps 450 --draws 100 --thin 4 --mixed-above 0
python compact_qed.py run two_flavors --g2 1.0 --L 4 --chains 1024 --backflow --steps 450 --draws 60 --thin 4
python compact_qed.py run two_flavors --g2 1.0 --backflow --smaller 4 --steps 900      # 94 minutes
python compact_qed.py run finite_density --g2 0.4 --draws 32 --mu 1.5         # species mixed, about 220 s
python compact_qed.py run finite_density --g2 0.4 --draws 32 --imbalance 4    # fixed number
python compact_qed.py collect data
python compact_qed.py run two_flavors --L 16 --g2 1.7 --draws 32 --spins --out data/spins    # for spins.py
python spins.py
python plot.py data figure.pdf
```

`--smaller L` optimizes the network on an $L\times L$ lattice first, and `--single` minimizes the backflow in single precision. The stored runs are older than `--single` and use double precision.

`published.csv` holds the numbers read from the vector graphics of the two papers, `published_spins.csv` those of Figs. 7 and 8 and of Fig. 6 from $L=10$ on, and `published_density.csv` those at finite density as they are in the figure. `compact_qed.py collect` applies the shift and the mass described above. `data/density.csv` has the comparison at finite density. `data/results.csv` has every other completed run, including error bars, R-hat and the variance of the local energy.
