# Falicov–Kimball model on the square lattice (`arXiv:1605.01390`)

Table I and Figs. 1 to 4 of A. E. Antipov, Y. Javanmard, P. Ribeiro and S. Kirchner, *Interaction-tuned Anderson versus Mott localization*, Phys. Rev. Lett. **117**, 146601 (2016), [arXiv:1605.01390v2](https://arxiv.org/abs/1605.01390v2). Electrons without spin hop between neighboring sites of a periodic L×L lattice and repel immobile ions:

$$
H=-\sum_{\langle i,j\rangle}(c_i^\dagger c_j+c_j^\dagger c_i)+U\sum_ic_i^\dagger c_iw_i-\frac U2\sum_i(c_i^\dagger c_i+w_i).
$$

Here $w_i$ is the number of ions at the site $i$, 0 or 1. The hopping is the unit of energy. On average half of the sites hold an electron and half of them an ion. For given ions the electrons are free, so the ions are sampled with Markov chains whose weight is the partition function of the electrons.

![Phase diagram](fig1.webp)

Below the lowest line the ions form a checkerboard (charge density wave, CDW). Above it the ions are disordered. The electrons are then localized (Anderson insulator, AI) or have a gap (Mott insulator, MI). WL (weak localization) marks finite lattices that are smaller than the localization length, and FG is the free Fermi gas at U = 0.

All 20 transition temperatures are within 1.4% of the published ones. The line between AI and MI lies at the published U or up to 0.4 below it. It marks the interaction beyond which less than one level in ten million is at the Fermi level, and our runs hold ten million levels per point. From T = 0.15 to 0.3 the area WL ends within 0.11 of the published border. At T = 0.35 ours is at U = 4.23(13) and the published one at 4.5. The inset repeats the lines without the area WL, which does not exist on the infinite lattice.

![Density of states and inverse participation ratio](fig2.webp)

**(a–c)** Density of states (DOS) and **(d–f)** inverse participation ratio (IPR) of the modes at T = 0.15 in the regions WL, AI and MI. The IPR is about one over the number of sites that a mode occupies. **(g)** IPR and **(h)** DOS at the Fermi level for five temperatures. In (g) each temperature has points for every lattice, and the labels name the lattices. At U = 1 the IPR falls nearly in proportion to one over the number of sites, so the modes fill the lattice. At U = 5 it hardly depends on it, so they are localized. Our curves agree with the published ones if U is 6 in panels (c, f), as printed there. The caption gives 5.25, and our DOS for 5.25 differs from panel (c) by 31% in the median.

![Conductivity](fig3.webp)

**(a–d)** Real part σ′ of the conductivity at T = 0.5. At U = 1 it drops to zero at a frequency that becomes smaller on larger lattices, at U = 5.2 it is the same on all of them. **(e)** At ω = 0.01 and U = 5.2 it falls as $e^{-1.33/T}$. The paper states $e^{-1.37/T}$, and the same fit to its symbols gives $e^{-1.33/T}$. **(f)** The Drude weight D, which is the weight of the peak at zero frequency, vanishes for every U > 0.

![Order of the ions](fig4.webp)

**(a–d)** Specific heat, susceptibility and Binder cumulant of the ions at U = 6, with our transition temperature 0.1275(4) as the dotted line. **(e)** Distribution of the energy per site at the transition for U = 0.5. The shoulder on the right moves toward the maximum on larger lattices. The paper concludes from this that the transition, which looks first-order on finite lattices for U ≲ 3, is continuous on the infinite one.

## Comparison with the published values

`ratio` is the median of our values divided by the published ones, `distance` the median of |ratio − 1| over the points of the panel, and `within` the share of the points that differ by less than two standard errors ([`agreement.csv`](data/agreement.csv)). Points with the published value zero are left out, and so is the published border of AI and WL at T = 0.137, because our lowest temperature is 0.15.

| Panel | points | ratio | distance | within |
|---|---:|---:|---:|---:|
| Fig. 1, transition temperature | 20 | 1.005 | 0.6% |  |
| Fig. 1, Mott line | 13 | 0.972 | 2.8% |  |
| Fig. 1, border of AI and WL | 5 | 0.981 | 1.9% |  |
| Fig. 2(a), DOS at U = 1 | 692 | 1.000 | 2.1% |  |
| Fig. 2(b), DOS at U = 3.5 | 798 | 1.002 | 3.4% |  |
| Fig. 2(c), DOS at U = 5.25, as in the caption | 513 | 0.861 | 31.4% |  |
| Fig. 2(c), DOS at U = 6 | 513 | 1.005 | 5.2% |  |
| Fig. 2(d), IPR at U = 1 | 873 | 1.000 | 0.2% |  |
| Fig. 2(e), IPR at U = 3.5 | 863 | 0.999 | 1.3% |  |
| Fig. 2(f), IPR at U = 5.25, as in the caption | 561 | 0.863 | 21.5% |  |
| Fig. 2(f), IPR at U = 6 | 561 | 1.002 | 1.1% |  |
| Fig. 2(g), IPR(0) | 326 | 1.000 | 0.6% |  |
| Fig. 2(h), DOS(0) | 183 | 1.001 | 1.3% |  |
| Fig. 3(a), σ′ at U = 1 | 271 | 0.999 | 0.8% |  |
| Fig. 3(b), σ′ at U = 1, low frequencies | 254 | 0.968 | 3.8% |  |
| Fig. 3(c), σ′ at U = 5.2 | 285 | 1.002 | 2.4% |  |
| Fig. 3(d), σ′ at U = 5.2, low frequencies | 242 | 0.997 | 2.5% |  |
| Fig. 3(e), σ′(0.01) | 5 | 0.963 | 3.7% |  |
| Fig. 4(a), specific heat | 210 | 0.988 | 2.7% | 71% |
| Fig. 4(b), susceptibility | 210 | 0.977 | 3.3% | 78% |
| Fig. 4(c), Binder cumulant | 195 | 1.003 | 0.4% | 78% |
| Fig. 4(e), P(E/V) | 97 | 1.014 | 7.3% |  |

Transition temperature and exponents from the scaling of the 8×8, 12×12 and 16×16 lattices ([`table1.csv`](data/table1.csv)). The Ising exponents are ν = 1 and γ = 1.75.

| U | $T_c$ | published | $\nu$ | published | $\gamma$ | published |
|---:|---:|---:|---:|---:|---:|---:|
| 3 | 0.1367(2) | 0.1370 | 1.05(3) | 0.97(7) | 1.79(6) | 1.76(2) |
| 5 | 0.1360(2) | 0.1339 | 1.03(4) | 0.92(11) | 1.82(8) | 1.74(7) |
| 7 | 0.1191(2) | 0.1171 | 0.97(4) | 1.00(11) | 1.71(7) | 1.74(7) |
| 10 | 0.0954(1) | 0.0951 | 0.99(4) | 1.02(2) | 1.78(7) | 1.73(7) |
| 12 | 0.0835(1) | 0.0824 | 0.96(4) | 1.02(17) | 1.71(7) | 1.74(7) |

## How it is calculated

**Sampling.** One sweep ([`LocalSweep`](../../src/mcgaussianx/lowrank.py)) visits all sites and proposes to add or to remove an ion at each of them, but leaves out every site with the probability 1/8. Half of the chains start with a checkerboard and half with random ions.

| Runs | Lattices | Chains | Sweeps before the first measurement | Measurements | Sweeps between them |
|---|---|---:|---:|---:|---:|
| Fig. 1, Table I, Fig. 4(a–d) | 8×8, 12×12, 16×16 | 64 | 300 | 240 | 5 |
| Fig. 4(e) | 12×12, 16×16, 24×24 | 32 | 300 | 800 | 5 |
| Figs. 2 and 3 | 16×16, 24×24, 32×32 | 128, 32, 16 | 200 at T = 0.15, 50 above | 40 | 5 |
| Figs. 2 and 3 | 48×48 | 4 | 200 at T = 0.15, 50 above | 24 | 5 |
| Fig. 2(h) for U > 5 | 16×16 | 128 | 100 | 320 | 2 |

**DOS and IPR.** Every measured configuration is diagonalized. Its levels $\varepsilon_n$ count from the chemical potential, and $\psi_n$ are its modes. DOS(ω) is the share of the levels per unit of energy, in bins of the width 0.05, and

$$
\mathrm{IPR}(\omega)=\frac{\sum_n\delta(\omega-\varepsilon_n)\sum_i|\psi_{n,i}|^4}{\sum_n\delta(\omega-\varepsilon_n)}.
$$

Both are averages over the configurations. DOS(0) in Fig. 2(h) is the share of the levels with |ω| < 0.04.

**Conductivity.** With the number of sites $V=L^2$, the current $J$ along x, the Fermi functions $f_n$, and the kinetic energy $K_x$ of the bonds along x,

$$
\sigma'(\omega)=\frac\pi V\sum_{\varepsilon_m>\varepsilon_n}\frac{f_n-f_m}{\varepsilon_m-\varepsilon_n}|\langle m|J|n\rangle|^2\delta(\omega-\varepsilon_m+\varepsilon_n),\qquad
D=-\frac\pi V\langle K_x\rangle-2\int_0^\infty\sigma'(\omega)d\omega.
$$

**Order of the ions.** With $\phi=\sum_r(-1)^{x+y}w_r/V$, the susceptibility is $\chi=V(\langle\phi^2\rangle-\langle|\phi|\rangle^2)$ and the Binder cumulant is $B=1-\langle\phi^4\rangle/(3\langle\phi^2\rangle^2)$.

**Lines of Fig. 1.** At the transition the Binder cumulants of the 8×8 and 12×12 lattices cross. Each of them is a cubic polynomial fitted to nine temperatures. The Mott line lies in the middle between the largest U with DOS(0) > 1e-7, the criterion of the paper, and the next one, larger by 0.2. The border between WL and AI is the smallest U at which IPR(0) on the 32×32 lattices reaches that on the 16×16 lattices, or the U where it comes closest.

**Table I.** The Binder cumulants are fitted by one cubic polynomial of $(T/T_c-1)L^{1/\nu}$, and then $V\langle\phi^2\rangle$ by $L^{\gamma/\nu}$ times another one. The errors are the spread of 200 fits after adding random errors to the data.

## Settings that we inferred

- **Width of the peaks.** The paper gives the broadening 1e-3 without a definition. The low-frequency end of Fig. 3(b, d) fits Lorentzians with the full width 1e-3 at half of their height, and the absorption without the peaks at negative frequencies. On 16×16 lattices the published σ′ for ω < 0.03 then agrees within 3% in the median. In a test with lines twice as wide our values at ω → 0 were 1.7 times the published ones. IPR(0) hardly depends on the width: lines ten times as wide change it by 0.1% in the median and by at most 9% (`ipr_wide` in `fig2_ipr.csv`).
- **Levels at the Fermi level.** The paper does not say which levels count for DOS(0). The share of the levels with |ω| < 0.04 agrees with Fig. 2(h) within 1.3% in the median. We apply the criterion DOS(0) > 1e-7 of the Mott line to the same share.
- **Units.** Figs. 2(a–c) show ten times the DOS per site, Figs. 2(d–f) ten times the IPR, and Fig. 3(e) 1000 times the values of Fig. 3(d) at ω = 0.01.
- **Lattices without a stated size.** Fig. 2(h) is calculated on 16×16, Fig. 3(e) on 24×24 and Fig. 3(f) on 16×16 lattices.

## Differences and open questions

- **Transition temperature at U = 6.** Fig. 1 has 0.1281, and the line in Fig. 4 stands at 0.126. Ours is 0.1275(4). The published Binder cumulants of the three lattices agree within three standard errors from 0.125 to 0.128.
- **Table I.** For U = 5 and 7 its transition temperatures (0.1339, 0.1171) are 1.3% and 1.5% below those of Fig. 1 (0.1356, 0.1189). Ours agree with Fig. 1.
- **Ordered phase in Fig. 4.** Below T = 0.12 the published C and χ of the 16×16 lattice lie above ours, at T = 0.1 with 0.86(12) against 0.389(5) and 0.80(21) against 0.040(1). Up to T = 0.11 ours are equal on the three lattices within one standard error. Above T = 0.12 the published values of this lattice are 1.7 standard errors higher in the median.
- **Conductivity.** The published values of Fig. 3(b) lie above ours in the median, from 1% on the 16×16 lattice to 11% on the 48×48 lattice. Those of Fig. 3(e) lie 3 to 6% above ours.
- **Drude weight of free electrons.** The text gives D = 1 for U = 0, and Fig. 3(f) shows 1.176. Ours is 1.177, which is π times the size of the kinetic energy per site in the bonds along x at T = 0.5.
- **Border of WL for T ≥ 1.** IPR(0) on the 32×32 lattices stays below that on the 16×16 lattices up to U = 5, the largest interaction of Fig. 2(g). The line stands where the two come closest, at U = 4.75 or 4.8. They differ by at most 2.2% there, and the ratio has an error of 1%.
- **Border of MI.** On an infinite lattice some regions without ions are large enough for a level at the Fermi energy, for every U < 8. They are rare, so this line depends on the limit that counts as zero.
- **Slow chains.** R̂ compares the spread of the chains with the spread within them and is 1 for converged chains. For the energy it is at most 1.02 in the runs for the transition, Table I and Fig. 4. In five runs for Fig. 2(g) it is above 1.1. The largest value is 1.16, on the 32×32 lattice at T = 0.15 and U = 4, close to the transition (`rhat` in the tables).

## Files

```sh
python reproduce_1605_01390.py --shard 0 16      # one sixteenth of the Markov chains, on a GPU
python reproduce_1605_01390.py --stage collect   # write the tables and draw
python digitize_1605_01390.py <source>           # read Figs. 1 to 4 from the TeX source of the paper
```

The 1,281 runs take 37 hours in total on A100 and V100 cards, 4 to 9 minutes each on the largest lattices. Collecting and drawing takes half a minute on a CPU.

| File | Content |
|---|---|
| `data/fig1_ordering.csv` | order of the ions at nine temperatures around the transition for 20 values of U |
| `data/fig1_lines.csv` | lines of Fig. 1 with their errors |
| `data/fig2_spectra.nc`, `data/fig2_ipr.csv`, `data/fig2_levels.csv` | Fig. 2(a–f), (g) and (h) |
| `data/fig3_conductivity.nc`, `data/fig3_weights.csv` | Fig. 3(a–d) and (e, f) |
| `data/fig4_ordering.csv`, `data/fig4_energies.csv` | Fig. 4(a–d) and (e) |
| `data/table1.csv`, `data/agreement.csv` | the comparisons above |
| `data/published_phase_diagram.csv`, `data/published_figures.csv` | points and curves of the published figures |
