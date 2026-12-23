# Compact QED in 2+1 dimensions

Variational Monte Carlo for U(1) gauge fields and staggered fermions after Bender, Emonts and Cirac ([arXiv:2304.05916](https://arxiv.org/abs/2304.05916), Figs. 6 and 7), on the 8×8 torus with `mcgaussianx.gauge`.

$$
H=\frac{g^2}{2}\sum_\ell E_\ell^2+g_\mathrm{mag}\sum_p(1-\cos\theta_p)-t\sum_{\ell\alpha}(\psi^\dagger_\alpha e^{i\theta}\psi_\alpha+\mathrm{h.c.})
$$

![Energies without fermions, and flux with two species](figure.webp)

## Without fermions, $g_\mathrm{mag}=1/g^2$

- Our energies agree with the published ones within 1.1% at all 39 couplings. Above $g^2=2$ they equal those of the complex periodic Gaussian states of [arXiv:2006.10038](https://arxiv.org/abs/2006.10038), the other data set of Fig. 6, within 0.03%.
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

- **Coupling.** The $g^2$ of the published flux figure is half of the $g^2$ in the Hamiltonian above. The paper compares its figure with determinantal Monte Carlo by Xu et al. ([arXiv:1807.07574](https://arxiv.org/abs/1807.07574)), whose electric term $\frac{JN_f}{8}\sum L^2$ means $J=2g^2$ for two species. The published points match these data for $J=4g^2$, the factor that the paper quotes. The table, the figure and `results.csv` therefore show the published points at $2g^2$. This is our inference and not a statement of the paper. The energy in its study of the chemical potential supports it: the figure for "$g^2=0.2$" shows about −207.5 for the same Hamiltonian at half filling, and we find −220.9 at $g^2=0.2$ and −208.0 at 0.4. The figure without fermions needs no change.
- **Published state.** Without maps our flux is lower than the published one by 0.002 to 0.021 at the 17 common couplings.
- **Monte Carlo.** Without maps the difference is at most 0.009 up to $g^2=1$ and grows to 0.026 at 1.75. The Monte Carlo data were read from a figure and have an error from the time step. If the step is 0.2, as stated for another figure of that paper, this error can be as large as the difference: exact 2×2 calculations at $g^2=1$ give a shift of about 0.01. This comparison therefore cannot decide which state has the better flux.
- **Maps.** They lower the energy by 0.4% at $g^2=0.3$ and 0.9% at $g^2=1$, with 150 steps instead of 300. A lower energy does not imply a better flux, as the exact results below show.

### Exact results on 2×2

Two species on the 2×2 torus, by exact diagonalization in the electric basis with $|E_\ell|\le5$ ($g^2=0.3$) and $\le4$ ($g^2=1$). One more unit of the cutoff changed the energies by about 0.001.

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

## Limits

- With maps, the optimization is less stable than without. On 2×2 at $g^2=1$ one of two seeds diverged in the 1500-step run and left no data, when the regularization of the metric was reduced to $10^{-3}$.
- Networks can also create a second maximum of $|\Psi_G|^2$ that the training chains never visit. All points with maps were therefore sampled again with half of the chains started at random configurations (`mixed_start` in `results.csv`), and R-hat stays below 1.03.
- Without maps, half of the chains start at random for $g^2\ge0.4$. Below that all start at the ordered configuration, because random starts can get stuck there. R-hat cannot show missed sectors of the flux at these couplings.
- One random seed per point, except where noted.

## Commands

```sh
python compact_qed.py run two_flavors --g2 1.0           # about 100 s on one A100
python compact_qed.py run pure_gauge --g2 0.5 --maps
python compact_qed.py run two_flavors --g2 0.3 --maps --steps 150 --mixed-above 0
python compact_qed.py run two_flavors --g2 1.0 --L 2 --chains 2048 --maps --step 0.03
python compact_qed.py collect data
python plot.py data figure.pdf
```

`published.csv` holds the numbers read from the vector graphics of the two papers. `data/results.csv` has every completed run, including error bars, R-hat and the variance of the local energy.
