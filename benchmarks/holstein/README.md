# Holstein model: analytic and neural non-Gaussian states

How much energy do the analytic non-Gaussian states of Shi, Demler and Cirac ([arXiv:1707.05902](https://arxiv.org/abs/1707.05902)) miss in an electron-phonon problem, and which neural extension recovers it? Two cases of

$$
H=-\sum_i(c_i^\dagger c_{i+1}+\mathrm{h.c.})+\omega\sum_ib_i^\dagger b_i+g\sum_i(n_i-\nu)(b_i+b_i^\dagger)
$$

- a half-filled ring of spinless fermions, $\nu=1/2$, at $\omega=1$, $g=1.5$, the point of Table 2 of [arXiv:2405.08701](https://arxiv.org/abs/2405.08701). The boundary is periodic for an odd and antiperiodic for an even number of fermions;
- one electron with total momentum zero, $\nu=0$, in the frame of the electron.

![Energies of the ring and errors for one electron](figure.webp)

## States

| State | Electrons | Phonons at fixed occupations $n$ | Phonons are |
|---|---|---|---|
| `slater`, analytic | Slater determinant | displacement linear in $n$, one squeezing matrix for all $n$ | traced |
| `electrons` | any wavefunction | the same | traced |
| `polaron` | any wavefunction | displacement and squeezing from a network of $n$ | traced |
| `flow` | any wavefunction | `polaron`, then a normalizing flow of the coordinates that depends on $n$ | sampled |
| `backflow` | any wavefunction, or a determinant with backflow | `polaron`, evaluated at coordinates that a network of $(n,q)$ shifts | sampled |

`electrons` is a lower bound for every state with a linear displacement and a common squeezing, whether its electrons are a determinant or paired. This is the family that Shi, Demler and Cirac use for the Holstein model; their general transformations also rotate the orbitals and include boson numbers. The states with traced phonons are summed over all $n$ and have no statistical error.

## Half-filled ring, energy per site

| Sites | analytic | `electrons` | `polaron` | `flow` | `backflow` | exact | MLP, paper | GFMC, paper |
|---|---|---|---|---|---|---|---|---|
| 4 | −0.88860 | −0.88934 | −0.89129 | −0.89398(1) | −0.893988(3) | −0.893988 | −0.89394(7) | −0.895(1) |
| 6 | −0.85721 | −0.85775 | −0.86508 | −0.86811(2) | −0.868219(6) | −0.86824 | −0.8674(2) | −0.868(1) |
| 8 | −0.84738 | −0.84783 | −0.85774 | −0.86051(4) | −0.86100(1) |  | −0.8606(1) | −0.861(2) |
| 16 | −0.83873 | −0.83900 | −0.85178 | −0.85466(2) | −0.855131(9) |  | −0.8535(2) | −0.854(1) |

The neural states have the lower of two seeds. The two seeds of `backflow` differ by less than 0.00003.

- **The analytic states miss 0.6% of the energy on 4 sites and 1.9% on 16.** Better electrons do not help: `electrons` gains at most 0.1%. Among states whose phonons are Gaussian at fixed $n$, the displacement must be nonlinear in $n$ or the squeezing must depend on $n$.
- **A nonlinear displacement and squeezing recover 50% to 80% of it** and keep Wick's theorem. The rest needs phonons that are not Gaussian at fixed $n$.
- **`backflow` agrees with exact diagonalization** within 0.003% on 4 and 6 sites. On 16 sites it is 0.2% below the MLP of the paper, equal to −0.855, the value of a restricted Boltzmann machine that the paper quotes from earlier work, and within 1.2 standard errors of the Green's function Monte Carlo that it quotes.
- **The electrons need no table.** A determinant with backflow (`--electrons network`) gives the same energies, −0.855136(8) on 16 sites, and its cost does not grow with the number of configurations. `flow` and `backflow` still start from a `polaron` that was optimized by summing over all of them.

## One electron, total energy

| Sites | $\omega$ | $g$ | Gaussian phonons, analytic | `backflow` | exact |
|---|---|---|---|---|---|
| 8 | 1 | 1.2 | −2.69127 | −2.69378(2) | −2.69379 |
| 6 | 0.5 | 1 | −2.77735 | −2.79369(2) | −2.79374 |
| 6 | 0.5 | 1.25 | −3.35947 | −3.51027(9) | −3.51089 |
| 6 | 0.5 | 1.4 | −3.92086 | −4.1982(2) | −4.20182 |
| 6 | 0.5 | 1.5 | −4.50026 | −4.7361(1) | −4.73969 |

The analytic state is the best Gaussian state in the frame of the electron. Its error is largest for slow phonons near the crossover to a small polaron: 4.3% at $g=1.25$, 6.7% at 1.4 and 5.1% at 1.5. The backflow reduces it to 0.02%, 0.09% and 0.08%.

**The start matters.** At $g=1.5$ a backflow that starts from the best Gaussian state stays at its energy, −4.5004(2), for both seeds: this state has one narrow cloud of phonons, and the optimization does not leave it. The value in the table comes from an optimization that passes through $g=1.2$, 1.3 and 1.4 first; those at 1.4 and 1.25 pass through 1.2 and 1.3, and through 1 and 1.1. The table has the lower of two seeds. Nothing in such a run shows the failure: the variance of the local energy is as small as in the successful one, and R-hat is 1.000.

## Limits

- One value of $\omega$ and $g$ for the ring. A few points at weaker coupling or faster phonons on small rings, not part of this folder, gave errors of the analytic states of 0.03% to 0.4%.
- The ring of 8 and 16 sites has no exact reference here.
- The twelve starts of the analytic states, with and without charge order, end at the same energy at every size. On 16 sites this state has a staggered density of 0.145, which breaks the translation symmetry. The phonon networks commute with translations, but the electron part of the neural states is not constrained to be symmetric, and its charge order was not measured.
- One dimension only. The ground state has no sign problem in these cases.

## Commands

```sh
python holstein.py ring --sites 6 --state slater                       # analytic states, a minute
python holstein.py ring --sites 16 --state slater --exact-steps 3000   # the default is too short for 16 sites
python holstein.py ring --sites 6 --state backflow --seed 1            # about a minute on one A100
python holstein.py ring --sites 16 --state backflow --steps 400 --draws 4
python holstein.py ring --sites 16 --state backflow --electrons network --steps 400 --draws 4
python holstein.py one --sites 6 --omega 0.5 --g 1.5 --path 1.2 1.3 1.4
python holstein.py collect data
python plot.py data figure.pdf
python exact.py ring --sites 6 --levels 9                              # needs QuSpin
```

`data/results.csv` has one row per state, seed and setting, with total energies; `polaron` states that several runs repeat are listed once. `exact.csv` has the exact energies at two cutoffs of the phonons where they were computed, and `published.csv` the values of the paper.
