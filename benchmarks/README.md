# Benchmarks

| Directory | Paper | State |
|---|---|---|
| [`compact_qed`](compact_qed/) | Bender, Emonts & Cirac, [arXiv:2304.05916](https://arxiv.org/abs/2304.05916) | 8×8 with and without two species of fermions; the coupling of the flux figure is inferred; at finite density states that mix the species reach the published energies for m = 0, our states of fixed number do not; orbitals that depend on the occupations agree with exact 2×2 energies within 0.02% |
| [`periodic_gaussian`](periodic_gaussian/) | Bender, Emonts, Zohar & Cirac, [arXiv:2006.10038](https://arxiv.org/abs/2006.10038) | ground states up to 20×20 and real-time quenches; quenches without charges agree within 0.002; the string tension agrees within about 8% with the method that the paper uses at each coupling, and the other method differs more; the quench with charges is reproduced only in part |
| [`pure_su2`](pure_su2/) | Spriggs, Greplova, Carrasquilla & Nys, [arXiv:2509.12323](https://arxiv.org/abs/2509.12323) | SU(2) without fermions on 12×12 and 4×4×4, all couplings of Figs. 2 and 7; energies on 12×12 agree within 0.1%, Creutz ratios at weak coupling differ by up to 7%; the released energies on 4×4×4 use one of three planes |
| [`su2_matter`](su2_matter/) | [arXiv:2607.26131](https://arxiv.org/abs/2607.26131) | up to 8×8; single terms agree with the released data for g² ≤ 2.8 on 8×8, total energies and strong coupling disagree for an unknown reason; on 2×2 maps with backflow are within 0.001 per site of exact diagonalization for g² ≥ 2, and on 4×4 all energies are below those of [arXiv:2612.19469](https://arxiv.org/abs/2612.19469); the hysteresis of the flux in [arXiv:2607.26132](https://arxiv.org/abs/2607.26132) is not found; added baryons that move as a superposition of determinants reach the exact energies of SU(2) on 2×2; SU(3) with up to two added baryons on 4×4; two static charges at distance 3 on 4×4, where the string between them breaks below m ≈ 1.9 at g² = 4 |
| [`holstein`](holstein/) | analytic states of [arXiv:1707.05902](https://arxiv.org/abs/1707.05902), energies of [arXiv:2405.08701](https://arxiv.org/abs/2405.08701) | half-filled rings up to 16 sites and one electron: a flow or a backflow of the phonon coordinates removes at least 98% of the error of the analytic states where exact energies exist; for one electron at strong coupling only if the optimization passes through weaker couplings |
| [`falicov_kimball`](falicov_kimball/) | Antipov, Javanmard, Ribeiro & Kirchner, [arXiv:1605.01390](https://arxiv.org/abs/1605.01390) | Table I and Figs. 1 to 4 on lattices up to 48×48: transition temperatures within 1.4% of those of Fig. 1, most curves within 5% in the median; Fig. 2(c, f) belongs to U = 6, not to the 5.25 of its caption |
| [`neural_backflow`](neural_backflow/) | Luo & Clark, [arXiv:1807.10770](https://arxiv.org/abs/1807.10770) | 4×4 Hubbard model at three fillings: with 32 or more hidden neurons the error of the energy agrees with the published one within 0.08 percentage points below half filling, and is up to 0.3 points larger at half filling |
| [`neural_thermofield`](neural_thermofield/) | Nys & Carrasquilla, [arXiv:2512.04663](https://arxiv.org/abs/2512.04663) | cooling of the doped 4×4 Hubbard model: for β ≥ 1 the distance from the exact energies agrees with the published one within 0.03 |
| [`neural_gaussian_peps`](neural_gaussian_peps/) | Chi, Chen & Chan, [arXiv:2611.26604](https://arxiv.org/abs/2611.26604) | script only; without a projection on a symmetry sector the optimization does not converge reliably; no result claimed |

## Open

| Paper | First target | Missing |
|---|---|---|
| Xie, Zhang & Wang, [arXiv:2105.08644](https://arxiv.org/abs/2105.08644) | three electrons in a quantum dot at β = 10, table of the appendix | a flow that commutes with permutations |
| Bleiziffer, Wang & Shi, [arXiv:2612.03288](https://arxiv.org/abs/2612.03288) | 21 polar molecules, Fig. 1 | Pfaffians of orbitals in continuous space |
| Gao & Günnemann, [arXiv:2405.14762](https://arxiv.org/abs/2405.14762) | second-row atoms, Fig. 3 | the same |
