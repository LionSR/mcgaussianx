# Falicov-Kimball model: a check of `LocalSweep`

Binder ratios of the checkerboard order on 8×8 and 12×12 lattices cross close to the transition temperatures of Antipov, Javanmard, Ribeiro and Kirchner ([arXiv:1605.01390](https://arxiv.org/abs/1605.01390), Table I).

| U | crossing of L = 8 and 12 | published T_c | difference |
|---|---|---|---|
| 3 | 0.1364(2) | 0.1370 | −0.4% |
| 5 | 0.1358(3) | 0.1339 | +1.4% |
| 7 | 0.1193(3) | 0.1171 | +1.9% |
| 10 | 0.0954(2) | 0.0951 | +0.3% |
| 12 | 0.0833(2) | 0.0824 | +1.1% |

The errors are statistical. One pair of small lattices is not extrapolated to infinite size, so these numbers test the sampler and are not new values of T_c. All chains have R-hat below 1.01, with half of them started in the ordered state.

```sh
python transition.py run --U 5 --L 8 --nodes 36 --out data
python transition.py collect data
```
