r"""Means and errors of correlated samples.

Samples have the axes `(chain, draw)`. The integrated autocorrelation time is
$\tau=1+2\sum_{t\ge1}\rho_t$ in units of the stored draws, so $n$ draws are worth $n/\tau$
independent ones and $\tau=1$ means no correlation.
"""

import math
from collections.abc import Callable
from typing import Any, NamedTuple

import numpy as np
from gaussianx.observable.mcmc import diagnostics

__all__ = ["Estimate", "estimate", "jackknife"]


class Estimate(NamedTuple):
    """Mean, standard error, and what is needed to judge the error."""

    mean: float
    error: float
    ess: float = math.nan
    """Effective number of independent samples."""
    rhat: float = math.nan
    """Split R-hat; chains that agree give 1."""
    tau: float = math.nan
    """Integrated autocorrelation time in draws."""

    def __str__(self) -> str:
        """The usual short form, for example `-11.868(4)`."""
        if np.ndim(self.mean):
            return f"Estimate of shape {np.shape(self.mean)}"
        if not (math.isfinite(self.error) and self.error > 0):
            return f"{self.mean:.6g} +- {self.error:.2g}"
        digits = max(0, 1 - math.floor(math.log10(self.error)))
        shown = round(self.error, digits)
        last = f"{shown:.{digits}f}" if shown >= 1 else str(round(shown * 10**digits))
        return f"{self.mean:.{digits}f}({last})"


def estimate(values: Any) -> Estimate:
    """Mean of real samples of shape `(chain, draw, ...)` with an error that includes autocorrelation.

    Further axes, for instance of a correlation function, become axes of every number in the result.
    """
    x = np.asarray(values)
    if x.ndim < 3:
        return _estimate(x)
    entries = [_estimate(v) for v in np.moveaxis(x.reshape(*x.shape[:2], -1), -1, 0)]
    return Estimate(*(np.reshape(field, x.shape[2:]) for field in zip(*entries, strict=True)))


def _estimate(x: np.ndarray) -> Estimate:
    d = diagnostics(x)
    chains, draws = x.shape
    constant = np.ptp(x, axis=1) == 0
    if chains >= 8 and constant.any() and not constant.all():
        # Short chains of a discrete quantity can be constant by chance, which leaves their
        # autocorrelation undefined. The scatter between the independent chains still gives the error.
        between, within = np.var(x.mean(1), ddof=1), np.mean(np.var(x, axis=1, ddof=1))
        tau = max(1.0, between * draws / np.var(x, ddof=1))
        error = math.sqrt(np.var(x, ddof=1) * tau / x.size)
        rhat = math.sqrt((draws - 1) / draws + between / within)
        return Estimate(d["mean"], error, x.size / tau, rhat, tau)
    return Estimate(d["mean"], d["mcse"], d["ess"], d["rhat"], d["tau"])


def jackknife(function: Callable[..., Any], *values: Any, bins: int = 32) -> Estimate:
    r"""A function of several means, such as a susceptibility, with its bias removed.

    `function` receives the means of all `values`, arrays of shape `(chain, draw)`. Every chain
    is cut into the same number of consecutive bins, about `bins` in total. The error is
    reliable only if a bin is much longer than the autocorrelation time.
    """
    arrays = [np.asarray(v, float) for v in values]
    chains, draws = arrays[0].shape
    per_chain = max(1, math.ceil(bins / chains))
    length = draws // per_chain
    if length < 1 or chains * per_chain < 2:
        raise ValueError(f"{chains} chains of {draws} draws cannot fill {bins} bins.")
    means = np.stack([a[:, : length * per_chain].reshape(chains * per_chain, length).mean(1) for a in arrays])
    n = means.shape[1]
    total = means.mean(1)
    left_out = np.array([function(*((n * total - means[:, b]) / (n - 1))) for b in range(n)], float)
    average = left_out.mean()
    full = function(*total)
    bias = (n - 1) * (average - full)
    error = np.sqrt((n - 1) * np.mean((left_out - average) ** 2))
    return Estimate(float(full - bias), float(error))
