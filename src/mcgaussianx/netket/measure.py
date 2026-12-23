"""Evaluation of optimized states on Markov chains that the optimization never used."""

from typing import Any

import netket as nk


def independent_state(state: Any, *, n_samples: int, n_discard_per_chain: int, seed: int, chunk_size=None):
    """Return a NetKet `MCState` with the parameters of `state` and new random chains.

    The energy of the last optimization step is biased by the samples that selected the
    update, and its chains may not have forgotten earlier parameters.
    """
    return nk.vqs.MCState(
        state.sampler,
        state.model,
        variables=state.variables,
        n_samples=n_samples,
        n_discard_per_chain=n_discard_per_chain,
        chunk_size=chunk_size,
        sampler_seed=seed,
    )


def summary(state: Any, operator: Any) -> dict[str, float]:
    """Energy with its statistical error and the diagnostics needed to trust that error."""
    e = state.expect(operator)
    return {
        "energy": float(e.mean.real),
        "error": float(e.error_of_mean),
        "variance": float(e.variance),
        "rhat": float(e.R_hat),
        "tau": float(e.tau_corr),
        "acceptance": float(state.sampler_state.acceptance),
    }
