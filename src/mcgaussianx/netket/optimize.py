"""Stochastic reconfiguration with clipped local energies, and a check for divergence."""

from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from jax.flatten_util import ravel_pytree
from netket._src.ngd.sr_srt_common import get_samples_and_pdf
from netket._src.ngd.srt_onthefly import srt_onthefly
from netket.utils import struct

from ..optimize import Moments, adaptive_natural_gradient, clip_deviations


class ClippedSR(nk.driver.VMC_SR):
    """`VMC_SR` in sample space whose gradient limits the outliers of the local energy."""

    clip: float = struct.field(serialize=False, default=5.0)

    def __init__(self, hamiltonian, optimizer, *, clip, **options):
        super().__init__(hamiltonian, optimizer, use_ntk=True, on_the_fly=True, **options)
        self.clip = clip

    def compute_loss_and_update(self):
        local = self.state.local_estimators(self._ham).data
        self._loss_stats = nk.stats.statistics(local)
        deviation = local - self._loss_stats.mean
        clipped = clip_deviations(deviation, self._loss_stats.variance, self.clip)
        value = lambda x: x(self.step_count) if callable(x) else x
        samples, weights = get_samples_and_pdf(self.state)
        self._dp, self._old_updates, self.info = srt_onthefly(
            self.state._apply_fun,
            self._loss_stats.mean + clipped,
            self.state.parameters,
            self.state.model_state,
            samples,
            diag_shift=value(self.diag_shift),
            solver_fn=self._linear_solver,
            mode=self.mode,
            proj_reg=value(self.proj_reg),
            momentum=value(self.momentum),
            old_updates=self._old_updates,
            chunk_size=self.chunk_size_bwd,
            weights=weights,
        )
        return self._loss_stats, self._dp


def clipped_sr(H: Any, optimizer: Any, *, clip: float = 5.0, **options) -> Any:
    """NetKet's `VMC_SR` with local energies clipped to `clip` standard deviations in the gradient.

    One configuration near a node can have a local energy far outside the spectrum, and would
    otherwise determine the whole update. The logged energies are not clipped.
    """
    return ClippedSR(H, optimizer, clip=clip, **options)


@partial(jax.jit, static_argnames=("apply", "chunk"))
def _adaptive_step(apply, params, model_state, x, local, moments, decay, shift, clip, chunk):
    def log_psi(theta, z):
        return apply({"params": theta, **model_state}, z[None])[0].real

    return adaptive_natural_gradient(
        log_psi, params, x, local, moments, decay=decay, shift=shift, clip=clip, chunk=chunk
    )


class AdaptiveSR(ClippedSR):
    """`ClippedSR` for real wavefunctions with the update of `adaptive_natural_gradient`."""

    decay: tuple = struct.field(serialize=False, default=(0.95, 0.995))
    moments: Moments | None = None

    def __init__(self, hamiltonian, optimizer, *, decay, clip, **options):
        super().__init__(hamiltonian, optimizer, clip=clip, mode="real", **options)
        self.decay = decay
        # Zeros rather than None, so that the first step has the tree of all later ones and compiles once.
        zeros = jnp.zeros_like(ravel_pytree(self.state.parameters)[0])
        self.moments = Moments(zeros, zeros, jnp.zeros((), jnp.int32))

    def compute_loss_and_update(self):
        local = self.state.local_estimators(self._ham).data
        self._loss_stats = nk.stats.statistics(local)
        samples, _ = get_samples_and_pdf(self.state)
        shift = self.diag_shift(self.step_count) if callable(self.diag_shift) else self.diag_shift
        gradient, self.moments = _adaptive_step(
            self.state._apply_fun,
            self.state.parameters,
            self.state.model_state,
            samples,
            local.reshape(-1).real,
            self.moments,
            self.decay,
            shift,
            self.clip,
            self.chunk_size_bwd or min(len(samples), 512),
        )
        # The gradient of NetKet is that of the energy, twice the direction of imaginary time.
        self._dp = jax.tree.map(lambda v: -2 * v, gradient.direction)
        return self._loss_stats, self._dp


def adaptive_sr(
    H: Any,
    optimizer: Any,
    *,
    decay: tuple[float, float] = (0.95, 0.995),
    shift: float = 1e-3,
    clip: float = 5.0,
    **options,
) -> Any:
    """Stochastic reconfiguration with first and second moments, for wavefunctions with real parameters.

    See `adaptive_natural_gradient`; `shift` is relative to the mean eigenvalue of the metric. Combine it with an
    `optimizer` that bounds the norm of the update. The matrix of all logarithmic derivatives is stored.
    The options `momentum`, `proj_reg` and `linear_solver` of `VMC_SR` have no effect.
    """
    return AdaptiveSR(H, optimizer, decay=decay, diag_shift=shift, clip=clip, **options)


def stop_outside_spectrum(H: Any, down: int, up: int, *, patience: int = 20):
    r"""Return a NetKet driver callback that ends a diverged optimization with an error.

    The energies of the `Hubbard` Hamiltonian `H` lie within `H.spectral_bounds`. A single
    configuration that an update has made improbable can move the mean of one step outside
    this range, and the chain then leaves it. The run ends when the mean is outside in
    `patience` successive steps, or at once when it is not finite.
    """
    lower, upper = map(float, H.spectral_bounds(down + up, down=down))
    outside = 0

    def callback(step: int, log_data: dict, driver: Any) -> bool:
        nonlocal outside
        energy = np.real(log_data["Energy"].mean)
        outside = 0 if lower <= energy <= upper else outside + 1
        if outside == patience or not np.isfinite(energy):
            raise FloatingPointError(f"Energy {energy} at step {step} is outside [{lower:.4g}, {upper:.4g}].")
        return True

    return callback


def renew_chains(*, every: int, share: float, seed: int = 0):
    """Return a NetKet driver callback that starts a `share` of the Markov chains again at random, `every` few steps.

    Chains that persist through an optimization can stay in a region that the wavefunction has left. The
    energy then looks low, although most of the weight is elsewhere and is never sampled. New chains find that
    weight. All chains are renewed in turn. Between two renewals they should have time to equilibrate.
    """
    key = jax.random.key(seed)

    def callback(step: int, log_data: dict, driver: Any) -> bool:
        if step and step % every == 0:
            state, sampler = driver.state, driver.state.sampler
            chains = state.sampler_state
            fresh = sampler.init_state(state.model, state.variables, seed=jax.random.fold_in(key, step)).σ
            turn = (np.arange(len(fresh)) / len(fresh) - step // every * share) % 1 < share
            # The driver computes the probabilities of all chains again before the next sweep.
            state.sampler_state = chains.replace(σ=np.where(turn[:, None], fresh, chains.σ))
        return True

    return callback
