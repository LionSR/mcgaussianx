r"""Minimization of sampled energies and free energies.

`minimize` serves every state of `gaussianx.vqs.conditional`, pure or thermal, with Markov
chains or direct samples. `natural_gradient` is stochastic reconfiguration for a wavefunction
given by $\ln\psi$. It solves in the space of samples or of parameters, whichever is smaller.
"""

import copy
from collections.abc import Callable
from functools import partial
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from gaussianx.operator.local import local_value
from gaussianx.vqs.conditional import Amplitude, Conditional
from jax import Array
from jax.flatten_util import ravel_pytree

from .sampling import Chains

__all__ = [
    "FlowEstimate",
    "Gradient",
    "History",
    "clip_deviations",
    "imaginary_time_step",
    "minimize",
    "natural_gradient",
]


class Gradient(NamedTuple):
    r"""Direction of steepest descent in Hilbert space, $\delta\psi\approx-(H-E)\psi$, and the sampled energy."""

    direction: Any
    energy: Array
    variance: Array


class FlowEstimate(NamedTuple):
    """The state before a step of imaginary time, from weighted samples."""

    energy: Array
    error: Array
    """Statistical error for independent samples."""
    variance: Array
    effective_samples: Array


class History(NamedTuple):
    """Objective, energy variance and state of the chains at every step."""

    value: Array
    variance: Array
    acceptance: tuple[Array, ...]
    drift: Array


def clip_deviations(deviation: Array, variance: Array, width: float) -> Array:
    """Limit the modulus of local deviations to `width` standard deviations.

    One configuration near a node can have a local energy far outside the spectrum and would
    otherwise determine the whole update.
    """
    bound = width * jnp.sqrt(variance)
    size = jnp.abs(deviation)
    return deviation * jnp.minimum(1, bound / jnp.where(size == 0, 1, size))


def natural_gradient(
    log_psi: Callable[[Any, Any], Array],
    params: Any,
    x: Any,
    local: Array,
    *,
    shift: float | Array = 1e-3,
    weights: Array | None = None,
    guess: Any = None,
    clip: float | None = None,
    chunk: int = 1024,
) -> Gradient:
    r"""Return $d\theta/d\tau$ of real parameters for $\psi\to e^{-\tau H}\psi$, projected on the manifold.

    With the centered logarithmic derivatives $O$ and local energies $\epsilon$ this solves
    $\mathrm{Re}(O^\dagger O)\,\dot\theta=-\mathrm{Re}(O^\dagger\epsilon)$, regularized by `shift` times the mean eigenvalue of the metric.
    A step $\theta\to\theta+\tau\dot\theta$ lowers the energy at the rate $dE/d\tau=-2\,\mathrm{Var}\,H$ of the exact flow
    if the manifold contains it.

    Parameters
    ----------
    log_psi
        `log_psi(params, x)` for one configuration. If it returns a real number, the
        wavefunction has a fixed sign structure and the linear system is half as large.
    x, local
        Configurations with one leading axis and their local energies.
    weights
        Weights of the samples if they do not follow $|\psi|^2$; they need no normalization.
    guess
        Expected solution. The samples determine only its correction (SPRING, arXiv:2401.10190).
    clip
        Largest deviation of a local energy in standard deviations, for the direction only.
    chunk
        Number of samples differentiated together.
    """
    flat, unravel = ravel_pytree(params)
    if jnp.iscomplexobj(flat):
        raise TypeError("The parameters must be real; store real and imaginary parts separately.")

    def parts(theta, z):
        value = log_psi(unravel(theta), z)
        return jnp.stack((value.real, value.imag)) if jnp.iscomplexobj(value) else value[None]

    J = jax.lax.map(lambda z: jax.jacrev(parts)(flat, z), x, batch_size=chunk)
    n = len(local)
    w = jnp.full(n, 1 / n, J.dtype) if weights is None else weights / jnp.sum(weights)
    energy = jnp.sum(w * local)
    deviation = local - energy
    variance = jnp.sum(w * jnp.abs(deviation) ** 2)
    if clip is not None:
        deviation = clip_deviations(deviation, variance, clip)
        deviation = deviation - jnp.sum(w * deviation)
    root = jnp.sqrt(w)[:, None]
    f = (jnp.stack((deviation.real, jnp.imag(deviation)), 1)[:, : J.shape[1]] * root).ravel()
    J = ((J - jnp.tensordot(w, J, 1)) * root[..., None]).reshape(len(f), -1)

    velocity = jnp.zeros_like(flat) if guess is None else ravel_pytree(guess)[0]
    residual = f + J @ velocity
    c = shift * jnp.sum(J**2) / J.shape[1]
    # J^T (J J^T + c)^-1 = (J^T J + c)^-1 J^T
    if J.shape[0] <= J.shape[1]:
        kernel = J @ J.T + c * jnp.eye(J.shape[0], dtype=J.dtype)
        velocity -= J.T @ jax.scipy.linalg.solve(kernel, residual, assume_a="pos")
    else:
        metric = J.T @ J + c * jnp.eye(J.shape[1], dtype=J.dtype)
        velocity -= jax.scipy.linalg.solve(metric, J.T @ residual, assume_a="pos")
    return Gradient(unravel(velocity), energy.real, variance)


def _energy_gradient(state: Any, operators: tuple, x: Any, T: Array, chunk: int | None) -> tuple[Array, Any]:
    """Local values, and the gradient of E - TS from equally weighted samples, `chunk` of them at a time.

    The result is that of `gaussianx.operator.local.objective` for any `chunk`.
    """
    n = len(jax.tree.leaves(x)[0])
    chunk = n if chunk is None else chunk
    if n % chunk:
        raise ValueError(f"`chunk` = {chunk} must divide the number of samples, {n}.")

    def total(state, z):
        values = local_value(operators, state, z)
        log_p = jax.vmap(state.log_probability)(z).astype(values.real.dtype)
        weighted = values.real + jax.lax.stop_gradient(values.real) * log_p
        return (jnp.sum(weighted) / n, jnp.sum(log_p) / n), values

    def add(sums, z):
        _, pull, values = jax.vjp(lambda s: total(s, z), state, has_aux=True)
        one, zero = jnp.ones((), values.real.dtype), jnp.zeros((), values.real.dtype)
        return jax.tree.map(jnp.add, sums, (pull((one, zero))[0], pull((zero, one))[0])), values

    empty = jax.tree.map(jnp.zeros_like, state)
    batches = jax.tree.map(lambda v: v.reshape(n // chunk, chunk, *v.shape[1:]), x)
    (first, score), values = jax.lax.scan(add, (empty, empty), batches)
    values = values.ravel()
    entropy = jax.grad(lambda s: s.entropy())(state)
    mean = jnp.mean(values.real)
    return values, jax.tree.map(lambda a, b, s: a - mean * b - T * s, first, score, entropy)


def _metric(state: Conditional, x: Any, chunk: int | None) -> Array:
    r"""$\mathrm{Re}\langle\partial_a\Psi|(1-|\Psi\rangle\langle\Psi|)|\partial_b\Psi\rangle$ of a pure `Conditional` in all its real parameters.

    It is the covariance of the logarithmic derivatives, as for an amplitude, plus the mean metric of
    the traced target at fixed configuration.
    """
    flat, unravel = ravel_pytree(state)
    inner, unravel_inner = ravel_pytree(state.params)

    def parts(value):
        return jnp.stack((value.real, value.imag * jnp.ones(())))

    def ket(moved, z):
        """Logarithm of the amplitude of `moved` at `z`, projected on the target of `state`."""
        overlap = state.target.log_overlap(state.map(moved.params, z), state.map(state.params, z))
        return moved.control.log_psi(moved.control.params, z) + overlap

    def sample(z):
        score = jax.jacrev(lambda q: parts(ket(unravel(q), z)))(flat)
        overlap = lambda p, q: state.target.log_overlap(state.map(unravel_inner(p), z), state.map(unravel_inner(q), z))
        mixed = jax.jacfwd(jax.jacrev(lambda p, q: overlap(p, q).real), 1)(inner, inner)
        return score, mixed

    score, mixed = jax.lax.map(sample, x, batch_size=len(jax.tree.leaves(x)[0]) if chunk is None else chunk)
    n = len(score)
    score = (score - jnp.mean(score, axis=0)).reshape(-1, len(flat))
    metric = score.T @ score / n
    zeros = jax.tree.map(jnp.zeros_like, state)
    marked = copy.replace(zeros, params=jax.tree.map(jnp.ones_like, state.params))
    where = jnp.flatnonzero(ravel_pytree(marked)[0], size=len(inner))
    return metric.at[where[:, None], where].add(jnp.mean(mixed, axis=0))


@partial(jax.jit, static_argnames=("sampler", "optimizer", "steps", "draws", "thin", "natural", "chunk"))
def minimize(
    state: Any,
    operators: tuple,
    sampler: Any,
    chains: Chains,
    optimizer: optax.GradientTransformation,
    *,
    steps: int,
    draws: int,
    thin: int = 1,
    T: float | Array = 0.0,
    natural: bool = False,
    shift: float | Array = 1e-3,
    clip: float | None = None,
    chunk: int | None = None,
) -> tuple[Any, Chains, History]:
    r"""Minimize the energy, or $E-TS$, over all arrays of `state`, in one compiled loop.

    Every step continues the chains with the current parameters, stores `draws` configurations
    per chain and applies `optimizer` to the gradient. The step sizes of the moves follow the state.
    With `natural=True` the gradient of a pure state is replaced by the direction of imaginary time,
    regularized by `shift`, so that `optax.sgd(tau)` makes steps of length `tau`. A pure state is an
    `Amplitude`, or a `Conditional` of an `Amplitude` and a pure target; its entropy is zero, and `T`
    has no effect on it. `clip` limits the local energies of an `Amplitude` as in `natural_gradient`. `chunk` samples are differentiated together, which bounds the memory for states that
    are not an `Amplitude`; it must divide the number of samples. The value recorded for a step was also used for its update; evaluate the final
    state on new samples.

    Returns
    -------
    tuple
        The final state, its chains and the `History`.
    """
    pure = isinstance(state, Amplitude)
    if clip is not None and not pure:
        raise TypeError("`clip` needs a pure state given by its amplitude.")
    if natural and not pure:
        if (
            not isinstance(state, Conditional)
            or not isinstance(state.control, Amplitude)
            or jax.tree.leaves(state.target)
        ):
            raise TypeError(
                "`natural` needs a pure state: an Amplitude, or a Conditional of an Amplitude and a pure target."
            )
        if any(jnp.iscomplexobj(v) for v in jax.tree.leaves(state)):
            raise TypeError("`natural` needs real parameters; store real and imaginary parts separately.")

    def covariance(state, x, deviation):
        """Its gradient is that of the energy, and has no noise in an eigenstate."""
        logs = jax.vmap(state.log_psi, (None, 0))(state.params, x)
        return 2 * jnp.mean((deviation.conj() * logs).real)

    def flatten(x):
        return jax.tree.map(lambda v: v.reshape(-1, *v.shape[2:]), x)

    def step(carry, _):
        state, chains, memory = carry
        chains, x = sampler.run(state, chains, draws, thin=thin)
        x = flatten(x)
        if pure:
            local = local_value(operators, state, x)
        else:
            local, gradient = _energy_gradient(state, operators, x, T, chunk)
        value, variance = jnp.mean(local.real), jnp.var(local)
        if natural and not pure:
            metric = _metric(state, x, chunk)
            force, unravel = ravel_pytree(gradient)
            regular = metric + shift * jnp.trace(metric) / len(force) * jnp.eye(len(force), dtype=force.dtype)
            # The gradient of the energy is twice the overlap of the tangent vectors with H.
            gradient = unravel(jax.scipy.linalg.solve(regular, force / 2, assume_a="pos"))
        elif natural:
            g = natural_gradient(state.log_psi, state.params, x, local, shift=shift, clip=clip)
            gradient = copy.replace(state, params=jax.tree.map(jnp.negative, g.direction))
        elif pure:
            deviation = local - jnp.mean(local)
            if clip is not None:
                deviation = clip_deviations(deviation, variance, clip)
                deviation = deviation - jnp.mean(deviation)
            gradient = jax.grad(covariance)(state, x, deviation)
        else:
            value = value - T * state.entropy()
        # For complex arrays the direction of steepest ascent is the conjugate of what JAX returns.
        gradient = jax.tree.map(jnp.conj, gradient)
        update, memory = optimizer.update(gradient, memory, state)
        record = History(value, variance, chains.acceptance, chains.drift)
        return (optax.apply_updates(state, update), sampler.adapt(chains), memory), record

    carry = state, chains, optimizer.init(state)
    (state, chains, _), history = jax.lax.scan(step, carry, length=steps)
    return state, chains, history


@partial(jax.jit, static_argnames=("model", "chunk"))
def imaginary_time_step(
    model: Any,
    params: Any,
    operator: Any,
    x: Array,
    step: float | Array,
    *,
    power: float | Array = 2.0,
    shift: float | Array = 1e-3,
    chunk: int = 1024,
    guess: Any = None,
) -> tuple[Any, Any, FlowEstimate]:
    r"""Advance a real wavefunction by $\psi\to e^{-\tau H}\psi$ with $\tau=$ `step`, using importance samples.

    Samples of $|\psi|^2$ miss configurations whose amplitude is small but about to grow. The
    flow then loses part of $H\psi$ and the state cools too slowly. Here `x` follows $|\psi|^\alpha$
    with $\alpha=$ `power` $\le2$, and the samples carry the weights $|\psi|^{2-\alpha}$. With fewer samples than
    parameters the solution of smallest norm moves the state too little elsewhere; a `guess`,
    such as the velocity of the previous step, removes most of this error.

    Parameters
    ----------
    model
        A model of `mcgaussianx.models`, or any object with the same method `apply`.
    operator
        Object whose `get_conn_padded(x)` returns connected configurations and real matrix
        elements, for instance a NetKet JAX operator.

    Returns
    -------
    tuple
        The new parameters, $d\theta/d\tau$, and the `FlowEstimate` of the state before the step.
    """

    def log_modulus(theta, z):
        return model.apply({"params": theta}, z[None])[0].real

    def sample(z):
        neighbours, elements = operator.get_conn_padded(z)
        value = model.apply({"params": params}, z[None])[0]
        return value.real, jnp.sum(elements * jnp.exp(model.apply({"params": params}, neighbours) - value)).real

    values, local = jax.lax.map(sample, x, batch_size=chunk)
    w = jax.nn.softmax((2 - power) * values)
    g = natural_gradient(log_modulus, params, x, local, shift=shift, weights=w, guess=guess, chunk=chunk)
    new = jax.tree.map(lambda p, v: p + step * v, params, g.direction)
    error = jnp.sqrt(jnp.sum((w * (local - g.energy)) ** 2))
    return new, g.direction, FlowEstimate(g.energy, error, g.variance, 1 / jnp.sum(w**2))
