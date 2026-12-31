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
from gaussianx.operator.local import energy_gradient
from gaussianx.vqs.conditional import Amplitude, Conditional, pure_metric
from jax import Array
from jax.flatten_util import ravel_pytree

from .sampling import Chains, observed, over_samples

__all__ = [
    "FlowEstimate",
    "Gradient",
    "History",
    "Moments",
    "adaptive_natural_gradient",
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


class Moments(NamedTuple):
    """Running averages of the natural gradient of all parameters, as flat arrays, and the number of steps."""

    first: Array
    second: Array
    count: Array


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


class _Tangents(NamedTuple):
    """Weighted, centered logarithmic derivatives `J` and local energies `f`, one row per real component of a sample."""

    J: Array
    f: Array
    flat: Array
    unravel: Callable
    energy: Array
    variance: Array


def ravel_real(params: Any) -> tuple[Array, Callable]:
    """`ravel_pytree` of parameters that must be real."""
    flat, unravel = ravel_pytree(params)
    if jnp.iscomplexobj(flat):
        raise TypeError("The parameters must be real; store real and imaginary parts separately.")
    return flat, unravel


def _tangents(log_psi, params, x, local, weights, clip, chunk) -> _Tangents:
    flat, unravel = ravel_real(params)

    def parts(theta, z):
        value = log_psi(unravel(theta), z)
        return jnp.stack((value.real, value.imag)) if jnp.iscomplexobj(value) else value[None]

    J = over_samples(lambda z: jax.jacrev(parts)(flat, z), x, chunk=chunk)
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
    return _Tangents(J, f, flat, unravel, energy.real, variance)


def _velocity(J: Array, f: Array, shift, guess: Array | None = None, scale: Array | None = None) -> Array:
    r"""Solve $J\dot\theta=-f$ in the least-squares sense, with the correction to `guess` penalized in the metric `scale`$^2$."""
    residual = f if guess is None else f + J @ guess
    weight = jnp.ones(J.shape[1], J.dtype) if scale is None else scale**-2
    c = shift * jnp.sum(jnp.sum(J**2, axis=0) * weight) / J.shape[1]
    # J^T (J J^T + c)^-1 = (J^T J + c)^-1 J^T
    if J.shape[0] <= J.shape[1]:
        # By blocks of parameters, since a scaled copy of J may not fit into memory.
        kernel = c * jnp.eye(J.shape[0], dtype=J.dtype)
        for start in range(0, J.shape[1], 2**15):
            block = J[:, start : start + 2**15]
            kernel += (block * weight[start : start + 2**15]) @ block.T
        velocity = -weight * (J.T @ jax.scipy.linalg.solve(kernel, residual, assume_a="pos"))
    else:
        root = jnp.sqrt(weight)
        metric = root[:, None] * (J.T @ J) * root + c * jnp.eye(J.shape[1], dtype=J.dtype)
        velocity = -root * jax.scipy.linalg.solve(metric, root * (J.T @ residual), assume_a="pos")
    return velocity if guess is None else guess + velocity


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
        Largest deviation of a local energy in standard deviations, for the direction only. It also weakens the force
        that removes weight from a rare region of high energy. Leave it out if the runs are stable without it.
    chunk
        Number of samples differentiated together.
    """
    t = _tangents(log_psi, params, x, local, weights, clip, chunk)
    guess = None if guess is None else ravel_pytree(guess)[0]
    return Gradient(t.unravel(_velocity(t.J, t.f, shift, guess)), t.energy, t.variance)


def adaptive_natural_gradient(
    log_psi: Callable[[Any, Any], Array],
    params: Any,
    x: Any,
    local: Array,
    moments: Moments | None = None,
    *,
    decay: tuple[float, float] = (0.95, 0.995),
    shift: float | Array = 1e-3,
    weights: Array | None = None,
    clip: float | None = None,
    chunk: int = 1024,
) -> tuple[Gradient, Moments]:
    r"""Return the natural gradient with a memory of its first and second moments, and the new memory.

    With fewer samples than parameters the metric leaves most directions undetermined. The plain
    solution $g$ updates the moments $m$ and $v$ with the factors `decay`, as in Adam. A second
    solution of the same equations starts from $m$ and makes the correction with the smallest norm
    $\sum_k\sqrt{v_k}\,(\dot\theta_k-m_k)^2$, so that parameters with large recent steps move less.
    This is the update AdamSR of Quantax (A. Chen and C. Roth, 2024).

    The other arguments are those of `natural_gradient`. Start with `moments=None`.
    """
    t = _tangents(log_psi, params, x, local, weights, clip, chunk)
    if moments is None:
        moments = Moments(jnp.zeros_like(t.flat), jnp.zeros_like(t.flat), jnp.zeros((), jnp.int32))
    g = _velocity(t.J, t.f, shift)
    a, b = decay
    new = Moments(a * moments.first + (1 - a) * g, b * moments.second + (1 - b) * g**2, moments.count + 1)
    mean, square = new.first / (1 - a**new.count), new.second / (1 - b**new.count)
    velocity = _velocity(t.J, t.f, shift, guess=mean, scale=square**0.25 + 1e-8)
    return Gradient(t.unravel(velocity), t.energy, t.variance), new


def _cast(tree: Any, real: Any) -> Any:
    """Floating-point arrays in the precision of the type `real`."""

    def cast(v):
        if jnp.issubdtype(v.dtype, jnp.floating):
            return v.astype(real)
        return v.astype(jnp.result_type(real, jnp.complex64)) if jnp.issubdtype(v.dtype, jnp.complexfloating) else v

    return jax.tree.map(cast, tree)


def _like(tree: Any, other: Any) -> Any:
    """The arrays of `tree` with the types of those of `other`."""
    return jax.tree.map(lambda v, w: v if v.dtype == w.dtype else v.astype(w.dtype), tree, other)


@partial(
    jax.jit,
    static_argnames=("sampler", "optimizer", "steps", "draws", "thin", "natural", "chunk", "single", "keep_memory"),
)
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
    single: bool = False,
    memory: Any = None,
    keep_memory: bool = False,
) -> tuple[Any, ...]:
    r"""Minimize the energy, or $E-TS$, over all arrays of `state`, in one compiled loop.

    Every step continues the chains with the current parameters, stores `draws` configurations
    per chain and applies `optimizer` to the gradient. The step sizes of the moves follow the state.
    With `natural=True` the gradient of a pure state is replaced by the direction of imaginary time,
    regularized by `shift`, so that `optax.sgd(tau)` makes steps of length `tau`. A pure state is an
    `Amplitude`, or a `Conditional` of an `Amplitude` and a pure target; its entropy is zero, and `T`
    has no effect on it. `clip` limits the local energies of an `Amplitude` as in `natural_gradient`. `chunk` samples are
    evaluated and differentiated together, which bounds the memory; for a state that is not an `Amplitude` it must
    divide the number of samples. The value recorded for a step was also used for its update; evaluate the final
    state on new samples.

    With `single=True` the samples and local energies are computed in single precision, which can halve the time on a
    GPU. The parameters and the linear system of `natural` keep the precision of `state`. Evaluate the final state in
    double precision.

    A long minimization can be divided into several calls, for example to save it or to print its progress. With
    `keep_memory=True` the memory of the optimizer, such as its momentum, is returned as well. Given as `memory` to the
    next call, the steps are the same as in one call.

    Returns
    -------
    tuple
        The final state, its chains, the `History` and, with `keep_memory`, the memory of the optimizer.
    """
    pure = isinstance(state, Amplitude)
    if clip is not None and not pure:
        raise TypeError("`clip` needs a pure state given by its amplitude.")
    if natural and not isinstance(state, Amplitude | Conditional):
        raise TypeError(
            "`natural` needs a pure state: an Amplitude, or a Conditional of an Amplitude and a pure target."
        )

    def covariance(state, x, deviation):
        """Its gradient is that of the energy, and has no noise in an eigenstate."""
        logs = observed(jax.checkpoint(lambda s, z: s.log_psi(s.params, z)), state, x, chunk)
        return 2 * jnp.mean((deviation.conj() * logs).real)

    def flatten(x):
        return jax.tree.map(lambda v: v.reshape(-1, *v.shape[2:]), x)

    def step(carry, _):
        state, chains, memory = carry
        fast, terms = _cast((state, operators), jnp.float32) if single else (state, operators)
        # The default on recent GPUs keeps only 10 bits of the factors, too few for determinants.
        with jax.default_matmul_precision("highest"):
            chains, x = sampler.run(fast, chains, draws, thin=thin)
            if single:  # some states return log-probabilities in double precision
                chains = _cast(chains, jnp.float32)
            x = flatten(x)
            if pure:
                local = observed(lambda s, z: sum(op.local(s, z) for op in terms), fast, x, chunk)
            else:
                local, gradient = energy_gradient(fast, terms, x, T, chunk)
        if single:
            x, local = _cast((x, local), double)
            gradient = None if pure else _like(gradient, state)
        value, variance = jnp.mean(local.real), jnp.var(local)
        if natural and not pure:
            metric = pure_metric(state, x, chunk)
            force, unravel = ravel_pytree(gradient)
            regular = metric + shift * jnp.trace(metric) / len(force) * jnp.eye(len(force), dtype=force.dtype)
            # The gradient of the energy is twice the overlap of the tangent vectors with H.
            gradient = unravel(jax.scipy.linalg.solve(regular, force / 2, assume_a="pos"))
        elif natural:
            g = natural_gradient(state.log_psi, state.params, x, local, shift=shift, clip=clip, chunk=chunk or 1024)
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

    double = chains.drift.dtype
    carry = state, _cast(chains, jnp.float32) if single else chains, optimizer.init(state) if memory is None else memory
    (state, final, memory), history = jax.lax.scan(step, carry, length=steps)
    result = state, _like(final, chains) if single else final, history
    return (*result, memory) if keep_memory else result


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
