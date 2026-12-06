"""Sensitivity modes: *how* a sensitivity function differentiates the price.

Every sensitivity function of :mod:`valax.greeks` (``market_gradient``,
``model_gradient``, ``market_risk``, ``market_greeks``, ``theta``,
``greeks()`` …) takes ``mode=``, one of three small configuration objects:

* :class:`Reverse` — reverse-mode autodiff (AAD): one backward pass for every
  input at once. The default (``mode=None``).
* :class:`Forward` — forward-mode autodiff: one Jacobian-vector product per
  input. Cheaper than reverse when the inputs are few (a spot, a vol) and
  holds no tape, so its memory does not grow with the computation.
* :class:`FiniteDifference` — bump and re-price, ``2n`` (central) or ``n + 1``
  (one-sided) prices for ``n`` inputs, with the same ``key`` and ``config``
  for every price (common random numbers for Monte Carlo).

The mode changes how the price function is differentiated, never the function
itself: every mode returns the same pytree, with the same leaf units
(``∂price/∂leaf``), so comparing two modes is a pytree subtraction. A Greek
that is wrong because the *function* is wrong (a grid that moves with the
input, a payoff kink under a pathwise second derivative) is wrong in every
mode; see ``docs/theory/greeks.md`` § 6.4.

The modes are data only. The kernels below dispatch on the **exact** type of
the mode, so a subclass of a mode is rejected rather than silently treated as
its parent.
"""

from __future__ import annotations

from typing import Any, Callable, TypeAlias

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jax.flatten_util import ravel_pytree
from jaxtyping import Float, PyTree
from jax import Array


_SCHEMES = ("central", "forward", "backward")


def _check_batch_size(owner: str, batch_size: Any) -> None:
    """Raise unless ``batch_size`` is ``None`` or a positive ``int``."""
    if batch_size is None:
        return
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError(
            f"{owner}.batch_size must be None or a positive int, got {batch_size!r}."
        )


class Reverse(eqx.Module):
    """Reverse-mode autodiff (AAD): every first-order sensitivity in one pass.

    The cost of one backward pass is a small multiple of one price, however
    many inputs the gradient covers, which is why it is the default. Second
    order (``greeks()``' gamma, vanna, volga) is reverse over reverse.
    """


class Forward(eqx.Module):
    """Forward-mode autodiff: one Jacobian-vector product per input.

    Cost grows with the number of differentiated inputs, so the market
    functions restrict a forward pass to the entries the trade declares
    (:func:`~valax.core.resolve.declared_entries`). Second order is forward
    over forward.

    Forward mode cannot run through a ``jax.custom_vjp`` function. diffrax's
    default adjoint is one, so the Monte Carlo routes built on ``diffrax``
    raise a ``TypeError`` in this mode until their adjoint can be chosen
    (roadmap § 5.8, "Sensitivity modes over ``price()``").

    Attributes:
        batch_size: How many input directions are pushed through together
            (``jax.lax.map``'s ``batch_size``). ``None`` pushes all of them
            at once under ``jax.vmap`` (the ``jax.jacfwd`` behaviour; fastest,
            most memory); ``1`` one at a time. First-order passes only.
    """

    batch_size: int | None = eqx.field(static=True, default=None)

    def __check_init__(self) -> None:
        _check_batch_size("Forward", self.batch_size)


class FiniteDifference(eqx.Module):
    r"""Bump and re-price, with the numerics held fixed across the stencil.

    Each differentiated scalar :math:`x_i` gets its own step

    .. math::

        h_i = \max(\text{rel\_step}\,|x_i|,\ \text{abs\_step}),

    and the derivative is

    .. math::

        \text{central: } \frac{V(x + h_i e_i) - V(x - h_i e_i)}{2 h_i}, \quad
        \text{forward: } \frac{V(x + h_i e_i) - V(x)}{h_i}, \quad
        \text{backward: } \frac{V(x) - V(x - h_i e_i)}{h_i}.

    Second order (``greeks()``) uses the central three-point stencil on the
    diagonal and the four-corner stencil for cross terms, and needs
    ``scheme="central"``. Round-off grows like :math:`\epsilon / h^2` there,
    so pass larger steps for second order than for first.

    Every price of the stencil uses the same ``key`` and ``config``: Monte
    Carlo bumps share their random numbers. What is *not* yet held fixed is
    anything the pricer rebuilds from the bumped input — the PDE grid moves
    with spot, vol and expiry, so a bumped PDE price differentiates the same
    moving-grid function as autodiff (roadmap § 5.8).

    For a payoff with a kink or a jump (Monte Carlo gamma, a digital's delta)
    the step is also a smoothing width: the finite difference is the pathwise
    derivative of a payoff smoothed over :math:`h`, biased by :math:`O(h^2)`
    and with variance growing as :math:`h` shrinks.

    Attributes:
        rel_step: Step relative to the input's magnitude.
        abs_step: Floor on the step (must be positive), used where the input
            is zero or small.
        scheme: ``"central"``, ``"forward"`` or ``"backward"``.
        batch_size: How many bumped prices are evaluated together
            (``jax.lax.map``'s ``batch_size``). ``1`` (default) re-prices one
            bump at a time, so memory stays that of one price; ``None``
            evaluates the whole stencil at once under ``jax.vmap``.
    """

    rel_step: float = eqx.field(static=True, default=1e-4)
    abs_step: float = eqx.field(static=True, default=1e-6)
    scheme: str = eqx.field(static=True, default="central")
    batch_size: int | None = eqx.field(static=True, default=1)

    def __check_init__(self) -> None:
        if not self.rel_step >= 0.0:
            raise ValueError(
                f"FiniteDifference.rel_step must be >= 0, got {self.rel_step!r}."
            )
        if not self.abs_step > 0.0:
            raise ValueError(
                f"FiniteDifference.abs_step must be > 0, got {self.abs_step!r}."
            )
        if self.scheme not in _SCHEMES:
            raise ValueError(
                f"FiniteDifference.scheme must be one of {_SCHEMES}, "
                f"got {self.scheme!r}."
            )
        _check_batch_size("FiniteDifference", self.batch_size)


#: Any sensitivity mode; ``mode=None`` means :class:`Reverse`.
SensitivityMode: TypeAlias = Reverse | Forward | FiniteDifference

_MODE_TYPES = (Reverse, Forward, FiniteDifference)

_FORWARD_THROUGH_CUSTOM_VJP = (
    "Forward-mode sensitivities cannot run through a jax.custom_vjp function. "
    "The Monte Carlo path generators call diffrax with its default adjoint "
    "(RecursiveCheckpointAdjoint), which is one; choosing the adjoint is part "
    "of freezing the numerics (roadmap § 5.8, 'Sensitivity modes over "
    "price()'). Use mode=Reverse() or mode=FiniteDifference(...) for this "
    "route."
)


def resolve_mode(mode: SensitivityMode | None) -> SensitivityMode:
    """Validate a ``mode=`` argument, mapping ``None`` to :class:`Reverse`.

    Args:
        mode: A sensitivity mode, or ``None``.

    Returns:
        The mode (``Reverse()`` for ``None``).

    Raises:
        TypeError: If ``mode`` is not exactly one of the mode types.
    """
    if mode is None:
        return Reverse()
    if type(mode) not in _MODE_TYPES:
        raise TypeError(
            f"mode must be Reverse(), Forward(...) or FiniteDifference(...), "
            f"got {type(mode).__name__}."
        )
    return mode


# ── Shared machinery ─────────────────────────────────────────────────


def _map(fn: Callable, xs: Array, batch_size: int | None) -> Array:
    """``fn`` over the rows of ``xs``: all at once, or ``batch_size`` at a time."""
    if batch_size is None:
        return jax.vmap(fn)(xs)
    return jax.lax.map(fn, xs, batch_size=batch_size)


def _steps(mode: FiniteDifference, x: Float[Array, " n"]) -> Float[Array, " n"]:
    """Per-element finite-difference steps ``max(rel·|x|, abs)``."""
    return jnp.maximum(mode.rel_step * jnp.abs(x), mode.abs_step)


def _reraise_forward(err: TypeError) -> None:
    """Re-raise a forward-through-custom_vjp error with the VALAX reason."""
    if "custom_vjp" in str(err):
        raise TypeError(_FORWARD_THROUGH_CUSTOM_VJP) from err
    raise err


def _flat_gradient(
    mode: SensitivityMode, g: Callable, x: Float[Array, " n"]
) -> tuple[Float[Array, ""], Float[Array, " n"]]:
    """Value and gradient of a scalar function of a flat vector."""
    kind = type(mode)
    if kind is Reverse:
        return jax.value_and_grad(g)(x)
    if kind is Forward:
        basis = jnp.eye(x.size, dtype=x.dtype)
        try:
            grad = _map(lambda v: jax.jvp(g, (x,), (v,))[1], basis, mode.batch_size)
        except TypeError as err:
            _reraise_forward(err)
        return g(x), grad
    if kind is FiniteDifference:
        h = _steps(mode, x)
        bumps = jnp.diag(h)
        base = g(x)
        if mode.scheme == "central":
            up = _map(g, x + bumps, mode.batch_size)
            down = _map(g, x - bumps, mode.batch_size)
            return base, (up - down) / (2.0 * h)
        if mode.scheme == "forward":
            return base, (_map(g, x + bumps, mode.batch_size) - base) / h
        return base, (base - _map(g, x - bumps, mode.batch_size)) / h
    raise TypeError(f"Unknown sensitivity mode {kind.__name__}.")


# ── Kernels ──────────────────────────────────────────────────────────


def value_and_gradient(
    mode: SensitivityMode | None,
    f: Callable[[PyTree], Float[Array, ""]],
    tree: PyTree,
    filter_spec: PyTree | None = None,
) -> tuple[Float[Array, ""], PyTree]:
    """Value and gradient of a scalar function of a pytree, in any mode.

    The gradient has the structure ``eqx.filter_grad`` returns: every
    inexact-array leaf of ``tree`` carries ``∂f/∂leaf``; every other leaf
    (integers, booleans, non-arrays) is ``None``.

    ``filter_spec`` is a cost hint for the modes whose cost grows with the
    number of inputs: a boolean pytree shaped like ``tree`` marking the leaves
    that may carry a sensitivity. :class:`Forward` and
    :class:`FiniteDifference` differentiate only those and return zeros for
    the other inexact leaves; :class:`Reverse` differentiates every leaf at no
    extra cost and ignores it. Pass it only for leaves known to carry no
    sensitivity (as :func:`~valax.core.resolve.declared_entries` guarantees
    for a ``price()`` route).

    Args:
        mode: The sensitivity mode (``None``: :class:`Reverse`).
        f: A pure scalar function of ``tree``.
        tree: The point to differentiate at.
        filter_spec: Optional boolean pytree restricting the differentiated
            leaves (see above).

    Returns:
        ``(f(tree), gradient pytree)``.

    Raises:
        TypeError: For an unknown mode, or :class:`Forward` through a
            ``jax.custom_vjp`` function (diffrax's default adjoint).
    """
    mode = resolve_mode(mode)
    if type(mode) is Reverse:
        return eqx.filter_value_and_grad(f)(tree)

    inexact = jax.tree.map(eqx.is_inexact_array, tree)
    if filter_spec is None:
        spec = inexact
    else:
        spec = jax.tree.map(lambda a, b: bool(a) and bool(b), inexact, filter_spec)
    diff, static = eqx.partition(tree, spec)
    flat, unravel = ravel_pytree(diff)

    if flat.size == 0:
        value = f(tree)
        grad_diff = diff
    else:
        def g(x: Float[Array, " n"]) -> Float[Array, ""]:
            return f(eqx.combine(unravel(x), static))

        value, grad_flat = _flat_gradient(mode, g, flat)
        grad_diff = unravel(grad_flat)

    def assemble(grad_leaf: Any, leaf: Any, is_inexact: Any) -> Any:
        if not is_inexact:
            return None
        return jnp.zeros_like(leaf) if grad_leaf is None else grad_leaf

    grad = jax.tree.map(
        assemble, grad_diff, tree, inexact, is_leaf=lambda v: v is None
    )
    return value, grad


def gradient(
    mode: SensitivityMode | None,
    f: Callable[[PyTree], Float[Array, ""]],
    tree: PyTree,
    filter_spec: PyTree | None = None,
) -> PyTree:
    """Gradient of a scalar function of a pytree, in any mode.

    :class:`Reverse` is exactly ``eqx.filter_grad(f)(tree)``; the other modes
    follow :func:`value_and_gradient`.

    Args:
        mode: The sensitivity mode (``None``: :class:`Reverse`).
        f: A pure scalar function of ``tree``.
        tree: The point to differentiate at.
        filter_spec: Optional boolean pytree restricting the differentiated
            leaves (ignored by :class:`Reverse`).

    Returns:
        The gradient pytree (``eqx.filter_grad`` structure).
    """
    mode = resolve_mode(mode)
    if type(mode) is Reverse:
        return eqx.filter_grad(f)(tree)
    return value_and_gradient(mode, f, tree, filter_spec)[1]


def hessian(
    mode: SensitivityMode | None,
    g: Callable[[Float[Array, " n"]], Float[Array, ""]],
    x: Float[Array, " n"],
) -> Float[Array, "n n"]:
    """Second derivatives of a scalar function of a flat vector.

    :class:`Reverse` is reverse over reverse, :class:`Forward` forward over
    forward, :class:`FiniteDifference` the central stencils (three points on
    the diagonal, four corners off it).

    Args:
        mode: The sensitivity mode (``None``: :class:`Reverse`).
        g: A pure scalar function of ``x``.
        x: The point, a 1-D array of a few inputs.

    Returns:
        The symmetric Hessian matrix.

    Raises:
        ValueError: For a :class:`FiniteDifference` whose scheme is not
            ``"central"``.
        TypeError: For an unknown mode, or :class:`Forward` through a
            ``jax.custom_vjp`` function.
    """
    mode = resolve_mode(mode)
    kind = type(mode)
    if kind is Reverse:
        return jax.jacrev(jax.jacrev(g))(x)
    if kind is Forward:
        try:
            return jax.jacfwd(jax.jacfwd(g))(x)
        except TypeError as err:
            _reraise_forward(err)
    if mode.scheme != "central":
        raise ValueError(
            "Second-order finite differences use central stencils; pass "
            f"FiniteDifference(scheme='central'), got scheme={mode.scheme!r}."
        )
    n = x.size
    h = _steps(mode, x)
    # Stencil offsets in units of h: (i, i) gets ±1 on i; (i, j) the four corners.
    pairs = [(i, j) for i in range(n) for j in range(i, n)]
    offsets = []
    for i, j in pairs:
        if i == j:
            for s in (1.0, -1.0):
                e = np.zeros(n)
                e[i] = s
                offsets.append(e)
        else:
            for si, sj in ((1.0, 1.0), (1.0, -1.0), (-1.0, 1.0), (-1.0, -1.0)):
                e = np.zeros(n)
                e[i], e[j] = si, sj
                offsets.append(e)
    points = x + jnp.asarray(np.stack(offsets), dtype=x.dtype) * h
    values = _map(g, points, mode.batch_size)
    base = g(x)

    hess = jnp.zeros((n, n), dtype=values.dtype)
    k = 0
    for i, j in pairs:
        if i == j:
            entry = (values[k] - 2.0 * base + values[k + 1]) / h[i] ** 2
            k += 2
        else:
            pp, pm, mp, mm = values[k:k + 4]
            entry = (pp - pm - mp + mm) / (4.0 * h[i] * h[j])
            k += 4
        hess = hess.at[i, j].set(entry).at[j, i].set(entry)
    return hess
