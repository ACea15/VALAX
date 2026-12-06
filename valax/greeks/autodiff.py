"""Generic autodiff Greek computation for any pricing function.

Usage:
    from valax.greeks import greeks

    # Get all first-order Greeks at once
    result = greeks(black_scholes_price, option, spot, vol, rate, dividend)
    # result["price"], result["delta"], result["vega"], result["rho"], ...

    # Get a single Greek by name
    delta = greek(black_scholes_price, "delta", option, spot, vol, rate, dividend)
"""

from typing import Any, Callable

import equinox as eqx
import jax
import jax.numpy as jnp
from jaxtyping import Float
from jax import Array

from valax.greeks.modes import Reverse, SensitivityMode, gradient, hessian, resolve_mode


# Maps Greek names to (argnums for first derivative, argnums for second derivative)
# argnums are relative to the market args (spot=0, vol=1, rate=2, dividend=3)
# after the instrument argument which is always arg 0 in the pricing function.
_GREEKS = {
    # First order
    "delta": (1,),
    "vega": (2,),
    "rho": (3,),
    "dividend_rho": (4,),
    # Second order
    "gamma": (1, 1),
    "vanna": (1, 2),
    "volga": (2, 2),
}


def _as_inexact(x: Any) -> Float[Array, "..."]:
    """``x`` as a floating-point array (so every mode differentiates it)."""
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.inexact):
        return x
    return x.astype(jnp.result_type(float))


def _with(args: tuple, values: dict[int, Any]) -> tuple:
    """``args`` with the positions in ``values`` replaced."""
    return tuple(values.get(i, a) for i, a in enumerate(args))


def greek(
    pricing_fn: Callable,
    name: str,
    instrument: eqx.Module,
    *market_args: Float[Array, ""],
    mode: SensitivityMode | None = None,
) -> Float[Array, ""]:
    """Compute a single named Greek, by autodiff or finite differences.

    Args:
        pricing_fn: Pure pricing function with signature
            (instrument, spot, vol, rate, dividend) -> price.
        name: Greek name — one of: delta, vega, rho, dividend_rho,
            gamma, vanna, volga, theta.
        instrument: The instrument pytree (not differentiated).
        *market_args: Market inputs (spot, vol, rate, dividend, ...).
        mode: How to differentiate (:mod:`valax.greeks.modes`). ``None`` is
            ``Reverse()`` (second order reverse over reverse), except theta,
            which ``None`` takes by a one-day bump of expiry.

    Returns:
        The Greek value.
    """
    if name == "theta":
        if mode is None:
            return _theta(pricing_fn, instrument, *market_args)
        return _theta_mode(resolve_mode(mode), pricing_fn, instrument, *market_args)

    argnums = _GREEKS[name]

    # Shift argnums: pricing_fn's arg 0 is instrument; market args start at 1.
    # But we wrap to close over the instrument, so argnums index into market_args.
    fn = lambda *args: pricing_fn(instrument, *args)

    mode = resolve_mode(mode)
    if type(mode) is not Reverse:
        idx = sorted({a - 1 for a in argnums})
        x = jnp.stack([_as_inexact(market_args[i]) for i in idx])

        def g(v: Float[Array, " k"]) -> Float[Array, ""]:
            return fn(*_with(market_args, {i: v[k] for k, i in enumerate(idx)}))

        if len(argnums) == 1:
            return gradient(mode, g, x)[0]
        return hessian(mode, g, x)[0, -1]

    if len(argnums) == 1:
        return jax.grad(fn, argnums=argnums[0] - 1)(*market_args)
    else:
        a, b = argnums
        return jax.grad(jax.grad(fn, argnums=a - 1), argnums=b - 1)(*market_args)


def _theta(
    pricing_fn: Callable,
    instrument: eqx.Module,
    *market_args: Float[Array, ""],
    dt: float = 1.0 / 365.0,
) -> Float[Array, ""]:
    """Theta via finite difference on expiry.

    Autodiff w.r.t. time requires differentiating through the instrument's
    expiry field. We bump expiry by -dt and compute the price change.
    """
    price_now = pricing_fn(instrument, *market_args)

    # Bump expiry down by dt
    bumped = eqx.tree_at(lambda t: t.expiry, instrument, instrument.expiry - dt)
    price_bumped = pricing_fn(bumped, *market_args)

    return (price_bumped - price_now) / dt


def _theta_mode(
    mode: SensitivityMode,
    pricing_fn: Callable,
    instrument: eqx.Module,
    *market_args: Float[Array, ""],
) -> Float[Array, ""]:
    """Theta as ``-∂V/∂expiry`` taken in ``mode``."""
    def fn(t: Float[Array, ""]) -> Float[Array, ""]:
        return pricing_fn(eqx.tree_at(lambda i: i.expiry, instrument, t), *market_args)

    return -gradient(mode, fn, _as_inexact(instrument.expiry))


def greeks(
    pricing_fn: Callable,
    instrument: eqx.Module,
    *market_args: Float[Array, ""],
    mode: SensitivityMode | None = None,
) -> dict[str, Float[Array, ""]]:
    """Compute price and all standard Greeks at once.

    Args:
        pricing_fn: Pure pricing function with signature
            (instrument, spot, vol, rate, dividend) -> price.
        instrument: The instrument pytree.
        *market_args: Market inputs (spot, vol, rate, dividend, ...).
        mode: How to differentiate (:mod:`valax.greeks.modes`). ``None`` is
            ``Reverse()`` — one backward pass for the first order, reverse
            over reverse for gamma / vanna / volga — except theta, which
            ``None`` takes by a one-day bump of expiry and an explicit mode
            takes as ``-∂V/∂expiry`` in that mode. ``FiniteDifference``
            second order needs ``scheme="central"``.

    Returns:
        Dict with keys: price, delta, gamma, vega, volga, vanna,
        rho, dividend_rho, theta.
    """
    fn = lambda *args: pricing_fn(instrument, *args)
    price = fn(*market_args)
    resolved = resolve_mode(mode)

    if type(resolved) is Reverse:
        # First-order Greeks — one backward pass for all
        first_order_grad = jax.grad(fn, argnums=(0, 1, 2, 3))
        delta, vega, rho, dividend_rho = first_order_grad(*market_args)

        # Second-order Greeks
        gamma = jax.grad(jax.grad(fn, argnums=0), argnums=0)(*market_args)
        vanna = jax.grad(jax.grad(fn, argnums=0), argnums=1)(*market_args)
        volga = jax.grad(jax.grad(fn, argnums=1), argnums=1)(*market_args)
    else:
        x = jnp.stack([_as_inexact(a) for a in market_args[:4]])

        def first(v: Float[Array, " 4"]) -> Float[Array, ""]:
            return fn(*_with(market_args, {i: v[i] for i in range(4)}))

        def second(v: Float[Array, " 2"]) -> Float[Array, ""]:
            return fn(*_with(market_args, {0: v[0], 1: v[1]}))

        delta, vega, rho, dividend_rho = gradient(resolved, first, x)
        h = hessian(resolved, second, x[:2])
        gamma, vanna, volga = h[0, 0], h[0, 1], h[1, 1]

    # Theta: a one-day bump by default, -dV/dT in the mode when one is given.
    if mode is None:
        theta = _theta(pricing_fn, instrument, *market_args)
    else:
        theta = _theta_mode(resolved, pricing_fn, instrument, *market_args)

    return {
        "price": price,
        "delta": delta,
        "gamma": gamma,
        "vega": vega,
        "volga": volga,
        "vanna": vanna,
        "rho": rho,
        "dividend_rho": dividend_rho,
        "theta": theta,
    }
