"""Unified PDE dispatcher.

A registry layer over the finite-difference drivers, mirroring
:mod:`valax.pricing.mc.dispatch`. Users call one function,
:func:`pde_price_dispatch`, which looks up a **recipe** keyed on the pair
``(type(instrument), type(model))`` and runs the appropriate grid + operator +
boundary + terminal + backward-sweep sequence.

The registry is populated at import time by :mod:`valax.pricing.pde.recipes`.
"""

from __future__ import annotations

import inspect
from typing import Any, Callable

import equinox as eqx
from jaxtyping import Float
from jax import Array


class PDEResult(eqx.Module):
    """Result of a PDE pricing call.

    Attributes:
        price: The PDE estimate of the price (scalar array).

    Convenience:
        ``float(result)`` returns ``float(result.price)`` so the result
        interoperates with scalar-expecting APIs without unpacking.
    """

    price: Float[Array, ""]

    def __float__(self) -> float:  # pragma: no cover - convenience
        return float(self.price)


# Registry: (instrument_cls, model_cls) -> recipe. Populated by recipes.py.
_REGISTRY: dict[tuple[type, type], Callable[..., PDEResult]] = {}


def register(
    instrument_cls: type,
    model_cls: type,
    *,
    overwrite: bool = False,
) -> Callable[[Callable[..., PDEResult]], Callable[..., PDEResult]]:
    """Decorator: register a PDE recipe for ``(instrument_cls, model_cls)``.

    The decorated function must accept keyword arguments ``instrument``,
    ``model``, ``config`` and whatever ``market_args`` the recipe needs
    (``spot`` for the equity recipes).

    Two ``market_args`` are special: ``discount_curve`` and
    ``forward_curve``.  The unified :func:`valax.core.pricing.price`
    supplies them from the instrument's ``discount_id`` / ``forward_id``
    selectors, but **only to a recipe that names them explicitly** — a
    ``**market_args`` catch-all does not count, so a recipe that has not
    been migrated can never silently drop a projection curve.  See
    :mod:`valax.pricing.multicurve`.

    Args:
        instrument_cls: The instrument pytree class (e.g. ``AmericanOption``).
        model_cls: The model pytree class (e.g. ``BlackScholesModel``).
        overwrite: If True, replace an existing registration; otherwise raise.

    Returns:
        The decorator to apply to the recipe function.
    """
    key = (instrument_cls, model_cls)

    def decorator(recipe: Callable[..., PDEResult]) -> Callable[..., PDEResult]:
        if key in _REGISTRY and not overwrite:
            raise ValueError(
                f"A PDE recipe is already registered for "
                f"({instrument_cls.__name__}, {model_cls.__name__}). "
                f"Pass overwrite=True to replace it.",
            )
        _REGISTRY[key] = recipe
        return recipe

    return decorator


def registered_recipes() -> list[tuple[str, str]]:
    """Return a sorted list of ``(instrument_name, model_name)`` for every
    currently-registered recipe."""
    return sorted((i.__name__, m.__name__) for i, m in _REGISTRY.keys())


def _format_available() -> str:
    recipes = registered_recipes()
    if not recipes:
        return "  (no recipes registered)"
    return "\n".join(f"  ({i}, {m})" for i, m in recipes)


def accepts_dynamic_config(recipe: Callable) -> bool:
    """Whether a recipe takes a ``dynamic_config`` (a grid passed in)."""
    return "dynamic_config" in inspect.signature(recipe).parameters


def check_dynamic_config(recipe: Callable, dynamic_config: Any, what: str) -> None:
    """Refuse a dynamic config a recipe would silently ignore.

    Args:
        recipe: The recipe that would run.
        dynamic_config: The dynamic config passed, or ``None``.
        what: The pair, for the error message.

    Raises:
        ValueError: If ``dynamic_config`` is given and the recipe builds its
            own grid regardless.
    """
    if dynamic_config is not None and not accepts_dynamic_config(recipe):
        raise ValueError(
            f"The PDE recipe for {what} builds its own grid and takes no "
            f"dynamic_config (the short-rate recipes are not migrated yet; "
            f"roadmap § 5.8). Pass dynamic_config=None."
        )


# Grid builders: (instrument_cls, model_cls) -> builder returning the
# PDEDynamicConfig the recipe would build itself. Populated by recipes.py.
_GRID_BUILDERS: dict[tuple[type, type], Callable[..., Any]] = {}


def register_grid(
    instrument_cls: type,
    model_cls: type,
) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Decorator: register the grid builder of a recipe.

    The builder takes the recipe's keyword arguments (``instrument``,
    ``model``, ``config`` and its market arguments) and returns the
    :class:`~valax.pricing.pde.config.PDEDynamicConfig` the recipe builds
    when given none, so that pricing with it at the same inputs reproduces
    the price exactly.

    Args:
        instrument_cls: The instrument pytree class.
        model_cls: The model pytree class.

    Returns:
        The decorator.
    """
    def decorator(builder: Callable[..., Any]) -> Callable[..., Any]:
        _GRID_BUILDERS[(instrument_cls, model_cls)] = builder
        return builder

    return decorator


def grid_builder(instrument_cls: type, model_cls: type) -> Callable[..., Any] | None:
    """The registered grid builder of a pair, or ``None`` if it has none."""
    return _GRID_BUILDERS.get((instrument_cls, model_cls))


def pde_dynamic_config(
    instrument: Any,
    model: Any,
    config: Any,
    **market_args: Any,
) -> Any:
    """The dynamic config (grid) the pair's recipe would build at these inputs.

    Args:
        instrument: A VALAX instrument pytree.
        model: A VALAX model pytree.
        config: The recipe's static config.
        **market_args: The recipe's market arguments (e.g. ``spot``).

    Returns:
        A :class:`~valax.pricing.pde.config.PDEDynamicConfig`, or ``None``
        for a recipe that builds its own grid (nothing to freeze).
    """
    builder = grid_builder(type(instrument), type(model))
    if builder is None:
        return None
    return builder(instrument=instrument, model=model, config=config, **market_args)


def pde_price_dispatch(
    instrument: Any,
    model: Any,
    config: Any,
    dynamic_config: Any = None,
    **market_args: Any,
) -> PDEResult:
    """Price an instrument/model combination via finite differences.

    Looks up the registered recipe for ``(type(instrument), type(model))`` and
    runs it.

    Args:
        instrument: A VALAX instrument pytree.
        model: A VALAX model pytree.
        config: A :class:`~valax.pricing.pde.config.PDEConfig` (or
            ``PDEConfig2D`` for 2-D recipes).
        dynamic_config: A :class:`~valax.pricing.pde.config.PDEDynamicConfig`
            (the grid to solve on), or ``None`` to build it from the inputs.
        **market_args: Recipe-specific arguments (e.g. ``spot``).

    Returns:
        A :class:`PDEResult`.

    Raises:
        ValueError: If no recipe is registered for the instrument/model pair
            (the message lists all currently-registered combinations), or a
            ``dynamic_config`` is given to a recipe that builds its own grid.
    """
    key_types = (type(instrument), type(model))
    recipe = _REGISTRY.get(key_types)
    if recipe is None:
        raise ValueError(
            f"No PDE recipe registered for "
            f"({type(instrument).__name__}, {type(model).__name__}).\n"
            f"Available recipes:\n{_format_available()}\n"
            f"To add a new recipe, use "
            f"`from valax.pricing.pde import register` and decorate a function "
            f"taking (instrument, model, config, **market_args) and returning a "
            f"PDEResult.",
        )
    what = f"({type(instrument).__name__}, {type(model).__name__})"
    check_dynamic_config(recipe, dynamic_config, what)
    if accepts_dynamic_config(recipe):
        market_args = dict(market_args, dynamic_config=dynamic_config)
    return recipe(instrument=instrument, model=model, config=config, **market_args)
