"""Configuration objects for the PDE pricing subsystem.

The configs are :class:`equinox.Module` pytrees with grid sizes, scheme
selection, and exercise style stored as ``static`` fields so they specialise
the compiled graph (mirroring ``MCConfig`` / ``BinomialConfig``).

:class:`PDEConfig` keeps its original three fields (``n_spot``, ``n_time``,
``spot_range``) first and defaulted identically, so every existing call site
and test remains valid; ``scheme``, ``exercise`` and ``rannacher_steps`` are
additive with backward-compatible defaults.
"""

import enum

import equinox as eqx

from valax.pricing.pde.grids import Grid1D, Grid2D


class Scheme(enum.Enum):
    """Time-stepping / operator-splitting scheme.

    Attributes:
        IMPLICIT: Fully-implicit backward Euler (theta = 1).
        CRANK_NICOLSON: Theta = 1/2, second-order in time.
        DOUGLAS: 2-D ADI, first-order in the mixed term (PR-2).
        CRAIG_SNEYD: 2-D ADI, second-order in the mixed term (PR-2).
        HV: 2-D ADI, Hundsdorfer-Verwer (PR-2).
    """

    IMPLICIT = "implicit"
    CRANK_NICOLSON = "cn"
    DOUGLAS = "douglas"
    CRAIG_SNEYD = "craig_sneyd"
    HV = "hv"

    def is_adi(self) -> bool:
        """Whether this is a 2-D operator-splitting (ADI) scheme.

        ADI schemes (:attr:`DOUGLAS`, :attr:`CRAIG_SNEYD`, :attr:`HV`) split a
        multi-dimensional operator across axes and are only meaningful in the
        2-D stepper; the 1-D theta-scheme solver rejects them. The 1-D schemes
        (:attr:`IMPLICIT`, :attr:`CRANK_NICOLSON`) return ``False``.

        Returns:
            ``True`` for the ADI schemes, ``False`` for the 1-D theta schemes.
        """
        return self in (Scheme.DOUGLAS, Scheme.CRAIG_SNEYD, Scheme.HV)


class Exercise(enum.Enum):
    """Exercise style applied during the backward sweep.

    Attributes:
        EUROPEAN: No early exercise.
        AMERICAN: Continuous free boundary via the penalty method.
        BERMUDAN: Discrete exercise dates via explicit projection.
    """

    EUROPEAN = "european"
    AMERICAN = "american"
    BERMUDAN = "bermudan"


class PDEConfig(eqx.Module):
    """Finite-difference grid configuration for 1-D solvers.

    Attributes:
        n_spot: Number of interior spatial grid points.
        n_time: Number of backward time steps.
        spot_range: Grid half-width in units of ``vol * sqrt(T)`` around
            ``ln(spot)``.
        scheme: Time-stepping scheme (default Crank-Nicolson).
        exercise: Exercise style (default European).
        rannacher_steps: Number of fully-implicit start-up steps used to damp
            oscillations from non-smooth terminal data (0 = disabled).
        penalty_rho: Penalty coefficient for the American penalty method.
        penalty_iters: Fixed penalty iterations per time step (kept static so
            the whole solve remains differentiable).
        smooth_payoff: Replace the pointwise positive part of kinked payoffs
            and exercise projections by its exact cell average
            (:mod:`~valax.pricing.pde.payoff_smoothing`), making the discrete
            price :math:`C^1` in the model inputs at an :math:`O(h^2)` bias.
            ``False`` restores pointwise sampling bit-for-bit. Applied by the
            short-rate recipes (Hull-White, Cheyette); the equity recipes
            ignore it.
    """

    n_spot: int = eqx.field(static=True, default=200)
    n_time: int = eqx.field(static=True, default=200)
    spot_range: float = eqx.field(static=True, default=4.0)
    scheme: Scheme = eqx.field(static=True, default=Scheme.CRANK_NICOLSON)
    exercise: Exercise = eqx.field(static=True, default=Exercise.EUROPEAN)
    rannacher_steps: int = eqx.field(static=True, default=0)
    penalty_rho: float = eqx.field(static=True, default=1.0e6)
    penalty_iters: int = eqx.field(static=True, default=5)
    smooth_payoff: bool = eqx.field(static=True, default=True)


class PDEConfig2D(eqx.Module):
    """Finite-difference grid configuration for 2-D (ADI) solvers.

    Reserved for the PR-2 stochastic-volatility / two-asset solvers; defined
    here so the public config surface is stable from PR-1.

    Attributes:
        n_x: Interior grid points along the first axis (e.g. log-spot).
        n_y: Interior grid points along the second axis (e.g. variance).
        n_time: Number of backward time steps.
        x_range: Half-width of the first axis in std-dev units.
        y_max: Upper bound of the second axis (e.g. maximum variance).
        y_scale: ``sinh`` concentration scale for the second axis around its
            centre (e.g. the initial variance ``v0``); smaller = tighter.
        scheme: ADI scheme (default Craig-Sneyd).
        exercise: Exercise style (default European).
        theta: Implicitness parameter for the per-axis solves.
        rannacher_steps: Fully-implicit start-up steps.
        smooth_payoff: Smooth kinked payoffs and exercise projections over
            each node's cell with the bias-neutral :math:`C^1` kernel of
            :mod:`~valax.pricing.pde.payoff_smoothing`. This makes the discrete
            price :math:`C^1` in the model inputs at the accuracy of pointwise
            sampling. ``False`` restores pointwise sampling bit-for-bit.
            Applied by the short-rate recipes (G2++, Cheyette 2F and
            exact-``y``); the Heston recipes ignore it.
    """

    n_x: int = eqx.field(static=True, default=128)
    n_y: int = eqx.field(static=True, default=64)
    n_time: int = eqx.field(static=True, default=200)
    x_range: float = eqx.field(static=True, default=4.0)
    y_max: float = eqx.field(static=True, default=1.0)
    y_scale: float = eqx.field(static=True, default=0.1)
    scheme: Scheme = eqx.field(static=True, default=Scheme.CRAIG_SNEYD)
    exercise: Exercise = eqx.field(static=True, default=Exercise.EUROPEAN)
    theta: float = eqx.field(static=True, default=0.5)
    rannacher_steps: int = eqx.field(static=True, default=2)
    smooth_payoff: bool = eqx.field(static=True, default=True)


class PDEDynamicConfig(eqx.Module):
    """The dynamic numerical state of a PDE price: the grid it is solved on.

    :class:`PDEConfig` holds the *static* settings (sizes, scheme), which
    specialise the compiled graph and are compared and hashed. A grid is an
    array, so it cannot live there; it travels separately, as a traced,
    never-differentiated input — ``price(..., dynamic_config=...)``. Pass one
    to hold the grid fixed across bumped re-prices (finite differences,
    ladders), or to price on a tailored grid (a node on the strike, nodes
    clustered near a barrier). Build the grid a route would build itself with
    :func:`~valax.core.pricing.build_dynamic_config`; at the inputs it was
    built at, pricing with it reproduces the price without it exactly.

    Attributes:
        grid: The grid the recipe solves on — a
            :class:`~valax.pricing.pde.grids.Grid1D` (log-spot for the
            equity recipes, linear between the barrier and the far edge for
            barriers, the centred state for Hull-White and one-factor
            Cheyette) or a :class:`~valax.pricing.pde.grids.Grid2D`
            (log-spot × variance for Heston, the two centred factors for
            G2++ and two-factor Cheyette, state × accumulator for
            exact-``y`` Cheyette). A short-rate grid must contain the
            origin, where the price is read off. ``None``: built from the
            inputs.
        vanilla_grid: The grid of a knock-in barrier's vanilla leg (priced
            by in/out parity as vanilla minus knock-out). ``None``: built
            from the inputs.
    """

    grid: Grid1D | Grid2D | None = None
    vanilla_grid: Grid1D | None = None


def given_grid(
    dynamic_config: PDEDynamicConfig | None, field: str = "grid"
) -> Grid1D | Grid2D | None:
    """The grid passed in ``dynamic_config.<field>``, or ``None``.

    Args:
        dynamic_config: The recipe's dynamic config, or ``None``.
        field: Which grid (``"grid"`` or ``"vanilla_grid"``).

    Returns:
        The grid to solve on, or ``None`` to build it from the inputs.
    """
    if dynamic_config is None:
        return None
    return getattr(dynamic_config, field)
