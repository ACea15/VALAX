r"""G2++ two-factor Gaussian short-rate finite-difference pricing.

Prices the headline **decorrelation-sensitive exotic** — the Bermudan swaption
— by solving the G2++ backward PDE on the existing 2-D ADI substrate that was
built for Heston. This is the fourth independent numerical route to the model,
joining the analytic Gauss-Hermite swaption formula
(:func:`~valax.pricing.analytic.g2pp_swaptions.g2pp_swaption_price`), the exact
Monte-Carlo engine (:mod:`valax.pricing.mc.g2pp_paths`) and the calibration
layer — and it is the only one that prices Bermudan exercise natively, because
the exercise decision is a pointwise projection on the value function.

State variables
---------------
The solver works in the two **centred** Gaussian factors ``x`` and ``y`` of the
decomposition :math:`r(t) = x(t) + y(t) + \varphi(t)` (see
:func:`~valax.models.g2pp.g2pp_phi`), where

.. math::

    dx = -a\,x\,dt + \sigma\,dW_1, \quad
    dy = -b\,y\,dt + \eta\,dW_2, \quad
    dW_1\,dW_2 = \rho\,dt , \quad x(0) = y(0) = 0 .

A claim value :math:`V(t, x, y)`, :math:`\tau = T - t`, then marches

.. math::

    V_\tau = \tfrac{1}{2}\sigma^2 V_{xx} + \tfrac{1}{2}\eta^2 V_{yy}
        + \rho\sigma\eta\, V_{xy} - a x\,V_x - b y\,V_y
        - \bigl(x + y + \varphi(t)\bigr) V

back from the terminal condition. As in the Hull-White 1-D recipe, the centred
factors make the drift/diffusion coefficients time-independent and anchor the
state at the origin, so the price is always read off at ``(x, y) = (0, 0)``.

The cross term ``rho sigma eta V_xy``
-------------------------------------
The cross derivative — the crux of two-factor decorrelation — is handled by the
existing ADI substrate exactly as Heston's ``rho xi v V_xv`` is: it enters as a
constant ``mixed`` coefficient into
:func:`~valax.pricing.pde.coefficients.g2pp_operator_2d`, is stored as the
explicit-only mixed operator ``A0``, and is zeroed on the four domain edges
(in't Hout & Foulon). The Craig-Sneyd / Hundsdorfer-Verwer correctors recover
second-order accuracy in it.

The exact-fit shift ``phi(t)``
------------------------------
:math:`\varphi(t)` is deterministic and spatially uniform, so a discount
``-varphi(t) V`` commutes with the spatial operator. Writing ``V = D(t) W`` with
:math:`D'/D = \varphi` **factors it out**: ``W`` solves the same PDE with the
state-only discount ``x + y`` (a *time-independent* operator, built once), and
the deterministic part re-enters as a per-step scalar discount
:math:`\exp(-\int_{t_k}^{t_{k+1}} \varphi\,ds)` applied along the backward
sweep. The step integral is evaluated **exactly** — the market-forward part
telescopes into a discount-factor ratio and the convexity/cross parts have
closed-form antiderivatives — which is what preserves the model's exact fit to
the initial curve (the same discipline as Hull-White's ``hw_alpha_average``; a
midpoint sample would inject a curved-forward bias). The per-step factor and the
Bermudan exercise projection both plug into the stepper's ``event_fn`` seam.

Piecewise-constant volatility
-----------------------------
With bucketed :math:`\sigma(t)` and :math:`\eta(t) = r(t)\sigma(t)` the
diffusion block varies in time: each backward step uses the exact step averages
of :math:`\sigma^2, \eta^2, \rho\sigma\eta`
(:func:`~valax.pricing.pde.coefficients.g2pp_operator_rows`, assembled inside the
ADI loop), and the per-step :math:`\varphi` discount differences the closed-form
:math:`\int_0^t\varphi = -\ln P^M(0,t) + \tfrac12 V(0,t)`. A one-bucket model
takes the original constant-operator path.

Boundaries
----------
Neither factor axis has a closed-form far-field value once the instrument
carries optionality, so both impose zero curvature via
:func:`~valax.pricing.pde.boundary.apply_linearity_bc_2d` (the 2-D analogue of
the Hull-White edge treatment). The domain is sized from the factors' terminal
covariance (:func:`~valax.models.g2pp.g2pp_factor_covariance`), detached from
autodiff; the factors are zero-mean so the grid is centred at the origin. A
fixed grid can be passed in as ``dynamic_config.grid``.

Multi-curve
-----------
Every recipe here accepts the optional ``discount_curve`` / ``forward_curve``
market arguments described in :mod:`valax.pricing.pde.hull_white`: G2++ is
likewise an exact-fit model, so the discount curve is honoured by re-fitting
:math:`\\varphi` to it and the projection curve by the frozen tenor-basis
overlay of :mod:`valax.pricing.multicurve`. Both default to ``None``, leaving
single-curve prices untouched bit-for-bit. The CMS-spread recipe rebuilds its
par swap rates from the model's own bond strip and therefore **rejects** a
distinct projection curve rather than ignoring it.

Registered recipes
------------------
================================  ==================================
Instrument                        Oracle used to validate it
================================  ==================================
``FixedRateBond``                 analytic curve price (no optionality)
``Swaption``                      analytic ``g2pp_swaption_price``
``BermudanSwaption``              co-terminal European bounds, QuantLib FD
================================  ==================================

The option-free bond is not a product of interest here — it is the *calibration*
of the scheme: if the PDE cannot reprice a plain coupon bond off its own input
curve, nothing built on top of it can be believed.

References:
    Brigo & Mercurio (2006), *Interest Rate Models*, ch. 4 (§4.2).
    K. J. in't Hout and S. Foulon, "ADI finite difference schemes for option
    pricing in the Heston model with correlation" (2010).
"""

from typing import Callable, Optional

import jax
import jax.numpy as jnp
from jax import Array
from jaxtyping import Float, Int

from valax.dates.accrual import (
    bond_accrued_interest_at_dates,
    fixed_coupon_amounts,
)
from valax.dates.daycounts import year_fraction
from valax.instruments.bonds import CallableBond, FixedRateBond, PuttableBond
from valax.instruments.rates import (
    BermudanSwaption,
    Cap,
    Caplet,
    CMSSpreadSwap,
    Swaption,
)
from valax.models.g2pp import (
    G2PPModel,
    g2pp_B,
    g2pp_bond_price,
    g2pp_factor_covariance,
    g2pp_market_df,
    g2pp_phi_integral,
)
from valax.models.short_rate import is_constant
from valax.pricing.pde.boundary import Boundary2D, apply_linearity_bc_2d
from valax.pricing.pde.coefficients import g2pp_operator_2d, g2pp_operator_rows
from valax.pricing.pde.config import PDEConfig2D, PDEDynamicConfig, given_grid
from valax.pricing.pde.dispatch import PDEResult, register, register_grid
from valax.pricing.pde.grids import (
    Grid2D,
    centred_state_grid,
    check_state_grid,
    read_off_2d,
)
from valax.pricing.multicurve import (
    model_swap_leg_basis,
    model_tenor_basis,
    require_single_curve,
    with_discount_curve,
)
from valax.pricing.pde.payoff_smoothing import positive_part
from valax.pricing.pde.rates_payoffs import (
    bermudan_terminal_and_event,
    caplet_fixing_values,
    caplet_values_by_level,
    cms_spread_values_by_level,
    coupon_values_by_level,
    exercisable_terminal_and_event,
    exercise_obstacle_by_level,
    short_rate_horizon,
    snap_to_levels,
    swap_tail_values,
)
from valax.pricing.pde.schemes2d import solve_backward_2d

# Minimum fully-implicit (Rannacher) start-up steps. Every instrument here has a
# kinked terminal payoff (swaptions) or a projection that reintroduces a kink
# (Bermudan), both of which excite Craig-Sneyd oscillations.
_MIN_RANNACHER = 2

# An event returns a modified field given (forward level, field).
_Event = Callable[[Int[Array, ""], Float[Array, "n_x n_y"]], Float[Array, "n_x n_y"]]


# ─────────────────────────────────────────────────────────────────────
# Schedule helpers (local copies of the Hull-White recipe's, kept private
# so the two short-rate PDE modules stay independent).
# ─────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────
# Grid-node valuation via the G2++ affine bond price
# ─────────────────────────────────────────────────────────────────────


def _g2pp_coupon_bond_values(
    model: G2PPModel,
    grid: Grid2D,
    t: Float[Array, ""],
    payment_times: Float[Array, " n_cf"],
    cashflows: Float[Array, " n_cf"],
) -> Float[Array, "n_x n_y"]:
    r"""Value at ``t`` of :math:`\sum_i c_i P(t, T_i)` at every ``(x, y)`` node.

    Uses G2++'s affine structure
    :math:`P(t, T \mid x, y) = A(t, T)\,e^{-B_a x - B_b y}`, so the whole
    node :math:`\times` cashflow tensor is one broadcast product rather than a
    per-node solve. ``A`` is recovered by evaluating the validated analytic bond
    price at ``x = y = 0`` (one implementation of the coefficient in the
    codebase); ``B_a``, ``B_b`` are the two mean-reversion decay factors.

    Args:
        model: G2++ model.
        grid: The ``(x, y)`` factor grid.
        t: Valuation time in year fractions.
        payment_times: Cashflow times in year fractions.
        cashflows: Cashflow amounts.

    Returns:
        The portfolio value at each grid node, shape ``(n_x, n_y)``.
    """
    a = model.mean_reversion_x
    b = model.mean_reversion_y
    zero = jnp.zeros(())

    A = g2pp_bond_price(model, zero, zero, t, payment_times)  # (n_cf,)
    B_a = g2pp_B(a, payment_times - t)                        # (n_cf,)
    B_b = g2pp_B(b, payment_times - t)                        # (n_cf,)

    x = grid.x.nodes[:, jnp.newaxis, jnp.newaxis]  # (n_x, 1, 1)
    y = grid.y.nodes[jnp.newaxis, :, jnp.newaxis]  # (1, n_y, 1)
    discounts = A * jnp.exp(-B_a * x - B_b * y)     # (n_x, n_y, n_cf)
    return discounts @ cashflows


def _g2pp_discount_grid(
    model: G2PPModel,
    grid: Grid2D,
    t: Float[Array, ""],
    payment_time: Float[Array, ""],
) -> Float[Array, "n_x n_y"]:
    """Discount factor :math:`P(t, T \\mid x, y)` at every grid node.

    Args:
        model: G2++ model.
        grid: The ``(x, y)`` factor grid.
        t: Valuation time in year fractions.
        payment_time: Bond maturity in year fractions.

    Returns:
        The discount factor at each grid node, shape ``(n_x, n_y)``.
    """
    a = model.mean_reversion_x
    b = model.mean_reversion_y
    zero = jnp.zeros(())

    A = g2pp_bond_price(model, zero, zero, t, payment_time)
    B_a = g2pp_B(a, payment_time - t)
    B_b = g2pp_B(b, payment_time - t)
    x = grid.x.nodes[:, jnp.newaxis]
    y = grid.y.nodes[jnp.newaxis, :]
    return A * jnp.exp(-B_a * x - B_b * y)


def _swap_tail_values(
    model: G2PPModel,
    grid: Grid2D,
    exercise_date: Int[Array, ""],
    payment_dates: Int[Array, " n_cf"],
    strike: Float[Array, ""],
    notional: Float[Array, ""],
    day_count: str,
    is_payer: bool,
    basis: Float[Array, " n_cf"] | None = None,
) -> Float[Array, "n_x n_y"]:
    r"""Value of the underlying swap at ``exercise_date``, at every grid node.

    On unit notional a fixed-for-float swap entered at :math:`T_0` is worth
    :math:`1 - \sum_i c_i P(T_0, T_i)` to the payer, with :math:`c_i = K\tau_i`
    and the principal folded into the final flow — the standard replication of
    the floating leg. The receiver's value is the negative of that. Computed
    analytically from the affine bond price, so exercise decisions carry no
    discretisation error.

    Args:
        model: G2++ model.
        grid: The ``(x, y)`` factor grid.
        exercise_date: Swap start / option exercise date as an integer ordinal.
        payment_dates: Fixed-leg payment dates as integer ordinals.
        strike: Fixed rate.
        notional: Notional principal.
        day_count: Day-count convention.
        is_payer: ``True`` for a payer swap, ``False`` for a receiver.
        basis: Per-period frozen tenor basis when the floating leg projects
            off a curve distinct from the discount curve, else ``None``
            (see :func:`~valax.pricing.multicurve.swap_leg_basis`).

    Returns:
        The swap value at each grid node, shape ``(n_x, n_y)``.
    """
    reference_date = model.initial_curve.reference_date

    def bond_portfolio(t, payment_times, cashflows):
        return _g2pp_coupon_bond_values(model, grid, t, payment_times, cashflows)

    return swap_tail_values(
        bond_portfolio,
        reference_date,
        exercise_date,
        payment_dates,
        strike,
        notional,
        day_count,
        is_payer,
        basis,
    )


# ─────────────────────────────────────────────────────────────────────
# Exact per-step phi(t) discount (the exact-fit discipline)
# ─────────────────────────────────────────────────────────────────────


def _phi_step_discounts(
    model: G2PPModel,
    dt: Float[Array, ""],
    n_time: int,
) -> Float[Array, " n_time"]:
    r"""Per-step scalar discount :math:`\exp(-\int_{t_k}^{t_{k+1}} \varphi\,ds)`.

    Returns one factor per backward step, indexed by the **forward** level
    ``k`` of the interval :math:`[k\,dt, (k+1)\,dt]` (``k = 0 .. n_time - 1``),
    so the recipe applies ``phi_disc[level]`` to the field just solved at
    forward ``level``.

    The integral is exact. The market-forward part telescopes,

    .. math::

        \int_{t_0}^{t_1} f^M(0, s)\,ds = \ln P^M(0, t_0) - \ln P^M(0, t_1),

    and the convexity/cross part has closed-form antiderivatives

    .. math::

        \int_0^t (1 - e^{-zs})^2\,ds
            = t - \tfrac{2}{z}(1 - e^{-zt}) + \tfrac{1}{2z}(1 - e^{-2zt}), \\
        \int_0^t (1 - e^{-as})(1 - e^{-bs})\,ds
            = t - \tfrac{1 - e^{-at}}{a} - \tfrac{1 - e^{-bt}}{b}
              + \tfrac{1 - e^{-(a+b)t}}{a + b},

    combined with the :math:`\varphi` convexity weights
    :math:`\sigma^2/2a^2`, :math:`\eta^2/2b^2`, :math:`\rho\sigma\eta/ab`.
    Doing this exactly (rather than sampling :math:`\varphi` at a midpoint) is
    what preserves the model's exact fit to the initial curve.

    With piecewise-constant volatilities the same exactness comes from the
    exact-fit identity :math:`\int_0^t \varphi = -\ln P^M(0, t) + \tfrac12
    V(0, t)` (:func:`~valax.models.g2pp.g2pp_phi_integral`), differenced
    across each step.

    Args:
        model: G2++ model carrying the initial curve and parameters.
        dt: Time-step size in year fractions.
        n_time: Number of backward time steps.

    Returns:
        The ``n_time`` per-step discount factors, indexed by forward level.
    """
    t = jnp.arange(n_time + 1) * dt  # level boundaries t_0 .. t_{n_time}

    if not (is_constant(model.volatility_x) and is_constant(model.volatility_ratio)):
        phi_integral = g2pp_phi_integral(model, t)
        return jnp.exp(-(phi_integral[1:] - phi_integral[:-1]))

    a = model.mean_reversion_x
    b = model.mean_reversion_y
    sigma = model.volatility_x[0]
    eta = model.volatility_ratio[0] * sigma
    rho = model.correlation

    log_df = jnp.log(g2pp_market_df(model, t))  # F(t) = ln P^M(0, t)

    def _sq_integral(z: Float[Array, ""]) -> Float[Array, " n_time_plus_1"]:
        # int_0^t (1 - e^{-z s})^2 ds
        return (
            t
            - (2.0 / z) * (1.0 - jnp.exp(-z * t))
            + (1.0 / (2.0 * z)) * (1.0 - jnp.exp(-2.0 * z * t))
        )

    cross_integral = (
        t
        - (1.0 - jnp.exp(-a * t)) / a
        - (1.0 - jnp.exp(-b * t)) / b
        + (1.0 - jnp.exp(-(a + b) * t)) / (a + b)
    )
    convexity_integral = (
        (sigma**2 / (2.0 * a**2)) * _sq_integral(a)
        + (eta**2 / (2.0 * b**2)) * _sq_integral(b)
        + (rho * sigma * eta / (a * b)) * cross_integral
    )

    # int_{t_k}^{t_{k+1}} phi ds = [F(t_k) - F(t_{k+1})] + [C(t_{k+1}) - C(t_k)].
    int_forward = log_df[:-1] - log_df[1:]
    int_convexity = convexity_integral[1:] - convexity_integral[:-1]
    return jnp.exp(-(int_forward + int_convexity))


# ─────────────────────────────────────────────────────────────────────
# Backward-sweep driver
# ─────────────────────────────────────────────────────────────────────


def _zero_boundary_2d() -> Boundary2D:
    """Inert log-``x`` Dirichlet data (the linearity fold zeroes the edge bands).

    :func:`~valax.pricing.pde.boundary.apply_linearity_bc_2d` folds the exterior
    ghosts back into the interior and zeroes the first/last ``A1`` bands, so the
    stepper's Dirichlet term is multiplied by zero and never used. This is the
    correct inert placeholder to hand it.

    Returns:
        A :class:`~valax.pricing.pde.boundary.Boundary2D` returning zero.
    """
    zero = lambda tau: jnp.zeros_like(tau)
    return Boundary2D(zero, zero)


def _g2pp_grid(
    model: G2PPModel, config: PDEConfig2D, horizon: Float[Array, ""]
) -> Grid2D:
    """The factor grid: ``x_range`` std devs of each factor at the horizon."""
    cov = g2pp_factor_covariance(model, horizon)
    std_x = jnp.sqrt(cov[0, 0])
    std_y = jnp.sqrt(cov[1, 1])
    return Grid2D(
        x=centred_state_grid(std_x, n=config.n_x, half_width=config.x_range),
        y=centred_state_grid(std_y, n=config.n_y, half_width=config.x_range),
    )


def _solve_g2pp(
    model: G2PPModel,
    config: PDEConfig2D,
    horizon: Float[Array, ""],
    build: Callable[[Grid2D], tuple[Float[Array, "n_x n_y"], Optional[_Event]]],
    grid: Grid2D | None = None,
) -> Float[Array, ""]:
    """Run the G2++ backward ADI sweep and read the price off at ``(0, 0)``.

    Sizes the ``(x, y)`` grid from the factors' terminal covariance, builds the
    linearity-folded state-discount operator (``x + y``), obtains the terminal
    condition and an optional instrument event from ``build``, then sweeps with
    the deterministic :math:`\\varphi(t)` discount applied per step through the
    stepper's ``event_fn`` seam.

    The combined event applies ``phi_disc[level]`` to the just-solved field
    (completing the discount over the step) and then the instrument event (an
    additive coupon injection or a ``max`` exercise projection), so the
    instrument event always sees a fully-discounted continuation value.

    Args:
        model: G2++ model carrying the initial curve and parameters.
        config: 2-D grid configuration. ``n_x`` / ``n_y`` are the factor axis
            sizes and ``x_range`` the half-width (in std-dev units) applied to
            *both* factor axes.
        horizon: Time to the last modelled date, in year fractions.
        build: Given the grid, returns ``(terminal, instrument_event)``; the
            event is ``None`` for a European claim.
        grid: The factor grid to solve on (a passed-in
            ``dynamic_config.grid``); ``None`` builds it from the model.

    Returns:
        The price at the curve reference date.
    """
    if grid is None:
        grid = _g2pp_grid(model, config, horizon)
    else:
        grid = check_state_grid(grid, two_d=True)
    if is_constant(model.volatility_x) and is_constant(model.volatility_ratio):
        operator = apply_linearity_bc_2d(g2pp_operator_2d(model, grid), grid)
    else:
        # Piecewise sigma(t), eta(t): one operator per backward step, with the
        # exact step-average diffusion, assembled inside the ADI time loop.
        rows = g2pp_operator_rows(
            model, grid, expiry=horizon, n_time=config.n_time
        )

        def operator(m):
            return apply_linearity_bc_2d(rows(m), grid)

    dt = horizon / config.n_time
    phi_disc = _phi_step_discounts(model, dt, config.n_time)  # (n_time,)

    terminal, instrument_event = build(grid)

    if instrument_event is None:
        def event_fn(level, values):
            return values * phi_disc[level]
    else:
        def event_fn(level, values):
            return instrument_event(level, values * phi_disc[level])

    values = solve_backward_2d(
        operator,
        _zero_boundary_2d(),
        terminal,
        expiry=horizon,
        n_time=config.n_time,
        scheme=config.scheme,
        theta=config.theta,
        rannacher_steps=max(config.rannacher_steps, _MIN_RANNACHER),
        event_fn=event_fn,
    )
    # x(0) = y(0) = 0 by construction, so the price is read at the origin.
    return read_off_2d(grid, values, jnp.zeros(()), jnp.zeros(()))


# ─────────────────────────────────────────────────────────────────────
# Recipes
# ─────────────────────────────────────────────────────────────────────


def _horizon(instrument, model: G2PPModel) -> Float[Array, ""]:
    """The instrument's sweep horizon from the model curve's reference date."""
    return short_rate_horizon(instrument, model.initial_curve.reference_date)


def _coupon_values_by_level(
    bond: FixedRateBond,
    model: G2PPModel,
    grid: Grid2D,
    config: PDEConfig2D,
    horizon: Float[Array, ""],
) -> Float[Array, "n_levels n_x n_y"]:
    r"""Coupon value to inject at each time level, per grid node.

    A coupon due at :math:`t_c` is attached to the nearest time level
    :math:`t_k` and scaled by the analytic G2++ discount factor
    :math:`P(t_k, t_c \mid x, y)`, which removes the cashflow-timing error that
    plain date-snapping would introduce (the factor is exact at every node for
    either sign of :math:`t_c - t_k`).

    Args:
        bond: A fixed-coupon bond instrument.
        model: G2++ model.
        grid: The factor grid.
        config: 2-D grid configuration.
        horizon: Time to the bond's final payment, in year fractions.

    Returns:
        Coupon value indexed by ``(time level, x node, y node)``; zero where no
        coupon is due.
    """
    reference_date = model.initial_curve.reference_date
    dt = horizon / config.n_time
    coupon = fixed_coupon_amounts(bond)

    def factor(level_time, payment_time):
        return _g2pp_discount_grid(model, grid, level_time, payment_time)

    return coupon_values_by_level(
        factor,
        reference_date,
        bond.payment_dates,
        bond.day_count,
        coupon,
        dt,
        config.n_time,
        (grid.n_x, grid.n_y),
    )


@register_grid(FixedRateBond, G2PPModel)
@register_grid(CallableBond, G2PPModel)
@register_grid(PuttableBond, G2PPModel)
@register_grid(Swaption, G2PPModel)
@register_grid(Caplet, G2PPModel)
@register_grid(Cap, G2PPModel)
@register_grid(CMSSpreadSwap, G2PPModel)
@register_grid(BermudanSwaption, G2PPModel)
def _g2pp_dynamic_config(*, instrument, model, config, discount_curve=None):
    """The factor grid every G2++ recipe builds at these inputs."""
    model = with_discount_curve(model, discount_curve)
    return PDEDynamicConfig(
        grid=_g2pp_grid(model, config, _horizon(instrument, model))
    )


@register(FixedRateBond, G2PPModel)
def _fixed_rate_bond_g2pp(
    *, instrument, model, config, discount_curve=None, dynamic_config=None
) -> PDEResult:
    """Option-free fixed-rate bond under G2++ — the scheme's calibration.

    The bond has no optionality, so the answer is fixed by the initial curve
    alone and is *independent of* the model parameters. That makes it the
    sharpest available check on the solver itself: any error here is pure
    numerics (mesh, ADI time-stepping, or the exact-fit :math:`\\varphi`
    treatment), with no model risk mixed in.

    Every G2++ recipe takes a ``dynamic_config`` whose ``grid`` (a
    :class:`~valax.pricing.pde.grids.Grid2D` in the centred factors
    ``(x, y)``) replaces the grid it would build.

    Optional market args:
        discount_curve: Curve to discount on; re-fits the model to it.
            Defaults to the model's own ``initial_curve``.
    """
    model = with_discount_curve(model, discount_curve)
    horizon = _horizon(instrument, model)

    def build(grid: Grid2D):
        coupons = _coupon_values_by_level(
            instrument, model, grid, config, horizon
        )
        terminal = (
            jnp.full(grid.shape, instrument.face_value) + coupons[config.n_time]
        )
        return terminal, lambda level, values: values + coupons[level]

    return PDEResult(price=_solve_g2pp(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


@register(Swaption, G2PPModel)
def _swaption_g2pp(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """European swaption under G2++ via a 2-D finite-difference sweep.

    Redundant with the exact Gauss-Hermite decomposition in
    :func:`~valax.pricing.analytic.g2pp_swaptions.g2pp_swaption_price`, and
    deliberately so: it shares the entire discretisation with the Bermudan
    recipe below, which has no closed form, so agreeing with the analytic price
    to grid tolerance validates that machinery against an exact answer.

    Optional market args:
        discount_curve: Curve the swap discounts on; re-fits the model to it.
        forward_curve: Projection curve for the floating leg. ``None`` (the
            default) projects off the discount curve — the single-curve case.
    """
    model = with_discount_curve(model, discount_curve)
    basis = model_swap_leg_basis(
            model,
        forward_curve,
        instrument.expiry_date,
        instrument.fixed_dates,
    )
    horizon = _horizon(instrument, model)

    def build(grid: Grid2D):
        swap = _swap_tail_values(
            model,
            grid,
            instrument.expiry_date,
            instrument.fixed_dates,
            instrument.strike,
            instrument.notional,
            instrument.day_count,
            instrument.is_payer,
            basis,
        )
        return positive_part(swap, config.smooth_payoff), None

    return PDEResult(price=_solve_g2pp(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


def _g2pp_discount_factor(model: G2PPModel, grid: Grid2D):
    """Node-level valuer for a single ``P(t, T)`` under G2++."""
    def discount_factor(level_time, payment_time):
        return _g2pp_discount_grid(model, grid, level_time, payment_time)

    return discount_factor


@register(Caplet, G2PPModel)
def _caplet_g2pp(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """Caplet / floorlet under G2++ via a 2-D finite-difference sweep.

    A caplet is a European option on the accrual-end zero-coupon bond, so the
    horizon is the fixing date and the terminal condition is the analytic ZCB
    payoff at every ``(x, y)`` node; the ADI sweep discounts it home with the
    deterministic :math:`\\varphi(t)` factoring applied per step.

    Optional market args:
        discount_curve: Curve the payment discounts on; re-fits the model.
        forward_curve: Projection curve for the fixing. ``None`` (the
            default) projects off the discount curve.
    """
    model = with_discount_curve(model, discount_curve)
    reference_date = model.initial_curve.reference_date
    day_count = instrument.day_count
    horizon = _horizon(instrument, model)
    end_time = year_fraction(reference_date, instrument.end_date, day_count)
    tau = year_fraction(instrument.start_date, instrument.end_date, day_count)
    basis = model_tenor_basis(
        model,
        forward_curve,
        instrument.start_date,
        instrument.end_date,
    )

    def build(grid: Grid2D):
        bond = _g2pp_discount_factor(model, grid)(horizon, end_time)
        terminal = caplet_fixing_values(
            bond,
            instrument.strike,
            tau,
            instrument.notional,
            instrument.is_cap,
            basis,
            smooth=config.smooth_payoff,
        )
        return terminal, None

    return PDEResult(price=_solve_g2pp(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


@register(Cap, G2PPModel)
def _cap_g2pp(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """Cap / floor under G2++ via a single 2-D finite-difference sweep.

    Each caplet's fixing-date value is injected at its (snapped) fixing level
    and discounted home in one backward pass, so the cost is one ADI solve to
    the last fixing rather than one per caplet.

    Optional market args:
        discount_curve: Curve the payments discount on; re-fits the model.
        forward_curve: Projection curve for the fixings. ``None`` (the
            default) projects off the discount curve.
    """
    model = with_discount_curve(model, discount_curve)
    reference_date = model.initial_curve.reference_date
    day_count = instrument.day_count
    horizon = _horizon(instrument, model)
    dt = horizon / config.n_time
    basis = model_tenor_basis(
        model,
        forward_curve,
        instrument.start_dates,
        instrument.end_dates,
    )

    def build(grid: Grid2D):
        caplet_vals = caplet_values_by_level(
            _g2pp_discount_factor(model, grid),
            reference_date,
            instrument.fixing_dates,
            instrument.start_dates,
            instrument.end_dates,
            day_count,
            instrument.strike,
            instrument.notional,
            instrument.is_cap,
            dt,
            config.n_time,
            (grid.n_x, grid.n_y),
            basis,
            smooth=config.smooth_payoff,
        )
        terminal = caplet_vals[config.n_time]
        return terminal, lambda level, values: values + caplet_vals[level]

    return PDEResult(price=_solve_g2pp(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


@register(CMSSpreadSwap, G2PPModel)
def _cms_spread_swap_g2pp(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """CMS-spread swap (steepener / flattener) under G2++, single 2-D sweep.

    The decorrelation-sensitive product that motivates the second factor. Each
    period's coupon is a *linear* function of two par swap rates observed at the
    accrual start, so — unlike a caplet — it injects additively with no kink:
    the CMS-spread value is built at every ``(x, y)`` node from the affine bond
    strip, scaled from fixing to payment by the node discount factor, injected
    at the (snapped) fixing level, and discounted home in one backward pass.

    Optional market args:
        discount_curve: Curve the coupons discount on; re-fits the model.
        forward_curve: **Not supported yet.** The CMS rates are rebuilt from
            the model's own bond strip, so a distinct projection curve would
            be silently ignored; a distinct curve is rejected instead.
    """
    model = with_discount_curve(model, discount_curve)
    require_single_curve(
        model.initial_curve, forward_curve, "The G2++ CMS-spread PDE recipe"
    )
    reference_date = model.initial_curve.reference_date
    day_count = instrument.day_count
    horizon = _horizon(instrument, model)
    dt = horizon / config.n_time

    def build(grid: Grid2D):
        vals = cms_spread_values_by_level(
            _g2pp_discount_factor(model, grid),
            reference_date,
            instrument.start_date,
            instrument.payment_dates,
            day_count,
            instrument.fixed_rate,
            instrument.notional,
            instrument.cms_tenor_long,
            instrument.cms_tenor_short,
            instrument.pay_fixed,
            dt,
            config.n_time,
            (grid.n_x, grid.n_y),
        )
        terminal = vals[config.n_time]
        return terminal, lambda level, values: values + vals[level]

    return PDEResult(price=_solve_g2pp(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


def _callable_style_price_g2pp(
    bond,
    model: G2PPModel,
    config: PDEConfig2D,
    exercise_dates: Int[Array, " m"],
    exercise_prices: Float[Array, " m"],
    *,
    is_call: bool,
    grid: Grid2D | None = None,
) -> Float[Array, ""]:
    """Shared 2-D ADI sweep for callable / puttable fixed-rate bonds (G2++).

    The exercise projection is a pointwise obstacle on the value function — the
    issuer caps at the call price, the holder floors at the put price — decided
    on the *ex-coupon* continuation value exactly as in the Hull-White recipe.
    The ADI sweep supplies the fully-``\\varphi``-discounted continuation value
    to the projection through the ``event_fn`` seam. ``grid``, if given, is
    the factor grid to solve on.
    """
    horizon = _horizon(bond, model)
    dt = horizon / config.n_time
    strike_at_level = exercise_obstacle_by_level(
        exercise_dates,
        exercise_prices,
        bond.face_value,
        model.initial_curve.reference_date,
        bond.day_count,
        dt,
        config.n_time,
        is_call,
        accrued_at_exercise=bond_accrued_interest_at_dates(bond, exercise_dates),
    )

    def build(grid: Grid2D):
        coupons = _coupon_values_by_level(bond, model, grid, config, horizon)
        return exercisable_terminal_and_event(
            coupons, bond.face_value, strike_at_level, is_call,
            smooth=config.smooth_payoff,
        )

    return _solve_g2pp(model, config, horizon, build, grid)


@register(CallableBond, G2PPModel)
def _callable_bond_g2pp(
    *, instrument, model, config, discount_curve=None, dynamic_config=None
) -> PDEResult:
    """Callable fixed-rate bond under G2++ via a 2-D finite-difference sweep.

    The two-factor analogue of the Hull-White callable: the issuer redeems at
    ``call_price`` whenever the ex-coupon continuation value exceeds it. The
    decorrelation of short and long rates enters through the joint ``(x, y)``
    continuation value.

    Optional market args:
        discount_curve: Curve to discount on; re-fits the model to it.
    """
    price = _callable_style_price_g2pp(
        instrument,
        with_discount_curve(model, discount_curve),
        config,
        instrument.call_dates,
        instrument.call_prices,
        is_call=True,
        grid=given_grid(dynamic_config),
    )
    return PDEResult(price=price)


@register(PuttableBond, G2PPModel)
def _puttable_bond_g2pp(
    *, instrument, model, config, discount_curve=None, dynamic_config=None
) -> PDEResult:
    """Puttable fixed-rate bond under G2++ via a 2-D finite-difference sweep.

    Optional market args:
        discount_curve: Curve to discount on; re-fits the model to it.
    """
    price = _callable_style_price_g2pp(
        instrument,
        with_discount_curve(model, discount_curve),
        config,
        instrument.put_dates,
        instrument.put_prices,
        is_call=False,
        grid=given_grid(dynamic_config),
    )
    return PDEResult(price=price)


@register(BermudanSwaption, G2PPModel)
def _bermudan_swaption_g2pp(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """Bermudan swaption under G2++ via a 2-D finite-difference sweep.

    The headline instrument for this pricer, and the reason G2++ exists: a
    Bermudan swaption's value depends on the *joint* dynamics of short and long
    rates — the decorrelation a one-factor model structurally cannot express —
    and it has no closed form. The backward PDE handles it natively because the
    exercise decision is a pointwise projection on the value function.

    At exercise date ``exercise_dates[e]`` the holder enters the *tail* swap
    paying on ``fixed_dates[e:]``. That tail value is computed analytically at
    every node from G2++'s affine bond price rather than accrued through the
    mesh, so exercise decisions carry no discretisation error of their own —
    the only numerical error is in the continuation value.

    The horizon is the **last** exercise date; the option pays nothing before
    exercise, so between exercise dates the sweep is pure discounting.

    Optional market args:
        discount_curve: Curve the swap discounts on; re-fits the model to it.
        forward_curve: Projection curve for the floating leg. ``None`` (the
            default) projects off the discount curve.
    """
    model = with_discount_curve(model, discount_curve)
    reference_date = model.initial_curve.reference_date
    day_count = instrument.day_count
    n_exercise = instrument.exercise_dates.shape[0]

    horizon = _horizon(instrument, model)
    dt = horizon / config.n_time
    levels = snap_to_levels(
        instrument.exercise_dates, reference_date, day_count, dt, config.n_time
    )
    # Each exercise enters a different (shorter) tail swap, so each needs its
    # own basis strip over that tail's accrual periods.
    bases = [
        model_swap_leg_basis(
            model,
            forward_curve,
            instrument.exercise_dates[e],
            instrument.fixed_dates[e:],
        )
        for e in range(n_exercise)
    ]

    def build(grid: Grid2D):
        # ``n_exercise`` is a static shape, so this Python loop unrolls at trace
        # time; each row uses a different (shorter) tail schedule.
        tails = jnp.stack([
            _swap_tail_values(
                model,
                grid,
                instrument.exercise_dates[e],
                instrument.fixed_dates[e:],
                instrument.strike,
                instrument.notional,
                day_count,
                instrument.is_payer,
                bases[e],
            )
            for e in range(n_exercise)
        ])  # (n_exercise, n_x, n_y)

        # The last exercise date *is* the horizon: exercise or expire
        # worthless; earlier exercise levels project max(C, tail).
        return bermudan_terminal_and_event(
            tails, levels, config.n_time, config.smooth_payoff
        )

    return PDEResult(price=_solve_g2pp(
        model, config, horizon, build, given_grid(dynamic_config)
    ))
