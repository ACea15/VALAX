r"""Hull-White short-rate finite-difference pricing (roadmap PR-3).

Prices interest-rate instruments with embedded optionality by solving the
one-factor Hull-White backward PDE on the existing 1-D theta-scheme substrate.
This is the third independent numerical route to the same model, joining the
trinomial tree (:mod:`valax.pricing.lattice.hull_white_tree`) and the exact-OU
Monte-Carlo engine (:mod:`valax.pricing.mc.hull_white_paths`), which is exactly
the point: a callable-bond price that agrees across tree, MC and PDE is a price
worth trusting.

State variable
--------------
The solver works in the **centred** state ``x`` of the decomposition
:math:`r(t) = x(t) + \alpha(t)` (see :func:`~valax.models.hull_white.hw_alpha`),
where

.. math::

    dx(t) = -a\,x(t)\,dt + \sigma\,dW(t), \qquad x(0) = 0 .

Pricing a claim with value :math:`V(x, \tau)`, :math:`\tau = T - t`, then means
marching

.. math::

    V_\tau = \tfrac{1}{2}\sigma^2 V_{xx} - a x\,V_x
             - \bigl(x + \alpha(t)\bigr) V

back from the terminal condition. Two properties make this the right
coordinate: the drift and diffusion are time-independent (so the mesh can be
built once), and the state starts exactly at the origin (so the price is always
read off at ``x = 0`` — no moving read-off point). The mesh's width is sized by
the state's standard deviation at the horizon, which is detached from autodiff
(:func:`~valax.pricing.pde.grids.centred_state_grid`), and a fixed grid can be
passed in as ``dynamic_config.grid``.

Boundaries
----------
There is no closed-form far-field value for a callable bond — whether the
issuer calls depends on the whole remaining schedule — so instead of Dirichlet
data the solver imposes zero curvature (:math:`V_{xx} = 0`) at both edges via
:func:`~valax.pricing.pde.boundary.apply_linearity_bc_1d`. Empirically the
resulting prices are insensitive to the domain width from ~4 standard
deviations outward.

Discrete events
---------------
Coupons and exercise decisions land through the stepper's ``event_fn`` seam.
The **ordering within a step matters and follows the tree**: exercise is
decided on the *ex-coupon* continuation value, and the coupon is added
afterwards, because call and put prices are quoted ex-coupon and a holder
called on a coupon date still receives that coupon. Getting this backwards
undervalued callable bonds by up to a full coupon — a real bug caught earlier
in the tree implementation by the QuantLib comparison harness.

Cashflow dates rarely land on a time level. Rather than simply snapping them —
which displaces every coupon by up to ``dt/2`` and injects an :math:`O(\Delta t)`
error that dominates everything else (it cost ~2e-3 on a 5-year bullet, three
orders of magnitude worse than the scheme's own ~1e-6) — a coupon due at
:math:`t_c` is injected at the nearest level :math:`t_k` **multiplied by the
analytic Hull-White bond price** :math:`P(t_k, t_c \mid x)`. That factor is
exact at every node and for either sign of :math:`t_c - t_k`, so cashflow
timing contributes no discretisation error at all and the scheme's second-order
convergence is visible rather than swamped. Exercise dates are still snapped —
an exercise decision has to happen *at* a time level — but that error is
second order, because the exercise boundary is smooth in time.

Multi-curve
-----------
Every recipe here accepts two optional market arguments, supplied
automatically by the unified :func:`valax.core.pricing.price` from the
instrument's ``discount_id`` / ``forward_id`` selectors:

``discount_curve``
    The curve the trade discounts on. Hull-White *is* an exact-fit
    short-rate model, so honouring it means re-fitting the model to that
    curve (:func:`~valax.pricing.multicurve.with_discount_curve`).
``forward_curve``
    The projection curve for floating legs and rate fixings, handled by the
    frozen tenor-basis overlay of :mod:`valax.pricing.multicurve`.

Both default to ``None``, which is the single-curve case and leaves the
arithmetic — and therefore the price — untouched bit-for-bit.

Registered recipes
------------------
================================  ==================================
Instrument                        Oracle used to validate it
================================  ==================================
``FixedRateBond``                 analytic curve price (no optionality)
``Swaption``                      Jamshidian ``hw_swaption_price``
``CallableBond`` / ``PuttableBond``  the HW trinomial tree
``BermudanSwaption``              co-terminal European bounds, QuantLib
================================  ==================================

The two option-free instruments are not interesting products in their own right
here — the tree and the analytic pricers already cover them — but they are the
*calibration* of the scheme: if the PDE cannot reprice a plain coupon bond off
its own input curve, nothing built on top of it can be believed.

References:
    Hull & White (1990), "Pricing Interest-Rate-Derivative Securities".
    Brigo & Mercurio (2006), *Interest Rate Models*, ch. 3.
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
from valax.instruments.rates import BermudanSwaption, Cap, Caplet, Swaption
from valax.models.hull_white import (
    HullWhiteModel,
    hw_B,
    hw_alpha,
    hw_bond_price,
    hw_short_rate_variance,
)
from valax.pricing.pde.boundary import apply_linearity_bc_1d, zero_boundary
from valax.pricing.pde.coefficients import hw_operator_stack
from valax.pricing.pde.config import PDEConfig, PDEDynamicConfig, given_grid
from valax.pricing.pde.dispatch import PDEResult, register, register_grid
from valax.pricing.pde.grids import (
    Grid1D,
    centred_state_grid,
    check_state_grid,
    read_off_1d,
)
from valax.pricing.multicurve import (
    model_swap_leg_basis,
    model_tenor_basis,
    with_discount_curve,
)
from valax.pricing.pde.payoff_smoothing import positive_part
from valax.pricing.pde.rates_payoffs import (
    bermudan_terminal_and_event,
    caplet_fixing_values,
    caplet_values_by_level,
    coupon_values_by_level,
    exercisable_terminal_and_event,
    exercise_obstacle_by_level,
    short_rate_horizon,
    snap_to_levels,
    swap_tail_values,
)
from valax.pricing.pde.schemes import solve_backward_1d, theta_for_scheme

# Minimum fully-implicit start-up steps. Every instrument here has either a
# kinked terminal payoff (swaptions) or a projection that repeatedly reintroduces
# a kink (callables), both of which excite Crank-Nicolson oscillations.
_MIN_RANNACHER = 2


# ─────────────────────────────────────────────────────────────────────
# Shared machinery
# ─────────────────────────────────────────────────────────────────────


def _coupon_bond_values(
    model: HullWhiteModel,
    nodes: Float[Array, " n"],
    t: Float[Array, ""],
    payment_times: Float[Array, " n_cf"],
    cashflows: Float[Array, " n_cf"],
) -> Float[Array, " n"]:
    r"""Value at time ``t`` of :math:`\sum_i c_i P(t, T_i)` at every grid node.

    Uses Hull-White's affine structure, :math:`P(t,T\mid r) = A(t,T)e^{-B(t,T)r}`,
    so the whole node :math:`\times` cashflow matrix is one outer product rather
    than a per-node solve. ``A`` is recovered by evaluating the validated
    analytic bond price at :math:`r = 0`, which keeps a single implementation of
    the coefficient in the codebase.

    Args:
        model: Hull-White model.
        nodes: State-variable (``x``) grid coordinates.
        t: Valuation time in year fractions.
        payment_times: Cashflow times in year fractions.
        cashflows: Cashflow amounts.

    Returns:
        The portfolio value at each grid node.
    """
    rates = nodes + hw_alpha(model, t)                       # r = x + alpha(t)
    B = hw_B(model.mean_reversion, payment_times - t)        # (n_cf,)
    A = hw_bond_price(model, jnp.zeros(()), t, payment_times)  # (n_cf,)
    discounts = A * jnp.exp(-B * rates[:, jnp.newaxis])      # (n, n_cf)
    return discounts @ cashflows


def _hw_grid(
    model: HullWhiteModel, config: PDEConfig, horizon: Float[Array, ""]
) -> Grid1D:
    """The state grid: ``spot_range`` std devs of ``x`` at the horizon."""
    std_dev = jnp.sqrt(hw_short_rate_variance(model, horizon))
    return centred_state_grid(
        std_dev, n=config.n_spot, half_width=config.spot_range
    )


def _solve_hull_white(
    model: HullWhiteModel,
    config: PDEConfig,
    horizon: Float[Array, ""],
    build: Callable[
        [Grid1D],
        tuple[
            Float[Array, " n"],
            Optional[Callable[[Int[Array, ""], Float[Array, " n"]], Float[Array, " n"]]],
        ],
    ],
    grid: Grid1D | None = None,
) -> Float[Array, ""]:
    """Run the Hull-White backward sweep and read the price off at ``x = 0``.

    Args:
        model: Hull-White model carrying the initial curve and parameters.
        config: Grid configuration. ``n_spot`` is the number of state nodes and
            ``spot_range`` the domain half-width in standard deviations of the
            state at ``horizon``.
        horizon: Time to the last modelled date, in year fractions.
        build: Given the state grid, returns the terminal condition and an
            optional discrete-event hook. Both usually need node-level data
            (analytic bond prices at the grid coordinates), which is why they
            are built here rather than passed in ready-made.
        grid: The state grid to solve on (a passed-in
            ``dynamic_config.grid``); ``None`` builds it from the model.

    Returns:
        The price at the curve reference date.
    """
    if grid is None:
        grid = _hw_grid(model, config, horizon)
    else:
        grid = check_state_grid(grid, two_d=False)
    operator = apply_linearity_bc_1d(
        hw_operator_stack(model, grid, expiry=horizon, n_time=config.n_time),
        grid,
    )
    terminal, event_fn = build(grid)
    values = solve_backward_1d(
        operator,
        # The linearity fold zeroes the edge bands, so no Dirichlet data is
        # consumed; this is the inert placeholder the stepper still expects.
        zero_boundary(),
        terminal,
        expiry=horizon,
        n_time=config.n_time,
        theta=theta_for_scheme(config.scheme),
        rannacher_steps=max(config.rannacher_steps, _MIN_RANNACHER),
        event_fn=event_fn,
    )
    # x(0) = 0 by construction, so the price is always read at the origin.
    return read_off_1d(grid, values, jnp.zeros(()))


def _coupon_values_by_level(
    bond,
    model: HullWhiteModel,
    grid: Grid1D,
    config: PDEConfig,
    horizon: Float[Array, ""],
) -> Float[Array, "n_levels n"]:
    r"""Coupon value to inject at each time level, per grid node.

    A coupon due at :math:`t_c` is attached to the nearest time level
    :math:`t_k` and scaled by the analytic Hull-White discount factor
    :math:`P(t_k, t_c \mid x)`, which removes the cashflow-timing error that
    plain date-snapping would introduce. The factor is the correct analytic
    continuation for either sign of :math:`t_c - t_k`: when the true payment
    date falls *before* the level it becomes an accumulation factor greater
    than one.

    The scatter uses traced indices, so unlike the trinomial tree — which reads
    ``int(...)`` off the snapped dates and therefore needs concrete schedules —
    these recipes stay fully traceable under ``eqx.filter_jit``.

    Args:
        bond: A fixed-coupon bond instrument.
        model: Hull-White model (supplies the curve reference date).
        grid: The state-variable grid.
        config: Grid configuration.
        horizon: Time to the bond's final payment, in year fractions.

    Returns:
        Coupon value indexed by ``(time level, grid node)``; zero where no
        coupon is due.
    """
    reference_date = model.initial_curve.reference_date
    dt = horizon / config.n_time
    coupon = fixed_coupon_amounts(bond)

    def factor(level_time, payment_time):
        rates = grid.nodes + hw_alpha(model, level_time)
        return hw_bond_price(model, rates, level_time, payment_time)

    return coupon_values_by_level(
        factor,
        reference_date,
        bond.payment_dates,
        bond.day_count,
        coupon,
        dt,
        config.n_time,
        (grid.n,),
    )


def _horizon(instrument, model: HullWhiteModel) -> Float[Array, ""]:
    """The instrument's sweep horizon from the model curve's reference date."""
    return short_rate_horizon(instrument, model.initial_curve.reference_date)


def _callable_style_price(
    bond,
    model: HullWhiteModel,
    config: PDEConfig,
    exercise_dates: Int[Array, " m"],
    exercise_prices: Float[Array, " m"],
    *,
    is_call: bool,
    grid: Grid1D | None = None,
) -> Float[Array, ""]:
    """Shared backward sweep for callable and puttable fixed-rate bonds.

    The two differ only in who owns the option: the issuer caps the value at
    the call price (``is_call``), the holder floors it at the put price.

    Args:
        bond: Callable or puttable bond instrument.
        model: Hull-White model.
        config: Grid configuration.
        exercise_dates: Call or put dates as integer ordinals.
        exercise_prices: Redemption price at each exercise date, as a fraction
            of face value.
        is_call: ``True`` for issuer-optimal (callable), ``False`` for
            holder-optimal (puttable).
        grid: The state grid to solve on; ``None`` builds it.

    Returns:
        The dirty price at the curve reference date.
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

    def build(grid: Grid1D):
        coupons = _coupon_values_by_level(bond, model, grid, config, horizon)
        return exercisable_terminal_and_event(
            coupons, bond.face_value, strike_at_level, is_call,
            smooth=config.smooth_payoff,
        )

    return _solve_hull_white(model, config, horizon, build, grid)


def _swap_tail_values(
    model: HullWhiteModel,
    nodes: Float[Array, " n"],
    exercise_date: Int[Array, ""],
    payment_dates: Int[Array, " n_cf"],
    strike: Float[Array, ""],
    notional: Float[Array, ""],
    day_count: str,
    is_payer: bool,
    basis: Float[Array, " n_cf"] | None = None,
) -> Float[Array, " n"]:
    r"""Value of the underlying swap at ``exercise_date``, at every grid node.

    On unit notional a fixed-for-float swap entered at :math:`T_0` is worth
    :math:`1 - \sum_i c_i P(T_0, T_i)` to the payer, with
    :math:`c_i = K\tau_i` and the principal folded into the final flow — the
    standard replication of the floating leg. The receiver's value is the
    negative of that.

    Args:
        model: Hull-White model.
        nodes: State-variable grid coordinates.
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
        The swap value at each grid node.
    """
    reference_date = model.initial_curve.reference_date

    def bond_portfolio(t, payment_times, cashflows):
        return _coupon_bond_values(model, nodes, t, payment_times, cashflows)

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
# Recipes
# ─────────────────────────────────────────────────────────────────────


@register_grid(FixedRateBond, HullWhiteModel)
@register_grid(CallableBond, HullWhiteModel)
@register_grid(PuttableBond, HullWhiteModel)
@register_grid(Swaption, HullWhiteModel)
@register_grid(Caplet, HullWhiteModel)
@register_grid(Cap, HullWhiteModel)
@register_grid(BermudanSwaption, HullWhiteModel)
def _hw_dynamic_config(*, instrument, model, config, discount_curve=None):
    """The state grid every Hull-White recipe builds at these inputs."""
    model = with_discount_curve(model, discount_curve)
    return PDEDynamicConfig(
        grid=_hw_grid(model, config, _horizon(instrument, model))
    )


@register(FixedRateBond, HullWhiteModel)
def _fixed_rate_bond_hw(
    *, instrument, model, config, discount_curve=None, dynamic_config=None
) -> PDEResult:
    """Option-free fixed-rate bond under Hull-White — the scheme's calibration.

    The bond has no optionality, so the answer is fixed by the initial curve
    alone and is *independent of* ``a`` and ``sigma``. That makes it the
    sharpest available check on the solver itself: any error here is pure
    numerics (mesh, time-stepping, or the exact-fit shift), with no model risk
    mixed in.

    Every Hull-White recipe takes a ``dynamic_config`` whose ``grid`` (a
    :class:`~valax.pricing.pde.grids.Grid1D` in the centred state ``x``)
    replaces the grid it would build.

    Optional market args:
        discount_curve: Curve to discount on; re-fits the model to it.
            Defaults to the model's own ``initial_curve``.
    """
    model = with_discount_curve(model, discount_curve)
    horizon = _horizon(instrument, model)

    def build(grid: Grid1D):
        coupons = _coupon_values_by_level(
            instrument, model, grid, config, horizon
        )
        terminal = (
            jnp.full(grid.n, instrument.face_value) + coupons[config.n_time]
        )
        return terminal, lambda level, values: values + coupons[level]

    return PDEResult(price=_solve_hull_white(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


@register(CallableBond, HullWhiteModel)
def _callable_bond_hw(
    *, instrument, model, config, discount_curve=None, dynamic_config=None
) -> PDEResult:
    """Callable fixed-rate bond under Hull-White.

    The issuer redeems at ``call_price`` whenever the ex-coupon continuation
    value exceeds it, which caps the bond's value to the holder below that of
    an otherwise identical bullet.

    Optional market args:
        discount_curve: Curve to discount on; re-fits the model to it.
    """
    price = _callable_style_price(
        instrument,
        with_discount_curve(model, discount_curve),
        config,
        instrument.call_dates,
        instrument.call_prices,
        is_call=True,
        grid=given_grid(dynamic_config),
    )
    return PDEResult(price=price)


@register(PuttableBond, HullWhiteModel)
def _puttable_bond_hw(
    *, instrument, model, config, discount_curve=None, dynamic_config=None
) -> PDEResult:
    """Puttable fixed-rate bond under Hull-White.

    The holder redeems at ``put_price`` whenever the ex-coupon continuation
    value falls below it, which floors the bond's value above that of an
    otherwise identical bullet.

    Optional market args:
        discount_curve: Curve to discount on; re-fits the model to it.
    """
    price = _callable_style_price(
        instrument,
        with_discount_curve(model, discount_curve),
        config,
        instrument.put_dates,
        instrument.put_prices,
        is_call=False,
        grid=given_grid(dynamic_config),
    )
    return PDEResult(price=price)


@register(Swaption, HullWhiteModel)
def _swaption_hw(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """European swaption under Hull-White via finite differences.

    Redundant with the exact Jamshidian decomposition in
    :func:`~valax.pricing.analytic.hull_white_swaptions.hw_swaption_price`, and
    deliberately so: it shares the entire discretisation with the Bermudan
    recipe below, which has no closed form, so agreeing with Jamshidian to grid
    tolerance validates that machinery against an exact answer.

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

    def build(grid: Grid1D):
        swap = _swap_tail_values(
            model,
            grid.nodes,
            instrument.expiry_date,
            instrument.fixed_dates,
            instrument.strike,
            instrument.notional,
            instrument.day_count,
            instrument.is_payer,
            basis,
        )
        return positive_part(swap, config.smooth_payoff), None

    return PDEResult(price=_solve_hull_white(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


def _hw_discount_factor(model, grid):
    """Node-level valuer for a single ``P(t, T)`` under Hull-White.

    Recovers the short rate at each node as ``x + alpha(t)`` and evaluates the
    analytic affine bond price — the same coefficient the coupon injection uses.
    """
    def discount_factor(level_time, payment_time):
        rates = grid.nodes + hw_alpha(model, level_time)
        return hw_bond_price(model, rates, level_time, payment_time)

    return discount_factor


@register(Caplet, HullWhiteModel)
def _caplet_hw(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """Caplet / floorlet under Hull-White via finite differences.

    A caplet is a European option on the single accrual-end zero-coupon bond
    (see :mod:`~valax.pricing.pde.rates_payoffs`), so the horizon is the fixing
    date and the terminal condition is the analytic ZCB payoff at every node;
    the sweep then discounts it home. Validated against the closed-form
    :func:`~valax.pricing.analytic.hull_white_swaptions.hw_zcb_option_price`.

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

    def build(grid: Grid1D):
        bond = _hw_discount_factor(model, grid)(horizon, end_time)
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

    return PDEResult(price=_solve_hull_white(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


@register(Cap, HullWhiteModel)
def _cap_hw(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """Cap / floor under Hull-White via a single finite-difference sweep.

    The strip prices in one backward pass: each caplet's fixing-date value is
    injected at its (snapped) fixing level and discounted home, so the cost is
    one solve to the last fixing rather than one solve per caplet.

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

    def build(grid: Grid1D):
        caplet_vals = caplet_values_by_level(
            _hw_discount_factor(model, grid),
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
            (grid.n,),
            basis,
            smooth=config.smooth_payoff,
        )
        terminal = caplet_vals[config.n_time]
        return terminal, lambda level, values: values + caplet_vals[level]

    return PDEResult(price=_solve_hull_white(
        model, config, horizon, build, given_grid(dynamic_config)
    ))


@register(BermudanSwaption, HullWhiteModel)
def _bermudan_swaption_hw(
    *, instrument, model, config, discount_curve=None, forward_curve=None,
    dynamic_config=None,
) -> PDEResult:
    """Bermudan swaption under Hull-White via finite differences.

    The headline instrument for this pricer: a Bermudan swaption has no closed
    form, and the backward PDE handles it natively because the exercise
    decision is a pointwise projection on the value function.

    At exercise date ``exercise_dates[e]`` the holder enters the *tail* swap
    paying on ``fixed_dates[e:]``. That tail value is computed analytically at
    every node from Hull-White's affine bond price rather than being accrued
    through the mesh, so exercise decisions carry no discretisation error of
    their own — the only numerical error is in the continuation value.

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

    def tail_values(grid: Grid1D) -> Float[Array, "n_exercise n"]:
        # ``n_exercise`` is a static shape, so this Python loop unrolls at
        # trace time; each row uses a different (shorter) tail schedule.
        return jnp.stack([
            _swap_tail_values(
                model,
                grid.nodes,
                instrument.exercise_dates[e],
                instrument.fixed_dates[e:],
                instrument.strike,
                instrument.notional,
                day_count,
                instrument.is_payer,
                bases[e],
            )
            for e in range(n_exercise)
        ])

    def build(grid: Grid1D):
        # The last exercise date *is* the horizon: exercise or expire
        # worthless; earlier exercise levels project max(C, tail).
        return bermudan_terminal_and_event(
            tail_values(grid), levels, config.n_time, config.smooth_payoff
        )

    return PDEResult(price=_solve_hull_white(
        model, config, horizon, build, given_grid(dynamic_config)
    ))
