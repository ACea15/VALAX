"""Sensitivity modes (``mode=``): Reverse, Forward and FiniteDifference.

Every mode must return the same pytree as reverse mode, with the same leaf
units, so modes compare by subtraction: forward agrees with reverse to
round-off, central finite differences to their truncation error. ``mode=None``
keeps today's behaviour bit for bit, including theta's autodiff-vs-bump rule.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from valax.core.market_state import MarketState
from valax.core.pricing import build_dynamic_config, price
from valax.curves.discount import DiscountCurve
from valax.curves.graph import CurveGraph
from valax.greeks import (
    FiniteDifference,
    Forward,
    Reverse,
    greek,
    greeks,
    market_gradient,
    market_greeks,
    market_risk,
    model_gradient,
)
from valax.greeks.market_greeks import (
    curve_pillar_deltas,
    dual_delta,
    spot_delta,
    theta,
)
from valax.greeks.modes import gradient, hessian, resolve_mode, value_and_gradient
from valax.instruments.options import EuropeanOption
from valax.models.black_scholes import BlackScholesModel
from valax.pricing.analytic.black_scholes import black_scholes_price
from valax.pricing.mc.engine import MCConfig
from valax.pricing.pde import PDEConfig

jax.config.update("jax_enable_x64", True)

REF = jnp.array(739252, dtype=jnp.int32)
MODES = [Forward(), FiniteDifference()]
MODE_IDS = ["forward", "finite_difference"]
#: Tolerances against reverse mode: forward is exact up to round-off; central
#: differences at the default steps carry O(h^2) truncation plus round-off.
TOL = {Forward: dict(rtol=1e-10, atol=1e-12),
       FiniteDifference: dict(rtol=1e-6, atol=1e-8)}


def _curve(level: float = 0.05) -> DiscountCurve:
    times = jnp.arange(0, 11 * 365, 365, dtype=jnp.int32)
    return DiscountCurve(pillar_dates=REF + times,
                         discount_factors=jnp.exp(-level * times / 365.0),
                         reference_date=REF, day_count="act_365")


def _market() -> MarketState:
    """Equity market with a decoy curve the option never reads."""
    base = MarketState.single_curve(_curve(), spot=jnp.asarray(100.0),
                                    vol=jnp.asarray(0.2), dividend=jnp.asarray(0.01))
    graph = CurveGraph(curves={"_default_": _curve(), "DECOY": _curve(0.02)})
    return eqx.tree_at(lambda m: m.curves, base, graph)


def _option() -> EuropeanOption:
    return EuropeanOption(strike=jnp.asarray(100.0), expiry=jnp.asarray(1.0),
                          is_call=True)


def _bs_model() -> BlackScholesModel:
    return BlackScholesModel(vol=jnp.asarray(0.2), rate=jnp.asarray(0.05),
                             dividend=jnp.asarray(0.0))


SCALAR_ARGS = (jnp.asarray(100.0), jnp.asarray(0.2), jnp.asarray(0.05),
               jnp.asarray(0.01))


def _close(a, b, mode):
    np.testing.assert_allclose(np.asarray(a), np.asarray(b), **TOL[type(mode)])


# ── Mode objects ─────────────────────────────────────────────────────


@pytest.mark.parametrize("bad, match", [
    (dict(rel_step=-1e-4), "rel_step"),
    (dict(abs_step=0.0), "abs_step"),
    (dict(scheme="symmetric"), "scheme"),
    (dict(batch_size=0), "batch_size"),
    (dict(batch_size=True), "batch_size"),
])
def test_finite_difference_validates(bad, match):
    with pytest.raises(ValueError, match=match):
        FiniteDifference(**bad)


def test_forward_validates_batch_size():
    with pytest.raises(ValueError, match="batch_size"):
        Forward(batch_size=-1)


def test_resolve_mode_is_exact_type():
    class MyReverse(Reverse):
        pass

    assert type(resolve_mode(None)) is Reverse
    with pytest.raises(TypeError, match="mode must be"):
        resolve_mode("reverse")
    with pytest.raises(TypeError, match="mode must be"):
        resolve_mode(MyReverse())


# ── Kernels on a generic pytree ──────────────────────────────────────


class _Tree(eqx.Module):
    a: jax.Array
    n: jax.Array
    d: dict
    tag: str = eqx.field(static=True, default="x")


def _tree() -> _Tree:
    return _Tree(a=jnp.array([1.0, 2.0]), n=jnp.array(3),
                 d={"b": jnp.asarray(0.5), "c": None})


def _f(t: _Tree):
    return jnp.sum(t.a ** 3) * t.d["b"] ** 2 + t.n


@pytest.mark.parametrize("mode", [Reverse(), *MODES], ids=["reverse", *MODE_IDS])
def test_kernel_matches_filter_grad_structure(mode):
    ref = eqx.filter_grad(_f)(_tree())
    value, grad = value_and_gradient(mode, _f, _tree())
    assert jax.tree.structure(grad) == jax.tree.structure(ref)
    assert grad.n is None and grad.d["c"] is None
    assert float(value) == float(_f(_tree()))
    tol = dict(rtol=1e-6) if type(mode) is FiniteDifference else dict(rtol=1e-12)
    np.testing.assert_allclose(grad.a, ref.a, **tol)
    np.testing.assert_allclose(grad.d["b"], ref.d["b"], **tol)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_filter_spec_zeroes_excluded_leaves(mode):
    spec = eqx.tree_at(lambda s: s.d["b"], jax.tree.map(lambda _: False, _tree()), True)
    grad = gradient(mode, _f, _tree(), spec)
    np.testing.assert_array_equal(grad.a, np.zeros(2))
    np.testing.assert_allclose(grad.d["b"], 9.0, rtol=1e-6)


@pytest.mark.parametrize("mode", [Reverse(), Forward(), FiniteDifference(rel_step=1e-3)],
                         ids=["reverse", "forward", "finite_difference"])
def test_hessian_kernel(mode):
    g = lambda x: x[0] ** 3 * x[1] ** 2 + jnp.sin(x[1])
    x = jnp.array([1.5, 0.7])
    np.testing.assert_allclose(hessian(mode, g, x), jax.hessian(g)(x), rtol=1e-5)


def test_second_order_finite_difference_needs_central():
    with pytest.raises(ValueError, match="central"):
        hessian(FiniteDifference(scheme="forward"), lambda x: jnp.sum(x ** 2),
                jnp.ones(2))


@pytest.mark.parametrize("scheme", ["forward", "backward"])
def test_one_sided_schemes(scheme):
    mode = FiniteDifference(rel_step=1e-7, scheme=scheme)
    grad = gradient(mode, _f, _tree())
    np.testing.assert_allclose(grad.a, [0.75, 3.0], rtol=1e-5)


# ── Unified market layer: every mode, same report ────────────────────


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_market_risk_agrees_with_reverse(mode):
    option, model, market = _option(), BlackScholesModel(), _market()
    ref = market_risk(option, model, market)
    risk = market_risk(option, model, market, mode=mode)
    assert risk.declared == ref.declared
    assert float(risk.price) == float(ref.price)
    _close(risk.spots["_default_"], ref.spots["_default_"], mode)
    _close(risk.dividends["_default_"], ref.dividends["_default_"], mode)
    _close(risk.surfaces["_default_"].vol, ref.surfaces["_default_"].vol, mode)
    _close(risk.curves["_default_"], ref.curves["_default_"], mode)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_market_gradient_same_pytree_zero_outside_declared(mode):
    option, model, market = _option(), BlackScholesModel(), _market()
    ref = market_gradient(option, model, market)
    grad = market_gradient(option, model, market, mode=mode)
    assert jax.tree.structure(grad) == jax.tree.structure(ref)
    np.testing.assert_array_equal(grad.curves.curves["DECOY"].discount_factors,
                                  np.zeros(11))
    np.testing.assert_array_equal(ref.curves.curves["DECOY"].discount_factors,
                                  np.zeros(11))
    # Modes compare by subtraction.
    diff = jax.tree.map(lambda a, b: jnp.max(jnp.abs(a - b)), grad, ref)
    assert max(float(x) for x in jax.tree.leaves(diff)) < 1e-6


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_named_greeks_agree_with_reverse(mode):
    option, model, market = _option(), _bs_model(), _market()
    _close(spot_delta(option, model, market, mode=mode),
           spot_delta(option, model, market), mode)
    _close(curve_pillar_deltas(option, BlackScholesModel(), market, mode=mode),
           curve_pillar_deltas(option, BlackScholesModel(), market), mode)
    _close(dual_delta(option, model, market, mode=mode),
           dual_delta(option, model, market), mode)
    ref, got = model_gradient(option, model, market), model_gradient(
        option, model, market, mode=mode)
    for field in ("vol", "rate", "dividend"):
        _close(getattr(got, field), getattr(ref, field), mode)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_market_greeks_agree_with_reverse(mode):
    option, model, market = _option(), _bs_model(), _market()
    ref = market_greeks(option, model, market)
    got = market_greeks(option, model, market, mode=mode)
    assert set(got) == set(ref)
    for name in ("price", "delta", "vega", "rho", "dividend_rho", "theta"):
        _close(got[name], ref[name], mode)


# ── Theta: the default rule, unchanged; explicit modes override it ───


def test_theta_default_pde_is_the_one_day_bump():
    option, model, market, cfg = _option(), _bs_model(), _market(), PDEConfig()
    dt = 1.0 / 365.0
    bumped = eqx.tree_at(lambda i: i.expiry, option, option.expiry - dt)

    def value(inst, dc=None):
        return price(inst, model, market, method="pde", config=cfg,
                     dynamic_config=dc).price

    # The default rule: a one-day bump, each price on its own grid.
    expected = (value(bumped) - value(option)) / dt
    assert float(theta(option, model, market, method="pde", config=cfg)) == float(expected)
    # The same formula as an explicit mode holds the grid at the base expiry.
    frozen = build_dynamic_config(option, model, market, method="pde", config=cfg)
    on_frozen = (value(bumped, frozen) - value(option, frozen)) / dt
    as_mode = theta(option, model, market, method="pde", config=cfg,
                    mode=FiniteDifference(rel_step=0.0, abs_step=dt, scheme="backward"))
    np.testing.assert_allclose(as_mode, on_frozen, rtol=1e-10)


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_pde_modes_agree_on_the_frozen_grid(mode):
    """On the PDE the non-reverse modes hold the grid at the base point, so
    every mode differentiates the same discrete function."""
    option, model, market, cfg = _option(), _bs_model(), _market(), PDEConfig()
    kw = dict(method="pde", config=cfg)
    np.testing.assert_allclose(spot_delta(option, model, market, mode=mode, **kw),
                               spot_delta(option, model, market, **kw), rtol=1e-6)
    np.testing.assert_allclose(model_gradient(option, model, market, mode=mode, **kw).vol,
                               model_gradient(option, model, market, **kw).vol, rtol=1e-6)
    np.testing.assert_allclose(theta(option, model, market, mode=mode, **kw),
                               theta(option, model, market, mode=Reverse(), **kw), rtol=1e-6)


def test_theta_explicit_reverse_on_analytic_matches_default():
    option, model, market = _option(), _bs_model(), _market()
    assert float(theta(option, model, market, mode=Reverse())) == float(
        theta(option, model, market))


# ── Scalar-argument greeks() ─────────────────────────────────────────


@pytest.mark.parametrize("mode", MODES, ids=MODE_IDS)
def test_scalar_greeks_agree_with_reverse(mode):
    option = _option()
    ref = greeks(black_scholes_price, option, *SCALAR_ARGS)
    got = greeks(black_scholes_price, option, *SCALAR_ARGS, mode=mode)
    first = ("price", "delta", "vega", "rho", "dividend_rho")
    for name in first:
        _close(got[name], ref[name], mode)
    second_tol = 1e-10 if type(mode) is Forward else 1e-5
    for name in ("gamma", "vanna", "volga"):
        np.testing.assert_allclose(got[name], ref[name], rtol=second_tol)
        np.testing.assert_allclose(
            greek(black_scholes_price, name, option, *SCALAR_ARGS, mode=mode),
            ref[name], rtol=second_tol)


def test_scalar_theta_none_bumps_and_modes_differentiate():
    option = _option()
    bumped = greeks(black_scholes_price, option, *SCALAR_ARGS)["theta"]
    exact = greeks(black_scholes_price, option, *SCALAR_ARGS, mode=Reverse())["theta"]
    forward = greeks(black_scholes_price, option, *SCALAR_ARGS, mode=Forward())["theta"]
    t = option.expiry
    expected_exact = -jax.grad(lambda T: black_scholes_price(
        eqx.tree_at(lambda i: i.expiry, option, T), *SCALAR_ARGS))(t)
    assert float(exact) == float(expected_exact)
    np.testing.assert_allclose(forward, exact, rtol=1e-12)
    assert abs(float(bumped) - float(exact)) > 1e-4  # one-day bump ≠ derivative


# ── Monte Carlo: common random numbers, and forward mode's limit ─────


MC = MCConfig(n_paths=4_000, n_steps=10)
KEY = jax.random.PRNGKey(0)


def test_mc_finite_difference_shares_the_key():
    option, model, market = _option(), _bs_model(), _market()
    pathwise = spot_delta(option, model, market, method="mc", config=MC, key=KEY)
    bumped = spot_delta(option, model, market, method="mc", config=MC, key=KEY,
                        mode=FiniteDifference(rel_step=1e-3))
    # Same paths for both bumps: the difference is the kink-crossing paths
    # within ±0.1 of the strike, not Monte Carlo noise (~1e-2 here).
    assert abs(float(bumped) - float(pathwise)) < 2e-3


def test_forward_through_diffrax_mc_raises_with_the_reason():
    with pytest.raises(TypeError, match="diffrax"):
        spot_delta(_option(), _bs_model(), _market(), method="mc", config=MC,
                   key=KEY, mode=Forward())


# ── JAX behaviour ────────────────────────────────────────────────────


@pytest.mark.parametrize("mode", [Reverse(), *MODES], ids=["reverse", *MODE_IDS])
def test_filter_jit_smoke(mode):
    option, model = _option(), BlackScholesModel()
    risk = eqx.filter_jit(lambda m: market_risk(option, model, m, mode=mode))(_market())
    assert np.isfinite(float(risk.spots["_default_"]))


@pytest.mark.parametrize("modes", [
    (FiniteDifference(batch_size=1), FiniteDifference(batch_size=None),
     FiniteDifference(batch_size=4)),
    (Forward(batch_size=None), Forward(batch_size=1), Forward(batch_size=4)),
], ids=["finite_difference", "forward"])
def test_batch_size_does_not_change_results(modes):
    option, model, market = _option(), BlackScholesModel(), _market()
    reports = [market_risk(option, model, market, mode=m) for m in modes]
    # vmap and lax.map compile the price differently, so prices may differ in
    # the last bit; a finite difference amplifies that by 1/h (~1e-11 here).
    for other in reports[1:]:
        np.testing.assert_allclose(other.curves["_default_"],
                                   reports[0].curves["_default_"], rtol=1e-9,
                                   atol=1e-12)
        np.testing.assert_allclose(other.surfaces["_default_"].vol,
                                   reports[0].surfaces["_default_"].vol, rtol=1e-9)
