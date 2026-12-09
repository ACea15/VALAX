"""``dynamic_config``: the PDE grid as a traced, never-differentiated input.

The grid used to be built inside every price from the inputs it placed
(spot, vol, expiry), so a bumped re-price solved on a different grid and a
finite difference measured the grid's own move. Passing the grid in — built
once at a base point (``build_dynamic_config``) or tailored — holds it fixed:

* at the base point it reproduces the price bit for bit;
* bumps on it converge to the autodiff derivative (they did not before:
  bumped gamma on the moving grid collapses as the bump shrinks);
* it is data, not configuration: it traces under ``jit`` and batches under
  ``vmap`` without recompiling;
* a route that would ignore it refuses it.

Every PDE recipe takes one: the equity and Heston recipes, and the short-rate
recipes (Hull-White, G2++, Cheyette one- and two-factor, exact-``y``
Cheyette), whose state grid is sized by the model's own volatility and mean
reversion.
"""

from __future__ import annotations

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tests.test_core.route_samples import (
    MARKET as SR_MARKET,
    SAMPLES,
    bermudan as sr_bermudan,
    caplet as sr_caplet,
    cheyette as sr_cheyette,
    cheyette2f as sr_cheyette2f,
    fixed_bond as sr_fixed_bond,
    g2pp as sr_g2pp,
    hw as sr_hw,
    swaption as sr_swaption,
)
from valax.core import MarketState, build_dynamic_config, price
from valax.core.binding import bind_model
from valax.core.pricing import available_methods
from valax.core.resolve import resolve
from valax.curves import DiscountCurve
from valax.instruments.options import (
    AmericanOption,
    DigitalOption,
    EquityBarrierOption,
    EuropeanOption,
)
from valax.instruments.rates import Swaption
from valax.models.black_scholes import BlackScholesModel
from valax.models.cheyette import CheyetteModel, CheyetteModel2F
from valax.models.g2pp import G2PPModel
from valax.models.heston import HestonModel
from valax.models.hull_white import HullWhiteModel
from valax.models.local_vol import LocalVolModel
from valax.pricing.analytic import black_scholes_price
from valax.pricing.pde import (
    PDEConfig,
    PDEConfig2D,
    PDEDynamicConfig,
    pde_dynamic_config,
    pde_price,
    pde_price_dispatch,
)
from valax.pricing.pde.cheyette import (
    cheyette_exact_dynamic_config,
    cheyette_exact_price,
)
from valax.pricing.pde.dispatch import _REGISTRY, check_dynamic_config, grid_builder
from valax.pricing.pde.grids import (
    Grid1D,
    Grid2D,
    uniform_linear_grid,
    uniform_log_spot_grid,
)
from valax.surfaces import SVIVolSurface

jax.config.update("jax_enable_x64", True)

REF = jnp.int32(739252)
CFG = PDEConfig(n_spot=300, n_time=200)
K, T = jnp.asarray(100.0), jnp.asarray(1.0)


def _market(spot=100.0, vol=0.2):
    days = jnp.arange(0, 21 * 365, 365, dtype=jnp.int32)
    curve = DiscountCurve(pillar_dates=REF + days,
                          discount_factors=jnp.exp(-0.03 * days / 365.0),
                          reference_date=REF, day_count="act_365")
    return MarketState.single_curve(curve, spot=jnp.asarray(spot), vol=jnp.asarray(vol))


def _with_spot(market, spot):
    return eqx.tree_at(lambda m: m.spots["_default_"], market, jnp.asarray(spot))


BS = BlackScholesModel(vol=jnp.asarray(0.2), rate=jnp.asarray(0.03),
                       dividend=jnp.asarray(0.0))


def _lv():
    exp = jnp.array([0.05, 0.5, 1.0, 2.0])
    surf = SVIVolSurface(expiries=exp, forwards=100.0 * jnp.exp(0.03 * exp),
                         a_vec=0.03 * exp, b_vec=0.1 * exp, rho_vec=jnp.full(4, -0.4),
                         m_vec=jnp.zeros(4), sigma_vec=jnp.full(4, 0.2))
    return LocalVolModel(surface=surf, rate=jnp.asarray(0.03), dividend=jnp.asarray(0.0))


HESTON = HestonModel(v0=jnp.asarray(0.04), kappa=jnp.asarray(1.5), theta=jnp.asarray(0.04),
                     xi=jnp.asarray(0.5), rho=jnp.asarray(-0.6), rate=jnp.asarray(0.03),
                     dividend=jnp.asarray(0.0))

ROUTES = {
    "european": (EuropeanOption(strike=K, expiry=T), BS, CFG),
    "american put": (AmericanOption(strike=K, expiry=T, is_call=False), BS, CFG),
    "digital": (DigitalOption(strike=K, expiry=T, payout=jnp.asarray(1.0)), BS, CFG),
    "up-and-out": (EquityBarrierOption(strike=K, expiry=T, barrier=jnp.asarray(150.0),
                                       is_up=True, is_knock_in=False), BS, CFG),
    "down-and-in": (EquityBarrierOption(strike=K, expiry=T, barrier=jnp.asarray(70.0),
                                        is_up=False, is_knock_in=True), BS, CFG),
    "local vol": (EuropeanOption(strike=K, expiry=T), _lv(), CFG),
    "heston": (EuropeanOption(strike=K, expiry=T), HESTON,
               PDEConfig2D(n_x=64, n_y=32, n_time=50)),
}


@pytest.mark.parametrize("name", list(ROUTES))
def test_frozen_at_the_base_point_reproduces_the_price(name):
    instrument, model, config = ROUTES[name]
    market = _market(spot=95.0)
    dc = build_dynamic_config(instrument, model, market, method="pde", config=config)
    assert isinstance(dc, PDEDynamicConfig) and dc.grid is not None
    plain = price(instrument, model, market, method="pde", config=config).price
    frozen = price(instrument, model, market, method="pde", config=config,
                   dynamic_config=dc).price
    assert float(frozen) == float(plain)


def test_knock_in_freezes_its_vanilla_leg_too():
    instrument, model, config = ROUTES["down-and-in"]
    dc = build_dynamic_config(instrument, model, _market(), method="pde", config=config)
    assert dc.vanilla_grid is not None
    out = build_dynamic_config(*ROUTES["up-and-out"][:2], _market(), method="pde",
                               config=CFG)
    assert out.vanilla_grid is None


def test_bumps_on_the_frozen_grid_converge_to_autodiff():
    """Gamma at spot 70: on the frozen grid the bump converges to autodiff;
    on a grid rebuilt per price it collapses (the grid re-centres on the bump)."""
    instrument, model, _ = ROUTES["european"]
    market = _market(spot=70.0)
    dc = build_dynamic_config(instrument, model, market, method="pde", config=CFG)

    def value(s, dynamic_config):
        return float(price(instrument, model, _with_spot(market, s), method="pde",
                           config=CFG, dynamic_config=dynamic_config).price)

    ad = float(jax.grad(jax.grad(lambda s: price(
        instrument, model, _with_spot(market, s), method="pde", config=CFG).price))(
        jnp.asarray(70.0)))
    h = 0.05
    frozen = (value(70 + h, dc) - 2 * value(70, dc) + value(70 - h, dc)) / h ** 2
    moving = (value(70 + h, None) - 2 * value(70, None) + value(70 - h, None)) / h ** 2
    np.testing.assert_allclose(frozen, ad, rtol=1e-4)
    assert abs(moving) < 0.2 * ad


def test_tailored_grid_with_a_node_on_the_strike():
    """Any increasing grid covering the spot is accepted; a node on the strike
    prices the call to the closed form."""
    instrument, model, _ = ROUTES["european"]
    dx = 8 * 0.2 / 300
    nodes = jnp.log(100.0) + dx * jnp.arange(-150, 150)       # ln K is node 150
    grid = Grid1D(nodes=nodes, n=300)
    value = price(instrument, model, _market(spot=103.0), method="pde", config=CFG,
                  dynamic_config=PDEDynamicConfig(grid=grid)).price
    exact = black_scholes_price(instrument, jnp.asarray(103.0), BS.vol, BS.rate, BS.dividend)
    np.testing.assert_allclose(float(value), float(exact), rtol=1e-4)


def test_kernel_takes_the_grid_directly():
    option = EuropeanOption(strike=K, expiry=T)
    args = (jnp.asarray(80.0), jnp.asarray(0.2), jnp.asarray(0.03), jnp.asarray(0.0))
    grid = uniform_log_spot_grid(args[0], args[1], T, n=CFG.n_spot, half_width=CFG.spot_range)
    assert float(pde_price(option, *args, CFG, grid=grid)) == float(pde_price(option, *args, CFG))


def test_dynamic_config_is_traced_data():
    """One compiled function prices a ladder of spots on one grid, under vmap."""
    instrument, model, _ = ROUTES["european"]
    market = _market()
    dc = build_dynamic_config(instrument, model, market, method="pde", config=CFG)

    @eqx.filter_jit
    def ladder(spots, dynamic_config):
        return eqx.filter_vmap(lambda s: price(
            instrument, model, _with_spot(market, s), method="pde", config=CFG,
            dynamic_config=dynamic_config).price)(spots)

    spots = jnp.array([95.0, 100.0, 105.0])
    batched = ladder(spots, dc)
    one_by_one = [price(instrument, model, _with_spot(market, s), method="pde",
                        config=CFG, dynamic_config=dc).price for s in spots]
    np.testing.assert_allclose(batched, jnp.stack(one_by_one), rtol=1e-12)


# ── What is refused ──────────────────────────────────────────────────


def test_a_grid_that_misses_the_spot_is_refused():
    instrument, model, _ = ROUTES["european"]
    grid = uniform_log_spot_grid(jnp.asarray(100.0), jnp.asarray(0.2), T, n=50,
                                 half_width=1.0)
    with pytest.raises(ValueError, match="does not cover"):
        price(instrument, model, _market(spot=200.0), method="pde", config=CFG,
              dynamic_config=PDEDynamicConfig(grid=grid))


def test_a_non_increasing_grid_is_refused():
    instrument, model, _ = ROUTES["european"]
    grid = Grid1D(nodes=jnp.array([4.7, 4.6, 4.5, 4.4]), n=4)
    with pytest.raises(ValueError, match="strictly increasing"):
        price(instrument, model, _market(), method="pde", config=CFG,
              dynamic_config=PDEDynamicConfig(grid=grid))


def test_a_barrier_grid_must_end_on_the_barrier():
    instrument, model, _ = ROUTES["up-and-out"]
    grid = uniform_linear_grid(jnp.log(50.0), jnp.log(140.0), n=100)   # barrier is 150
    with pytest.raises(ValueError, match="end on the barrier"):
        price(instrument, model, _market(), method="pde", config=CFG,
              dynamic_config=PDEDynamicConfig(grid=grid))


def test_heston_needs_a_two_dimensional_grid():
    instrument, model, config = ROUTES["heston"]
    grid = uniform_log_spot_grid(jnp.asarray(100.0), jnp.asarray(0.2), T, n=64,
                                 half_width=4.0)
    with pytest.raises(TypeError, match="Grid2D"):
        price(instrument, model, _market(), method="pde", config=config,
              dynamic_config=PDEDynamicConfig(grid=grid))


@pytest.mark.parametrize("method, extra", [
    ("analytic", {}), ("lattice", {}), ("mc", {"key": jax.random.PRNGKey(0)})])
def test_routes_without_a_grid_refuse_it(method, extra):
    instrument, model, _ = ROUTES["european"]
    dc = build_dynamic_config(instrument, model, _market(), method="pde", config=CFG)
    with pytest.raises(ValueError, match="dynamic_config"):
        price(instrument, model, _market(), method=method, dynamic_config=dc, **extra)


def test_a_recipe_that_builds_its_own_grid_refuses_it():
    """A recipe that does not name ``dynamic_config`` would ignore a grid."""
    def own_grid(*, instrument, model, config, spot):  # pragma: no cover
        raise AssertionError("never called")

    dc = PDEDynamicConfig(grid=uniform_linear_grid(jnp.asarray(-0.1), jnp.asarray(0.1), n=10))
    with pytest.raises(ValueError, match="builds its own grid"):
        check_dynamic_config(own_grid, dc, "own grid")
    check_dynamic_config(own_grid, None, "own grid")


def test_every_registered_recipe_takes_a_grid_and_can_build_it():
    """Each PDE recipe accepts a dynamic_config and has a builder for it."""
    from valax.pricing.pde.dispatch import accepts_dynamic_config

    for (instrument_cls, model_cls), recipe in _REGISTRY.items():
        assert accepts_dynamic_config(recipe), (instrument_cls, model_cls)
        assert grid_builder(instrument_cls, model_cls) is not None, (
            instrument_cls, model_cls)


def test_nothing_to_freeze_returns_none():
    instrument, model, _ = ROUTES["european"]
    assert build_dynamic_config(instrument, model, _market()) is None      # analytic
    assert build_dynamic_config(instrument, model, _market(), method="mc") is None


# ── Short-rate routes (Hull-White, G2++, Cheyette) ───────────────────

SHORT_RATE_MODELS = (HullWhiteModel, G2PPModel, CheyetteModel, CheyetteModel2F)
SR_CFG_1D = PDEConfig(n_spot=40, n_time=20)
SR_CFG_2D = PDEConfig2D(n_x=16, n_y=16, n_time=20)


def _sr_config(model_cls):
    return SR_CFG_2D if model_cls in (G2PPModel, CheyetteModel2F) else SR_CFG_1D


SHORT_RATE_ROUTES = sorted(
    ((i, m) for (i, m) in SAMPLES
     if m in SHORT_RATE_MODELS and "pde" in available_methods(i, m)),
    key=lambda im: (im[1].__name__, im[0].__name__),
)


@pytest.mark.parametrize(
    "instrument_cls, model_cls", SHORT_RATE_ROUTES,
    ids=[f"{i.__name__}-{m.__name__}" for i, m in SHORT_RATE_ROUTES],
)
def test_short_rate_frozen_at_the_base_point_reproduces_the_price(
    instrument_cls, model_cls
):
    sample = SAMPLES[(instrument_cls, model_cls)]()
    config = _sr_config(model_cls)
    dc = build_dynamic_config(sample.instrument, sample.model, SR_MARKET,
                              method="pde", config=config)
    two_d = model_cls in (G2PPModel, CheyetteModel2F)
    assert isinstance(dc.grid, Grid2D if two_d else Grid1D)
    plain = price(sample.instrument, sample.model, SR_MARKET, method="pde",
                  config=config).price
    frozen = price(sample.instrument, sample.model, SR_MARKET, method="pde",
                   config=config, dynamic_config=dc).price
    assert float(frozen) == float(plain)


@pytest.mark.parametrize("make", [sr_swaption, sr_caplet, sr_fixed_bond],
                         ids=["swaption", "caplet", "bond"])
def test_exact_y_cheyette_frozen_at_the_base_point_reproduces_the_price(make):
    instrument = make()
    model = bind_model(sr_cheyette(), instrument,
                       resolve(instrument, sr_cheyette(), SR_MARKET), SR_MARKET)
    config = PDEConfig2D(n_x=20, n_y=16, n_time=20)
    dc = cheyette_exact_dynamic_config(instrument, model, config)
    plain = cheyette_exact_price(instrument, model, config).price
    assert float(cheyette_exact_price(instrument, model, config, dc).price) == float(plain)


SR_BUMPED = {
    "hw swaption": (sr_swaption, sr_hw, PDEConfig(n_spot=200, n_time=100),
                    lambda m: m.volatility),
    "hw bermudan": (sr_bermudan, sr_hw, PDEConfig(n_spot=200, n_time=100),
                    lambda m: m.mean_reversion),
    "g2pp bermudan": (sr_bermudan, sr_g2pp, PDEConfig2D(n_x=40, n_y=40, n_time=50),
                      lambda m: m.volatility_x),
    "cheyette 2f swaption": (sr_swaption, sr_cheyette2f,
                             PDEConfig2D(n_x=40, n_y=40, n_time=50),
                             lambda m: m.volatility_1),
}


@pytest.mark.parametrize("name", list(SR_BUMPED))
def test_short_rate_bumps_on_the_frozen_grid_match_autodiff(name):
    """A central difference on the frozen grid is the derivative autodiff
    takes (the grid's width is detached); rebuilding the grid per price adds
    the grid's own move, measured at 1e-5 to 3e-3 relative on these routes."""
    make, make_model, config, where = SR_BUMPED[name]
    instrument, model = make(), make_model()
    base = where(model)

    def value(scale, dynamic_config=None):
        bumped = eqx.tree_at(where, model, base * scale)
        return price(instrument, bumped, SR_MARKET, method="pde", config=config,
                     dynamic_config=dynamic_config).price

    dc = build_dynamic_config(instrument, model, SR_MARKET, method="pde", config=config)
    ad = float(jax.grad(value)(jnp.asarray(1.0)))
    h = 1e-5
    fd = (float(value(1 + h, dc)) - float(value(1 - h, dc))) / (2 * h)
    np.testing.assert_allclose(fd, ad, rtol=1e-7)


def test_short_rate_grid_must_contain_the_origin():
    sample = SAMPLES[(Swaption, HullWhiteModel)]()
    grid = uniform_linear_grid(jnp.asarray(0.01), jnp.asarray(0.1), n=40)
    with pytest.raises(ValueError, match="does not cover"):
        price(sample.instrument, sample.model, SR_MARKET, method="pde",
              config=SR_CFG_1D, dynamic_config=PDEDynamicConfig(grid=grid))


def test_short_rate_grid_must_match_the_dimension():
    hw_sample = SAMPLES[(Swaption, HullWhiteModel)]()
    g2_sample = SAMPLES[(Swaption, G2PPModel)]()
    one_d = build_dynamic_config(hw_sample.instrument, hw_sample.model, SR_MARKET,
                                 method="pde", config=SR_CFG_1D)
    two_d = build_dynamic_config(g2_sample.instrument, g2_sample.model, SR_MARKET,
                                 method="pde", config=SR_CFG_2D)
    with pytest.raises(TypeError, match="Grid1D"):
        price(hw_sample.instrument, hw_sample.model, SR_MARKET, method="pde",
              config=SR_CFG_1D, dynamic_config=two_d)
    with pytest.raises(TypeError, match="Grid2D"):
        price(g2_sample.instrument, g2_sample.model, SR_MARKET, method="pde",
              config=SR_CFG_2D, dynamic_config=one_d)


def test_short_rate_dynamic_config_is_traced_data():
    """A vol ladder on one fixed grid, batched under vmap in one compile."""
    sample = SAMPLES[(Swaption, HullWhiteModel)]()
    dc = build_dynamic_config(sample.instrument, sample.model, SR_MARKET,
                              method="pde", config=SR_CFG_1D)

    def one(vol, dynamic_config):
        model = eqx.tree_at(lambda m: m.volatility, sample.model,
                            jnp.full_like(sample.model.volatility, vol))
        return price(sample.instrument, model, SR_MARKET, method="pde",
                     config=SR_CFG_1D, dynamic_config=dynamic_config).price

    vols = jnp.array([0.008, 0.01, 0.012])
    batched = eqx.filter_jit(eqx.filter_vmap(one, in_axes=(0, None)))(vols, dc)
    np.testing.assert_allclose(batched, jnp.stack([one(v, dc) for v in vols]),
                               rtol=1e-12)


def test_dispatch_level_matches_the_route():
    instrument, model, config = ROUTES["american put"]
    dc = pde_dynamic_config(instrument, model, config, spot=jnp.asarray(100.0))
    a = pde_price_dispatch(instrument, model, config, dc, spot=jnp.asarray(100.0)).price
    b = price(instrument, model, _market(), method="pde", config=config,
              dynamic_config=dc).price
    assert float(a) == float(b)
