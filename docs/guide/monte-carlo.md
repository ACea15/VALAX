# Monte Carlo Pricing

VALAX provides a three-layer Monte Carlo stack:

1. **Path generators** — low-level SDE simulators, built on
   [diffrax](https://docs.kidger.site/diffrax/).
2. **Payoff functions** — path → cashflow transformers, written for
   pathwise differentiability (`jax.grad` friendly).
3. **Unified dispatcher** — a single `mc_price_dispatch(instrument, model, ...)`
   entry point backed by an `(instrument, model)` → recipe registry. This
   is the preferred user-facing API.

For the mathematical framework (risk-neutral expectation, SDE discretization,
pathwise vs. likelihood-ratio Greeks, variance reduction), see
[Models & Theory §5.3](../theory/pricing-methods.md#53-monte-carlo-simulation).

## 1. Quick start: the dispatcher

```python
import jax, jax.numpy as jnp
from valax.instruments import EuropeanOption
from valax.models import BlackScholesModel
from valax.pricing.mc import mc_price_dispatch, MCConfig

option = EuropeanOption(
    strike=jnp.array(100.0), expiry=jnp.array(1.0), is_call=True,
)
model = BlackScholesModel(
    vol=jnp.array(0.20), rate=jnp.array(0.05), dividend=jnp.array(0.02),
)

result = mc_price_dispatch(
    option, model,
    config=MCConfig(n_paths=100_000, n_steps=100),
    key=jax.random.PRNGKey(42),
    spot=jnp.array(100.0),
)

print(f"Price:  {float(result.price):.4f}")
print(f"StdErr: {float(result.stderr):.4f}")
print(f"Paths:  {result.n_paths}")
```

`mc_price_dispatch` looks up the recipe for `(type(option), type(model))`,
runs path generation + payoff + discounting, and returns an `MCResult`
(`price`, `stderr`, `n_paths`). Use `float(result)` as a shortcut for
`float(result.price)`.

VALAX ships a broad set of built-in recipes spanning equity (GBM / Heston /
local-vol / SLV), rates (LMM and the Hull-White / G2++ / Cheyette short-rate
models), and multi-asset (`MultiAssetGBMModel`) pricing. Which instrument has
a recipe under which model is the *MC* column of the
[coverage matrix](../applications/instrument-pricing.md#coverage-matrix); the
built-in recipe list is in the [API reference](../api/pricing.md#built-in-recipes).

To swap the model, just pass a different one:

```python
from valax.models import HestonModel

heston = HestonModel(
    v0=jnp.array(0.04), kappa=jnp.array(2.0), theta=jnp.array(0.04),
    xi=jnp.array(0.3), rho=jnp.array(-0.7),
    rate=jnp.array(0.05), dividend=jnp.array(0.02),
)
result = mc_price_dispatch(
    option, heston,
    config=MCConfig(n_paths=20_000, n_steps=100),
    key=jax.random.PRNGKey(1),
    spot=jnp.array(100.0),
)
```

The same `EuropeanOption` works with BSM or Heston because both models
have a registered recipe for it. To see what's available:

```python
from valax.pricing.mc import registered_recipes

for instr, model in registered_recipes():
    print(f"  ({instr}, {model})")
```

## 2. Recipes by model family

**What the MC engine covers** — which instruments have a recipe, under which
models, and which are planned — is stated once, in the *MC* and *`price()`
routes* columns of the
[coverage matrix](../applications/instrument-pricing.md#coverage-matrix)
(checked against the recipe registry by `tests/test_docs/test_price_routes.py`;
planned recipes link to their roadmap item). This section documents the
engine-specific behaviour of the shipped recipes only.

### Equity (single and multi-asset)

The single-asset recipes run under `BlackScholesModel`, `HestonModel`,
`LocalVolModel` and `SLVModel`; the multi-asset ones under
`MultiAssetGBMModel`.

| Instrument | Recipe notes |
|-----------|---|
| `AsianOption` | Arithmetic + geometric averaging |
| `EquityBarrierOption` | KI/KO with sigmoid smoothing; LV/SLV is the canonical model when smile shape at the barrier matters |
| `LookbackOption` | Floating + fixed strike |
| `VarianceSwap` | Realized variance from log-returns |
| `SpreadOption` | Validates Margrabe (K=0) and Kirk (K≠0) analytical |
| `WorstOfBasketOption` | 2+ asset basket; cross-asset correlation Greeks via `jax.grad` |

### Rates (LMM)

| Instrument | Recipe notes |
|-----------|---|
| `Caplet` | Period = one forward period of the tenor grid |
| `Cap` | Every caplet period on the grid |
| `Swaption` (European) | Swap periods = consecutive grid periods from expiry |
| `BermudanSwaption` | Longstaff-Schwartz, `stderr = 0.0` sentinel; exercise dates on the grid, swap ends at the last tenor date |

### LMM through `price()`

The `LMMModel` is **curve-free**, like the short-rate models: it holds the
tenor grid \(T_0 < \dots < T_N\), the forward volatilities and the
correlation, and `price()` binds its initial curve from the `MarketState` —
the trade's discount curve, or the one named by `curve_id`
([D18](../architecture/calibration-pricing-risk.md#3-decisions)). The
initial forwards \(F_i(0)\) and \(P(0, T_0)\) are read from that curve, so
curve risk lands on the market. The recipe maps the trade onto the grid from
its **dates**: forward \(i\) covers \([T_i, T_{i+1}]\) and fixes at \(T_i\),
and the Euler grid spreads `MCConfig.n_steps` over the \(N + 1\) grid
segments:

```python
import jax

jax.config.update("jax_enable_x64", True)

import equinox as eqx
import jax.numpy as jnp

from valax.core import MarketState, price
from valax.curves import DiscountCurve
from valax.dates import ymd_to_ordinal
from valax.greeks import market_risk
from valax.instruments.rates import BermudanSwaption, Caplet, Swaption
from valax.models.lmm import ExponentialCorrelation, LMMModel, PiecewiseConstantVol
from valax.pricing.mc import MCConfig

REF = jnp.int32(int(ymd_to_ordinal(2026, 1, 2)))
days = jnp.arange(0, 11 * 365, 365, dtype=jnp.int32)
curve = DiscountCurve(pillar_dates=REF + days,
                      discount_factors=jnp.exp(-0.035 * days / 365.0),
                      reference_date=REF, day_count="act_365")
market = MarketState.single_curve(curve)

# The model: an annual tenor grid T_0..T_5, flat 20% forward vols, no curve.
tenor = REF + jnp.arange(1, 7, dtype=jnp.int32) * 365
lmm = LMMModel(
    tenor_dates=tenor,
    vol_structure=PiecewiseConstantVol(vols=jnp.full((5, 5), 0.20)),
    corr_structure=ExponentialCorrelation(beta=jnp.array(0.1)),
)

# Trades whose periods are periods of that grid, in the curve's day count.
caplet = Caplet(fixing_date=tenor[1], start_date=tenor[1], end_date=tenor[2],
                strike=jnp.array(0.035), notional=jnp.array(1e6),
                day_count="act_365")
payer = Swaption(expiry_date=tenor[1], fixed_dates=tenor[2:],
                 strike=jnp.array(0.035), notional=jnp.array(1e6),
                 day_count="act_365")
bermudan = BermudanSwaption(exercise_dates=tenor[1:5], fixed_dates=tenor[2:],
                            strike=jnp.array(0.035), notional=jnp.array(1e6),
                            day_count="act_365")

cfg = MCConfig(n_paths=50_000, n_steps=60)   # 10 steps per grid segment
key = jax.random.PRNGKey(0)
price(caplet, lmm, market, config=cfg, key=key)     #  3,889.90 ± 28.48
price(payer, lmm, market, config=cfg, key=key)      # 13,924.19 ± 99.17
price(bermudan, lmm, market, config=cfg, key=key)   # 16,541.18 (stderr 0)

risk = market_risk(payer, lmm, market, config=cfg, key=key)
risk.curves["_default_"][:7]    # ∂V/∂P(0, t) per pillar, on the market curve
# [0, 184, 582,776, -15,925, -21,462, -24,859, -586,942]

npv = eqx.filter_jit(lambda t: price(t, lmm, market, config=cfg, key=key).price)
npv(payer)                      # 13,924.19 — the trade as a traced argument
```

Three rules keep the mapping honest:

- **Periods must be grid periods.** A trade date off `tenor_dates` raises a
  `ValueError` when the dates are concrete and gives a **NaN** price under
  `jit`, where they are traced. Build the model's grid from the trade's
  schedule. A caplet's `fixing_date` lag is not modelled: forward \(i\) fixes
  at \(T_i\).
- **One accrual convention.** The trade's `day_count` must equal the bound
  curve's — the recipe uses one accrual per period for both the forward
  definition and the payoff — or `price()` raises.
- **Single-curve.** The LMM has no tenor-basis overlay, so a trade naming a
  distinct `forward_id` is refused, not priced off the discount curve.

The pre-D18 recipe arguments (`forward_index(es)`, `tau(s)`,
`exercise_indices`, `n_steps_per_period`) still override the mapping in a
direct `mc_price_dispatch` call on a bound model. There is no LMM
calibrator yet (see the [calibration register](../applications/calibration-register.md#lmm)).

### Fixed income (stochastic rates)

Fixed- and floating-rate bonds have recipes under all four short-rate models
(Hull-White, G2++, Cheyette 1F / 2F); callable and puttable bonds under
Hull-White only, with an analytic affine continuation value.

Callable and puttable bonds do **not** need a Longstaff-Schwartz regression:
Hull-White zero-coupon bonds are affine in the short rate, so the continuation
value of the bullet remainder is available in closed form at every exercise
date. The policy is myopic across multiple exercise dates (it ignores the
option value of deferring), which makes the MC price an upper bound on the
trinomial-tree price — see
`tests/test_mc/test_hull_white_recipes.py::TestTreeTriangulation`.

### Multi-factor short-rate (G2++, Cheyette)

Beyond Hull-White, the MC dispatcher also prices under the two-factor **G2++** and
the quasi-Gaussian **Cheyette** (1F / 2F) short-rate models via exact-conditional
path generators (`generate_g2pp_paths` and the Cheyette path generators). The
recipe sets differ per model — e.g. European swaptions under G2++ and Cheyette 1F,
caplets/caps under Cheyette 1F only, CMS-spread swaps under G2++ and Cheyette 2F —
so read the per-model routes off the
[coverage matrix](../applications/instrument-pricing.md#interest-rate-derivatives).
See [API: Pricing](../api/pricing.md#built-in-recipes) for the registered recipe
list and the [Calibration](calibration.md) guide for fitting these models.

### Time-dependent volatility

All four short-rate path generators accept piecewise-constant volatility
buckets (`volatility` + `volatility_times` on `HullWhiteModel` /
`CheyetteModel`; `volatility_x` + `volatility_ratio` on `G2PPModel`;
`volatility_1` + `volatility_ratio` on `CheyetteModel2F`). The time grid is
uniform; each step's randomness is built from the exact integral of the
volatility over that step, so a step straddling a bucket breakpoint carries
the right variance (maths:
[Time-Dependent Volatility](../theory/time-dependent-volatility.md)):

| Model | Per-step scheme with \(\sigma(t)\) | Exact in the state? |
|---|---|---|
| `HullWhiteModel` | exact conditional variance `hw_state_variance(model, t_i, t_{i+1})` | yes, at any step size |
| `G2PPModel` | per-step Cholesky of the exact \(2\times2\) conditional covariance `g2pp_state_covariance` | yes, at any step size |
| `CheyetteModel` | local vol frozen per step at \(\sigma_{\text{step}}(1 + \beta x)\), \(\sigma_{\text{step}}^2\) = exact step average of \(\sigma^2\) (`cheyette_mean_variance_rate`) | only at \(\beta = 0\) |
| `CheyetteModel2F` | same, with the exact step averages of \(\sigma_1^2, \sigma_2^2, \rho\sigma_1\sigma_2\) (`cheyette_mean_variance_rates_2f`) | only at \(\beta_i = 0\) |

A one-bucket model runs the original constant-parameter code.

**The time grid.** Every Hull-White, G2++ and Cheyette (1F and 2F) recipe
takes its step count from `MCConfig.n_steps` (Phase 4,
[D15](../architecture/calibration-pricing-risk.md#3-decisions); before, it
was a recipe keyword fixed at 100 that `price()` could not forward, so
`MCConfig(n_steps=4)` and `MCConfig(n_steps=400)` gave bit-identical prices).
Through `valax.price(..., method="mc")` with `config=None` the pair's default
`MCConfig(n_paths=100_000, n_steps=100)` applies and is recorded on
`PricingResult.config`; the former 100-step prices are reproduced bit for bit
(`tests/test_mc/test_short_rate_mc_steps.py`). A direct call to
`mc_price_dispatch` may still pass `n_steps=` as an explicit override.

!!! note "Events snap to the uniform grid"
    The grid is uniform on `[0, T]` (`T` a recipe keyword, defaulting per
    instrument — the last payment date for bonds, the option expiry for a
    swaption); it is not built from the event dates. Every event — coupon,
    fixing, payment, expiry, exercise — is snapped to the *nearest* step by
    rounding `t · n_steps / T`, so an event that does not sit on the grid is
    valued at a shifted time. Choose `n_steps` so the event dates are
    multiples of `T / n_steps` where that matters; placing events on the grid
    is on the [roadmap](../roadmap.md#unified-calibration-pricing-and-risk).

### Multi-curve: OIS discounting with a separate projection curve

The Hull-White and G2++ rates recipes take two optional market arguments,
`discount_curve` and `forward_curve`:

```python
result = mc_price_dispatch(
    frn, hw_model, MCConfig(n_paths=100_000, n_steps=100), key,
    discount_curve=ois,          # collateral / OIS discounting
    forward_curve=sofr_3m,       # tenor curve the coupons project off
)
```

Through the unified front door the instrument names its own curves and
`price(...)` binds them for you:

```python
frn = FloatingRateBond(..., discount_id="USD.SOFR.OIS", forward_id="USD.LIBOR.3M")
market = MarketState(
    curves=CurveGraph(curves={"USD.SOFR.OIS": ois, "USD.LIBOR.3M": sofr_3m})
)
result = price(frn, hw_model, market, method="mc", config=config, key=key)
```

`hw_model` is curve-free (`initial_curve=None`) in both calls. Discounting is
honoured by **binding** the exact-fit model to the trade's discount curve —
`price()` binds it from the `MarketState` (and refuses a pre-bound model); a
recipe called directly fills an unbound model from `discount_curve` and never
re-fits a bound one. Projection is the **frozen tenor-basis overlay**, applied
per model type (Hull–White and G2++; Cheyette raises on a distinct projection
curve) — see
[Multi-Curve Short Rates](../theory/multi-curve-short-rate.md) for the
derivation and for the one thing it cannot price (basis volatility). Path-wise,
a floating coupon becomes \(b_i \hat D(0, T_{i-1}) - \hat D(0, T_i)\), whose
expectation is the analytic dual-curve leg; with every \(b_i = 1\) the sum
telescopes back to the par-at-reset identity above, so single-curve prices are
unchanged bit-for-bit.

Both arguments default to `None`. The G2++ CMS-spread recipe rebuilds its par
swap rates from the model's own bond strip and therefore **raises** on a
distinct projection curve rather than silently ignoring it.

### FX / Inflation / Credit

No MC recipe ships for these asset classes yet. The planned ones are the 🟡
cells of the matrix's MC column, each linked to the roadmap item that records
its blocker (FX vanilla / barrier: `generate_gbm_paths` with drift
\(r_d - r_f\); quanto / TARF: correlated FX + asset paths; inflation:
Jarrow-Yildirim; credit: hazard-rate and copula simulation).

## 3. Path generators (low-level)

Each generator returns a fixed-shape JAX array (or a tuple of arrays)
so the whole pipeline remains `jax.jit` / `jax.vmap` friendly.

| Function | Model | Output shape |
|----------|-------|--------------|
| `generate_gbm_paths(model, spot, T, n_steps, n_paths, key)` | `BlackScholesModel` | `(n_paths, n_steps+1)` |
| `generate_heston_paths(model, spot, T, n_steps, n_paths, key)` | `HestonModel` | `(paths, variances)` each `(n_paths, n_steps+1)` |
| `generate_sabr_paths(model, forward, T, n_steps, n_paths, key)` | `SABRModel` | `(forwards, vols)` each `(n_paths, n_steps+1)` |
| `generate_lmm_paths(model, n_steps_per_period, n_paths, key)` | `LMMModel` | `LMMPathResult` with `forwards_at_fixing`, `forwards_at_tenors`, `discount_factors` |
| `generate_correlated_gbm_paths(model, spots, T, n_steps, n_paths, key)` | `MultiAssetGBMModel` | `(n_paths, n_steps+1, n_assets)` |
| `generate_local_vol_paths(model, spot, T, n_steps, n_paths, key)` | `LocalVolModel` | `(n_paths, n_steps+1)` |
| `generate_slv_paths(model, spot, T, n_steps, n_paths, key)` | `SLVModel` | `(spot_paths, var_paths)` each `(n_paths, n_steps+1)` |

#### Seeing it: what three generators produce

Twenty thousand paths from three generators. The shaded bands are the 5–95%
and 25–75% quantiles across all paths, and a dozen individual paths are drawn
on top:

- **GBM spot** fans out lognormally: the band widens like $\sqrt{t}$ and is
  skewed upward.
- **Heston variance**, shown as $\sqrt{v_t}$ in vol points, with the Feller
  condition violated ($2\kappa\theta = 0.08 < \xi^2 = 0.49$). Within half a
  year the *median* vol falls from 20% to about 5% even though the long-run
  level $\theta$ is a 20% vol: the variance distribution piles up near zero
  with a long upper tail. Many paths are pinned at zero variance for long
  stretches (37% of them at the horizon here), which is the regime the QE
  scheme is built to sample without bias.
- **Hull–White short rate**, sampled exactly: a Gaussian band that stops
  widening as mean reversion takes hold, and a rate that goes negative on
  some paths.

Each panel also checks the property that makes the paths usable for pricing:
discounted spot (GBM, Heston) and the money-market deflator (Hull–White)
average back to today's spot and discount factor, to within Monte Carlo
error.

```python exec="on" html="on" source="tabbed-right" title="sample_paths_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, TEAL, cached, n, render


@cached
def sample_paths(n_paths, n_steps):
    import jax
    import jax.numpy as jnp

    from valax.curves import flat_curve
    from valax.models import BlackScholesModel, HestonModel
    from valax.models.hull_white import HullWhiteModel
    from valax.pricing.mc import generate_gbm_paths, generate_heston_paths, generate_hull_white_paths

    k_gbm, k_heston, k_hw = jax.random.split(jax.random.PRNGKey(1), 3)
    spot, r, T = jnp.array(100.0), jnp.array(0.03), jnp.array(2.0)

    gbm = generate_gbm_paths(BlackScholesModel(vol=jnp.array(0.25), rate=r, dividend=jnp.array(0.0)),
                             spot, T, n_steps, n_paths, k_gbm)
    heston = HestonModel(v0=jnp.array(0.04), kappa=jnp.array(1.0), theta=jnp.array(0.04),
                         xi=jnp.array(0.7), rho=jnp.array(-0.7), rate=r, dividend=jnp.array(0.0))
    S, v = generate_heston_paths(heston, spot, T, n_steps, n_paths, k_heston)
    hw = HullWhiteModel(mean_reversion=jnp.array(0.05), volatility=jnp.array(0.01),
                        initial_curve=flat_curve(0.03))
    rates = generate_hull_white_paths(hw, 10.0, n_steps, n_paths, k_hw)

    q = jnp.array([0.05, 0.25, 0.5, 0.75, 0.95])
    bands = lambda x: jnp.quantile(x, q, axis=0)
    deflate = jnp.exp(-r * T)
    return dict(
        t2=jnp.linspace(0.0, 2.0, n_steps + 1), t10=jnp.linspace(0.0, 10.0, n_steps + 1),
        gbm=bands(gbm), gbm_paths=gbm[:12],
        vol=bands(100 * jnp.sqrt(v)), vol_paths=100 * jnp.sqrt(v[:12]),
        rate=bands(100 * rates.short_rates), rate_paths=100 * rates.short_rates[:12],
        stuck=jnp.mean(v[:, -1] < 1e-4),
        # martingale checks: (sample mean, its standard error, exact value)
        mart={"GBM": (jnp.mean(gbm[:, -1]) * deflate, jnp.std(gbm[:, -1]) * deflate / n_paths ** 0.5, spot),
              "Heston": (jnp.mean(S[:, -1]) * deflate, jnp.std(S[:, -1]) * deflate / n_paths ** 0.5, spot),
              "Hull-White": (jnp.mean(jnp.exp(rates.log_discount_factors[:, -1])),
                             jnp.std(jnp.exp(rates.log_discount_factors[:, -1])) / n_paths ** 0.5,
                             jnp.exp(-0.03 * 10.0))},
    )


d = sample_paths(n(20_000, 4_000), 120)
# Self-checks: every generator is a martingale under its numeraire, within 3 standard errors.
for name, (mean, se, exact) in d["mart"].items():
    assert abs(mean - exact) < 3 * se, (name, mean, exact, se)

fig = make_subplots(rows=1, cols=3, horizontal_spacing=0.07,
                    subplot_titles=["GBM spot", "Heston √v (vol %)", "Hull–White short rate (%)"])
panels = ((1, "t2", "gbm", ACCENT), (2, "t2", "vol", BLUE), (3, "t10", "rate", TEAL))
for col, tkey, key, color in panels:
    t, b = d[tkey], d[key]
    for lo, hi, alpha in ((0, 4, 0.15), (1, 3, 0.3)):
        fig.add_scatter(x=np.r_[t, t[::-1]], y=np.r_[b[hi], b[lo][::-1]], fill="toself",
                        fillcolor=color, opacity=alpha, line=dict(width=0), hoverinfo="skip",
                        showlegend=False, row=1, col=col)
    for path in d[f"{key}_paths"]:
        fig.add_scatter(x=t, y=path, line=dict(color="white", width=0.7), opacity=0.35,
                        hoverinfo="skip", showlegend=False, row=1, col=col)
    fig.add_scatter(x=t, y=b[2], line=dict(color=color, width=2.5), name="median",
                    showlegend=False, row=1, col=col)
    fig.update_xaxes(title_text="time (years)", row=1, col=col)
fig.add_hline(y=0, line=dict(color="rgba(255,255,255,0.3)", dash="dot"), row=1, col=3)
print(render(fig, height=420))
```

### Geometric Brownian Motion

$$dS = (r - q) S\, dt + \sigma S\, dW$$

```python
from valax.pricing.mc import generate_gbm_paths

paths = generate_gbm_paths(
    model=bs_model,
    spot=jnp.array(100.0),
    T=1.0,
    n_steps=100,
    n_paths=50_000,
    key=jax.random.PRNGKey(0),
)
# paths.shape == (50_000, 101); paths[:, 0] == 100.0
```

### Heston

$$dS = (r - q) S\, dt + \sqrt{V} S\, dW_1, \quad dV = \kappa(\theta - V) dt + \xi \sqrt{V}\, dW_2, \quad \langle dW_1, dW_2 \rangle = \rho\, dt$$

```python
from valax.pricing.mc import generate_heston_paths

spot_paths, var_paths = generate_heston_paths(
    heston_model,
    spot=jnp.array(100.0),
    T=1.0, n_steps=100, n_paths=50_000,
    key=jax.random.PRNGKey(0),
)
```

See [theory §2.4](../theory/stochastic-models.md#24-heston-stochastic-volatility) for the
Feller condition and numerical caveats near the variance boundary.

### Local volatility

$$dS = (r - q) S\, dt + \sigma_{\text{loc}}(S, t)\, S\, dW$$

where $\sigma_{\text{loc}}$ is recomputed from a calibrated implied-vol surface
at every path step via Gatheral's IV-space Dupire formula (see
[theory §4.4](../theory/volatility.md#44-local-volatility-dupire)). The model itself
carries no precomputed grid; autodiff flows from MC prices straight into the
surface parameters.

```python
import jax, jax.numpy as jnp
from valax.surfaces import calibrate_svi_surface
from valax.models import LocalVolModel
from valax.pricing.mc import generate_local_vol_paths

# 1. Build (or calibrate) an implied-vol surface
svi = calibrate_svi_surface(
    strikes_per_expiry=[...],     # market data
    market_vols_per_expiry=[...],
    forwards=jnp.array([...]),
    expiries=jnp.array([...]),
).check().value                   # a CalibrationResult; .value is the surface

# 2. Wrap it in a LocalVolModel
model = LocalVolModel.from_flat_rate(svi, rate=0.03, dividend=0.01)

# 3. Simulate
paths = generate_local_vol_paths(
    model,
    spot=jnp.array(100.0),
    T=1.0, n_steps=500, n_paths=100_000,
    key=jax.random.PRNGKey(0),
)
# paths.shape == (100_000, 501); paths[:, 0] == 100.0
```

**Scheme.** `jax.lax.scan` over time with log-Euler and Itô correction:
$\ln S_{t_{n+1}} = \ln S_{t_n} + (r - q - \tfrac{1}{2}\sigma_n^2)\,\Delta t + \sigma_n\sqrt{\Delta t}\,Z_n$,
where $\sigma_n = \sigma_{\text{loc}}\!\big(S_{t_n},\,t_n + \tfrac{1}{2}\Delta t\big)$ —
**midpoint in time**, *not* left endpoint. The midpoint convention avoids
querying Dupire at $T = 0$ (where the $1/w$ terms in the denominator
diverge) and gives a better weak-error constant than left-endpoint Euler.

**Scheme selection.** `generate_local_vol_paths` exposes a
`scheme=` kwarg (forwarded as `lv_scheme=` through the unified
dispatcher) with two options:

| Scheme | Weak order | Strong order | Per-step cost | When to use |
|---|:---:|:---:|:---:|---|
| `"midpoint_euler"` (default) | 1 | 0.5 | 1× | Vanilla / smile pricing, SLV calibration — the typical case |
| `"milstein"` (opt-in) | 1 | 1.0 | ~2× | Realized-variance pricing, path-statistics analysis, any payoff sensitive to *strong* (path-wise) accuracy |

Empirically, both schemes give indistinguishable vanilla-reprice
accuracy at typical MC budgets (the noise floor dominates the
constant-factor improvement). The default is Euler because it is
cheaper for no measurable accuracy loss on the common case. See the
[`generate_local_vol_paths`](../api/pricing.md#valax.pricing.mc.generate_local_vol_paths)
module docstring for the full empirical sweep and
[theory §4.4](../theory/volatility.md#44-local-volatility-dupire) for the weak-
vs strong-order discussion.

**Surface choice.** `SVIVolSurface` is the recommended Dupire input —
closed-form $w(k, T)$ gives exact derivatives via `jax.grad`. `SABRVolSurface`
and `GridVolSurface` also satisfy the protocol but typically give noisier
local-vol estimates at extreme strikes.

**Guard against unusable wings.** A path can wander where the surface is not
a usable model — on a Hagan SABR smile, `k = log(K/F) ≈ −14` returns NaN —
and one NaN path makes the whole price NaN. `generate_local_vol_paths`
therefore evaluates Dupire through
[`guarded_local_vol`](../api/pricing.md#valax.pricing.analytic.guarded_local_vol)
with the default
[`LocalVolGuard`](../api/pricing.md#valax.pricing.analytic.LocalVolGuard):

1. the query is clamped to $|k| \le 8\sqrt{w(0, T)}$ (eight ATM
   total-implied standard deviations) — local vol is flat in $k$ beyond;
2. a non-positive Gatheral denominator (butterfly arbitrage) or a non-finite
   term falls back to the implied variance $w(k, T)/T$ at the clamped point;
3. the local variance is clipped to $[10^{-8},\ 25\, w(0, T)/T]$.

Inside the domain, on an arbitrage-free surface, the guarded value *is*
Dupire; every branch is a double-`where`, so gradients w.r.t. surface
parameters stay finite. On example 17's SABR market the reported repro
(20 000 paths × 48 steps) goes from NaN to a 1Y ATM call of 11.855, against
11.857 with hand-clamped wings. Pass `guard=None` (or a custom
`LocalVolGuard`) to change it; raw Dupire's NaN is then the arbitrage
diagnostic.

**Dupire-consistency gate.** SVI → Dupire → LV MC reprices the input vanilla
IV grid to < 20 bp absolute IV (4 seeds × 100k paths × 500 steps; see
`tests/test_pricing/test_local_vol_paths.py::TestDupireConsistency`).
The headline gate to remember: a typical LV MC budget gives you smile
reprice accuracy of a few tens of basis points, not single-digit.

### Stochastic-local volatility

$$
\begin{aligned}
\frac{dS_t}{S_t} &= (r - q)\,dt \;+\; L(k_t, t)\,\sqrt{V_t}\,dW_1, \\
dV_t &= \kappa(\theta - V_t)\,dt \;+\; \xi\,\sqrt{V_t}\,dW_2, \\
\langle dW_1, dW_2 \rangle &= \rho\,dt, \qquad k_t = \log(S_t / F(t)).
\end{aligned}
$$

SLV combines Heston's stochastic-volatility backbone with a calibrated
deterministic leverage function `L(k, t)` chosen so that the SLV
marginals reproduce a target implied-vol surface by Markovian
projection. It is the industry standard for exotic equity options
where (i) vanillas must reprice exactly **and** (ii) the payoff is
sensitive to how the smile evolves forward in time — autocallables,
forward-starting options, cliquets, vol-of-vol payoffs.

```python
import jax, jax.numpy as jnp
from valax.calibration import calibrate_slv_leverage
from valax.models import SLVModel
from valax.pricing.mc import generate_slv_paths

# Build the leverage grid (pass 2 of the two-pass calibration).
result = calibrate_slv_leverage(
    heston_calibrated, svi_surface, spot=jnp.array(100.0),
    log_moneyness_grid=jnp.linspace(-0.25, 0.25, 11),
    time_grid=jnp.linspace(0.05, 2.0, 10),
    n_paths=10_000, key=jax.random.PRNGKey(0),
    method="kernel", n_iterations=2,   # default ridge: 30 pseudo-particles
)
leverage = result.value            # LeverageGrid
result.diagnostics.max_abs_residual  # last fixed-point increment max|L_K - L_{K-1}|
slv = SLVModel.from_heston_and_leverage(heston_calibrated, svi_surface, leverage)

# Simulate.
S, V = generate_slv_paths(
    slv, spot=jnp.array(100.0), T=1.0,
    n_steps=200, n_paths=50_000,
    key=jax.random.PRNGKey(1),
)
# S.shape == V.shape == (50_000, 201); both legs returned.
```

`calibrate_slv_leverage` (and the two-pass `calibrate_slv`, whose `.value` is
the `SLVModel` and whose Heston fit is `result.children[0]`; pass
`heston_settings=SolverSettings(...)` to tune it, or `heston=` to supply a
fitted backbone) returns a `CalibrationResult`. Each leverage pass is a full
Guyon–Henry-Labordère sweep (default `n_iterations=2`); its diagnostics are
the last pass-to-pass increment, a Monte Carlo stability check — see the
[SLV guide](slv.md) for what converges and what does not.

**Scheme.** Variance leg uses Andersen-QE (exact in distribution at
each `dt`, same as `generate_heston_paths`). Log-spot leg is
selectable via `scheme=` (forwarded as `slv_scheme=` through the
unified dispatcher):

| Scheme | Weak order | Strong order | Per-step cost | When to use |
|---|:---:|:---:|:---:|---|
| `"midpoint_euler"` (default) | 1 | 0.5 | 1× | Vanillas, smile pricing — the typical case |
| `"milstein"` (opt-in) | 1 | 1.0 | ~2× | Path-dependent payoffs (barriers, lookbacks, cliquets) |

**Correlation.** `Z_1 = ρ·Z_v + √(1−ρ²)·Z_⊥` where `Z_v` is the
standard normal driving the QE quadratic branch. Exact when QE is on
the quadratic branch (the typical case for equity-grade parameters);
approximate on the exponential branch (matches QuantLib's
`HestonSLVProcess` convention).

**Dupire-consistency gate.** SVI → calibrate L → SLV MC reprices the
input vanilla IV grid to **< 250 bp absolute IV** at moderate budgets
(10k particles for calibration, 50k paths × 200 steps × 4 seeds for
pricing; see `tests/test_pricing/test_slv_paths.py::TestDupireConsistency`).
This is roughly an order of magnitude looser than LV-1's 20 bp gate —
sub-100 bp accuracy is achievable with Fokker-Planck PDE calibration
(roadmap item SLV-2) rather than the particle method. See the
[SLV guide](slv.md#limitations-and-known-approximations) for the
calibration-accuracy ceiling discussion.

### Correlated multi-asset GBM

$$dS_i(t) = (r - q_i) S_i\,dt + \sigma_i S_i\,dW_i, \quad \langle dW_i, dW_j \rangle = \rho_{ij}\,dt$$

Build a model with per-asset vols/dividends and a symmetric positive
semi-definite correlation matrix:

```python
from valax.models import MultiAssetGBMModel, validate_correlation
import jax.numpy as jnp

C = jnp.array([
    [1.0, 0.6, 0.3],
    [0.6, 1.0, 0.4],
    [0.3, 0.4, 1.0],
])
# Sanity check the correlation matrix before building the model.
assert float(validate_correlation(C)) > 0, "C is not PSD"

multi = MultiAssetGBMModel(
    vols=jnp.array([0.25, 0.30, 0.35]),
    rate=jnp.array(0.05),
    dividends=jnp.zeros(3),
    correlation=C,
)

from valax.pricing.mc import generate_correlated_gbm_paths
paths = generate_correlated_gbm_paths(
    multi,
    spots=jnp.array([100.0, 100.0, 100.0]),
    T=1.0, n_steps=50, n_paths=20_000,
    key=jax.random.PRNGKey(0),
)
# paths.shape == (20_000, 51, 3)
```

Since pure GBM has a log-linear SDE, the log-Euler step is **exact** for
any `n_steps`. Use large `n_steps` only when the payoff monitors
intermediate observations (barriers, Asians, autocallables).

See [theory §2.9](../theory/stochastic-models.md#29-two-asset-correlated-bsm-and-spread-options)
for the analytical spread-option formulas (Margrabe / Kirk) that the
multi-asset MC recipes are validated against.

### SABR

```python
from valax.pricing.mc import generate_sabr_paths

fwd_paths, vol_paths = generate_sabr_paths(
    sabr_model,
    forward=jnp.array(100.0),
    T=1.0, n_steps=100, n_paths=50_000,
    key=jax.random.PRNGKey(0),
)
```

### LMM

Simulates $N$ correlated forward rates under the spot LIBOR measure.
Uses log-Euler for positivity. The generator needs a model **bound** to its
curve — `build_lmm_model(curve, tenor_dates, vol, corr)` or
`bind_curves(lmm, curve)`; `price()` binds it for you
([LMM through `price()`](#lmm-through-price)):

```python
from valax.models.lmm import build_lmm_model
from valax.pricing.mc import generate_lmm_paths

lmm_model = build_lmm_model(curve, tenor_dates, vol_structure, corr_structure)
result = generate_lmm_paths(
    lmm_model,
    n_steps_per_period=20,
    n_paths=20_000,
    key=jax.random.PRNGKey(0),
)
# result.forwards_at_fixing.shape == (n_paths, N)
# result.discount_factors.shape == (n_paths, N+1)
```

### Hull-White (short rate)

Unlike every other generator above, `generate_hull_white_paths` does **not**
discretise an SDE. Writing \(r(t) = x(t) + \alpha(t)\) with \(x\) a centred
Ornstein-Uhlenbeck process, the transition law of \(x\) is Gaussian in closed
form, so each step samples the exact conditional distribution:

$$
r(t+\Delta t) \mid r(t) \;\sim\; \mathcal{N}\!\left(
  \alpha(t+\Delta t) + \bigl(r(t) - \alpha(t)\bigr)e^{-a\Delta t},\;
  \tfrac{\sigma^2}{2a}\bigl(1 - e^{-2a\Delta t}\bigr)\right)
$$

(the variance shown is the constant-\(\sigma\) case; with piecewise-constant
\(\sigma(t)\) the generator uses the exact step variance
`hw_state_variance(model, t, t + Δt)` instead — see
[§2](#time-dependent-volatility)).

There is therefore **no Euler bias in \(r\) at any step size**. `n_steps`
controls only the accuracy of the trapezoidal accumulation of
\(\int_0^{t}r\,ds\) into `log_discount_factors`, which is what actually
discounts cash flows — so choose it based on the discounting accuracy you
need, not on the stability of the rate process. (Calling the generator
directly, `n_steps` is the argument you pass; the dispatcher recipes read it
from `MCConfig.n_steps` — see [the time grid in §2](#time-dependent-volatility).)

```python
from valax.pricing.mc import generate_hull_white_paths

result = generate_hull_white_paths(
    hw_model, T=5.0, n_steps=250, n_paths=50_000,
    key=jax.random.PRNGKey(0),
)
# result.short_rates.shape          == (n_paths, n_steps + 1)
# result.log_discount_factors.shape == (n_paths, n_steps + 1)
```

See [Hull-White Monte Carlo](../theory/hull-white-mc.md) for the derivation
of \(\alpha(t)\) and the exact-fit condition.

## 4. Payoff functions (low-level)

Every payoff is a pure function `(paths, instrument, *extras) -> cashflows`
returning a per-path array. Payoffs are written to be **pathwise
differentiable** — `jax.grad` through the pricing pipeline gives
autodiff Greeks whenever the payoff is (or is smoothed to be) continuous.

### Equity payoffs

| Function | Instrument | Notes |
|----------|-----------|-------|
| `european_payoff(paths, option)` | `EuropeanOption` | Terminal-only |
| `asian_option_payoff(paths, option)` | `AsianOption` | `option.averaging` ∈ {"arithmetic", "geometric"} |
| `equity_barrier_payoff(paths, option)` | `EquityBarrierOption` | Reads barrier params from instrument |
| `barrier_payoff(paths, option, barrier, is_up, is_knock_in, smoothing)` | any | Manual barrier construction |
| `lookback_payoff(paths, option)` | `LookbackOption` | Floating + fixed strike |
| `variance_swap_payoff(paths, swap, annual_factor)` | `VarianceSwap` | Mean-zero realized variance estimator |

### Multi-asset equity payoffs

| Function | Instrument | Notes |
|----------|-----------|-------|
| `spread_option_mc_payoff(paths, option, asset1_index, asset2_index)` | `SpreadOption` | Payoff on $S_1(T) - S_2(T)$; `asset*_index` pick columns of a multi-asset paths array |
| `worst_of_basket_payoff(paths, option, initial_spots)` | `WorstOfBasketOption` | Payoff on $\min_i S_i(T)/S_i(0)$; `initial_spots` normalises to return space |

### Rate payoffs (LMM)

Rate payoffs consume the `LMMPathResult` and the instrument, and take
extra args that map the instrument's accrual periods to the LMM tenor
structure (indices + accrual fractions). `lmm_period_indices(tenor_dates,
start_dates, end_dates)` derives the indices from the dates (with an
on-grid flag); the recipes call it, so through `price()` you never pass them.
The European swaption's swap rate is built from the forward curve observed
at expiry, \(F_j(T_0)\) (before D18 it read each forward at its own later
fixing and overpriced a 2Y×4Y ATM payer by ~20%).

| Function | Instrument | Extra args |
|----------|-----------|-----------|
| `caplet_mc_payoff(result, caplet, forward_index, tau)` | `Caplet` | `forward_index`, `tau` |
| `cap_mc_payoff(result, cap, forward_indices, taus)` | `Cap` | `forward_indices`, `taus` |
| `swaption_mc_payoff(result, swaption, forward_indices, taus)` | `Swaption` (European) | same |
| `bermudan_swaption_lsm(result, swaption, exercise_indices, taus, config)` | `BermudanSwaption` | LSM regression config |

All LMM rate payoffs return cashflows **already discounted to time 0**
using path-wise discount factors derived from the realized forwards.
That's why the dispatcher recipes use `mean(cashflows)` directly
without a separate `exp(-rT)` term.

## 5. Greeks through Monte Carlo

Because the entire pipeline is pure JAX, `jax.grad` flows through path
generation, payoff evaluation, and discounting. This is the **pathwise
method** (§[theory 6.3](../theory/greeks.md#63-pathwise-method-for-mc-greeks)).

```python
def price_fn(spot):
    return mc_price_dispatch(
        option, model,
        MCConfig(n_paths=20_000, n_steps=100),
        jax.random.PRNGKey(42),
        spot=spot,
    ).price

delta = jax.grad(price_fn)(jnp.array(100.0))
gamma = jax.grad(jax.grad(price_fn))(jnp.array(100.0))
```

Same idea for vega — differentiate w.r.t. a model parameter:

```python
def price_fn(vol):
    m = BlackScholesModel(vol=vol, rate=jnp.array(0.05), dividend=jnp.array(0.02))
    return mc_price_dispatch(
        option, m,
        MCConfig(n_paths=20_000, n_steps=100),
        jax.random.PRNGKey(42),
        spot=jnp.array(100.0),
    ).price

vega = jax.grad(price_fn)(jnp.array(0.20))
```

### When pathwise fails — discontinuous payoffs

Pathwise differentiation assumes the payoff is continuous in the path.
Hard barriers and digitals violate this. Two options in VALAX today:

1. **Smooth the payoff.** `EquityBarrierOption.smoothing > 0` replaces
   the indicator function with a sigmoid — biased but differentiable.
   Digital options will work the same way once implemented.
2. **Use more paths.** The bias from smoothing decreases as the
   smoothing width shrinks; the MC error shrinks as $1/\sqrt{N}$. Tune
   both together.

The **likelihood-ratio (score function) method** differentiates the
density rather than the payoff, handling indicators exactly — that's a
planned addition (see §5.3 theory caveats).

### Common-seed Greeks

For all derivatives taken with the same `key`, the path realizations
are identical, so the Greeks are consistent with the price — no
random-seed noise between `price_fn(x)` and `price_fn(x + ε)`.
**Always pass the same `key`** when computing bumped finite-difference
benchmarks for validation.

## 6. Adding a new MC recipe (contributor cookbook)

Say you want to price a new `MyInstrument` under `MyModel`. Four steps:

### 6.1 Write the payoff function

Pure function, pathwise-differentiable, returning per-path cashflows:

```python
# valax/pricing/mc/payoffs.py

def my_instrument_payoff(
    paths: Float[Array, "n_paths n_steps"],
    instrument: MyInstrument,
) -> Float[Array, " n_paths"]:
    ...
```

If the payoff contains indicators, multiply by a `jax.nn.sigmoid(...)`
smoothing term controlled by an `instrument.smoothing` field — like
`equity_barrier_payoff`.

### 6.2 (If needed) add a path generator

If `MyModel` is not covered by an existing generator
(`generate_gbm_paths`, `generate_heston_paths`, ...), add a new one.
Use `diffrax` with `diffrax.VirtualBrownianTree` + `ControlTerm`; see
`paths.py` and `sabr_paths.py` for templates.

### 6.3 Register the recipe

In `valax/pricing/mc/recipes.py`:

```python
from valax.pricing.mc.dispatch import MCResult, register

@register(MyInstrument, MyModel)
def _my_recipe(
    *, instrument, model, config, key, spot, **kwargs,
) -> MCResult:
    T = instrument.expiry
    paths = generate_my_paths(model, spot, T, config.n_steps, config.n_paths, key)
    cashflows = my_instrument_payoff(paths, instrument)
    df = jnp.exp(-model.rate * T)
    from valax.pricing.mc.dispatch import discounted_mean_and_stderr
    price, stderr = discounted_mean_and_stderr(cashflows, df, config.n_paths)
    return MCResult(price=price, stderr=stderr, n_paths=config.n_paths)
```

The `**kwargs` sink is important — the dispatcher passes every
`market_args` keyword through, and your recipe should ignore any it
doesn't use.

### 6.4 Add tests

Under `tests/test_mc/`:

1. Smoke test: recipe runs without error via
   `mc_price_dispatch(instrument, model, config, key, ...)`.
2. Agreement with an analytical reference if one exists (tolerance of
   `2–3 σ_MC`).
3. `jax.grad` smoke test: dispatched price is differentiable.

See `tests/test_mc/test_dispatch.py` for templates.

## 7. Legacy entry points

The older `mc_price` / `mc_price_with_stderr` in
`valax.pricing.mc.engine` are still exported and unchanged. New code
should use `mc_price_dispatch` for:

- Automatic recipe selection based on instrument type.
- Consistent `MCResult` return type (price + stderr + n_paths).
- An extension point (`register`) that does not require editing the
  engine module.

```python
# Legacy (still works)
from valax.pricing.mc import mc_price_with_stderr
price, stderr = mc_price_with_stderr(option, spot, bsm_model, config, key)

# Preferred
from valax.pricing.mc import mc_price_dispatch
result = mc_price_dispatch(option, bsm_model, config, key, spot=spot)
```

## 8. Variance reduction (planned)

Neither the dispatcher nor the low-level pipeline currently applies
variance reduction. None of the techniques below is built; they are tracked on
the [roadmap](../roadmap.md#57-monte-carlo-variance-reduction):

| Technique | Notes |
|-----------|-------|
| Antithetic variates | 2× for smooth payoffs; easy plug-in at the path-generator level |
| Control variates | Black-Scholes as control for Heston/SABR; 5–50× |
| Importance sampling | Problem-specific |
| Stratified / quasi-MC (Sobol, Halton) | `diffrax` does not yet expose quasi-random Brownian increments |

See [theory §5.3](../theory/pricing-methods.md#53-monte-carlo-simulation) for the
underlying theory.

## 9. Performance notes

- **JIT compile once per shape.** `jax.jit(mc_price_dispatch, ...)`
  compiles a specialized kernel per `(n_paths, n_steps)` pair. Reuse
  the same `MCConfig` for many pricings to amortize compile time.
- **`vmap` across scenarios.** To reprice an instrument under 1000
  market scenarios, `vmap` the dispatcher over the scenario dimension.
  This is the foundation of the full-reval VaR/ES in
  [Scenarios & Shocks](../risk-scenarios.md).
- **GPU.** Every MC pipeline in VALAX runs on GPU without source
  changes — `jax.config.update("jax_platform_name", "gpu")` or set
  `JAX_PLATFORMS=gpu`. See the [benchmarks page](../benchmarks.md)
  for the (planned) GPU vs. CPU numbers.

## 10. Further reading

- [Models & Theory §5.3](../theory/pricing-methods.md#53-monte-carlo-simulation) — risk-neutral expectation, SDE discretization, convergence, variance reduction, pathwise vs. likelihood-ratio Greeks.
- [Models & Theory §6.3](../theory/greeks.md#63-pathwise-method-for-mc-greeks) — when pathwise differentiation works and when it doesn't.
- [Greeks & Automatic Differentiation (Theory § 6)](../theory/greeks.md#6-greeks-and-automatic-differentiation) — how `jax.grad` composes with the MC pipeline.
- [Scenarios & Shocks](../risk-scenarios.md) — vmapped MC pricing for VaR / ES.
- [Coverage matrix](../applications/instrument-pricing.md#coverage-matrix) — which instruments the MC engine prices, under which models, and what is planned (each planned cell links to its [roadmap](../roadmap.md) item).
