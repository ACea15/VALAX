# Backtesting & FRTB PLA

*The two regulator-mandated validations that decide whether a desk keeps its internal-models capital treatment. Prerequisite: the P&L vectors built in [VaR & P&L](risk-var.md#pl-vectors-predict-vs-actual). Maths: [Models & Theory § 7.6–7.7](theory/risk-measures.md#76-var-backtesting).*

## VaR Backtesting

A VaR forecast is only as good as its track record. The Basel framework requires 99% one-day VaR to be backtested on a rolling 250-day window, with capital multipliers driven by the breach count. VALAX provides the standard Kupiec, Christoffersen, and traffic-light tools in `valax/risk/backtesting.py`.

For the underlying statistics, see [Models & Theory § 7.6](theory/risk-measures.md#76-var-backtesting).

### Counting breaches

A breach occurs on a day where the realised loss exceeds that day's VaR forecast:

```python
import jax.numpy as jnp
from valax.risk import var_breaches

# Both vectors have shape (n_days,):
#   actual_pnl[t] is realised one-day P&L (negative = loss)
#   var_forecast[t] is that morning's VaR forecast (positive number = loss threshold)
breaches = var_breaches(actual_pnl, var_forecast)
# breaches.shape == (n_days,), boolean
n_breaches = int(jnp.sum(breaches))
```

### Kupiec proportion-of-failures (POF)

Tests whether the *count* of breaches is consistent with the VaR confidence level:

```python
from valax.risk import kupiec_pof

result = kupiec_pof(breaches, confidence=0.99)
result["n"]          # number of observation days
result["x"]          # number of breaches
result["lr_uc"]      # likelihood-ratio statistic, χ²₁ under H₀
result["p_value"]    # right-tail p-value
```

Reject the model at the 5% level if `lr_uc > 3.84` (or equivalently `p_value < 0.05`).

### Christoffersen independence and conditional coverage

Detects *clustering* of breaches (a model that breaches twice in a week then never again):

```python
from valax.risk import christoffersen_independence, christoffersen_conditional_coverage

ind = christoffersen_independence(breaches)
ind["lr_ind"]        # χ²₁ statistic, tests pi_01 = pi_11
ind["p_value"]

cc = christoffersen_conditional_coverage(breaches, confidence=0.99)
cc["lr_cc"]          # χ²₂ — joint test of correct rate AND independence
cc["p_value"]
```

### Basel traffic light

The regulatory zoning is just a count-based lookup on the cumulative binomial:

```python
from valax.risk import basel_traffic_light

zone = basel_traffic_light(n_breaches=n_breaches, n_obs=250, confidence=0.99)
# zone in {"green", "yellow", "red"}
```

For a 250-day window at 99% VaR: 0–4 breaches green, 5–9 yellow, ≥10 red — the multiplier on capital scales accordingly.

### Seeing it: a VaR model that misses a regime change

Two years of daily P&L on the long-call book of the
[VaR figure](risk-var.md#seeing-it-three-vars-of-an-option-book), revalued in
full through `price()` on daily spot moves (`keyed_parametric_scenarios`). The
book and the starting market are held fixed every day, so this is the
hypothetical P&L of a static position. Realised volatility is 20% in the first
year and jumps to 35% in the second. Two 99% VaR models are backtested against
it:

- **static** delta-normal VaR (`keyed_parametric_var`) at the calm 20% vol;
- the same VaR rescaled daily by an **EWMA** vol estimate ($\lambda = 0.94$)
  from past returns. Delta-normal VaR is linear in $\sigma$, so rescaling is
  exact for this model.

Top: daily P&L, the two forecasts, and the breaches (crosses). Bottom: the
breach count over the trailing 250 days against the Basel zones.

- **The static model fails on its breach rate.** Three breaches in the calm
  year (green), thirty in the second (deep red); Kupiec rejects the rate
  overwhelmingly.
- **The EWMA model adapts within a few weeks** (its VaR roughly doubles in the
  first month of the new regime) and has three breaches in each year.
- **The independence test barely notices.** Christoffersen's test asks whether
  a breach today makes one tomorrow more likely. A sustained regime shift
  raises the breach *rate* without much day-to-day dependence, so over the
  two years the test gives a p-value near 0.07, short of a 5% rejection, while
  the rate test and the rolling count are unambiguous. Each test answers its
  own question, which is why the backtest reports all three.

```python exec="on" html="on" source="tabbed-right" title="var_backtest_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, CORAL, GREEN, cached, render


@cached
def backtest_paths():
    import jax
    import jax.numpy as jnp

    import valax
    from valax.instruments.options import EuropeanOption
    from valax.market import SeedRegistry, default_config, equity_snapshot
    from valax.market.keyed_scenario import stack_keyed_scenarios
    from valax.models import BlackScholesModel
    from valax.risk import (KeyedFactorLayout, block_covariance, group_scenario_pnl,
                            keyed_parametric_scenarios, keyed_parametric_var, keyed_sensitivities)

    _, world = equity_snapshot(SeedRegistry(master_seed=7, library_version=valax.__version__),
                               default_config())
    market = world.truth_market()
    options = EuropeanOption(strike=jnp.array([0.9, 1.0, 1.1]) * world.spot,
                             expiry=jnp.full(3, 0.25), is_call=True)
    model = BlackScholesModel()
    layout = KeyedFactorLayout.from_market_state(market, multiplicative=True)
    daily_cov = lambda vol: block_covariance(layout, {("spot", "_default_"): vol ** 2 / 252})

    k1, k2 = jax.random.split(jax.random.PRNGKey(3))
    calm = keyed_parametric_scenarios(k1, daily_cov(0.20), layout, 250)
    stressed = keyed_parametric_scenarios(k2, daily_cov(0.35), layout, 250)
    days = jax.tree.map(lambda a, b: jnp.concatenate([a, b]), calm, stressed)

    sens = keyed_sensitivities(options, model, market, layout)
    return dict(pnl=group_scenario_pnl(options, model, market, days),
                returns=days.spot_shocks["_default_"],
                var_static=keyed_parametric_var(sens, daily_cov(0.20), confidence=0.99))


d = backtest_paths()
pnl, r = d["pnl"], d["returns"]
n_days, lam, sigma_calm = len(pnl), 0.94, 0.20 / np.sqrt(252)

# EWMA vol forecast for day t uses returns up to t-1 only.
var_ewma = np.empty(n_days)
s2 = sigma_calm ** 2
for t in range(n_days):
    var_ewma[t] = d["var_static"] * np.sqrt(s2) / sigma_calm
    s2 = lam * s2 + (1 - lam) * r[t] ** 2
forecasts = {"static": np.full(n_days, d["var_static"]), "EWMA": var_ewma}

from valax.risk import (basel_traffic_light, christoffersen_independence, kupiec_pof,
                        var_breaches)

results = {}
for name, f in forecasts.items():
    b = np.asarray(var_breaches(pnl, f))
    rolling = np.array([b[max(0, t - 249): t + 1].sum() for t in range(n_days)])
    year2 = b[250:]
    results[name] = dict(breaches=b, rolling=rolling,
                         zone1=basel_traffic_light(int(b[:250].sum()), 250, 0.99),
                         zone2=basel_traffic_light(int(year2.sum()), 250, 0.99),
                         kupiec=float(kupiec_pof(year2, 0.99)["p_value"]),
                         christoffersen=float(christoffersen_independence(b)["p_value"]))  # both years
st, ew = results["static"], results["EWMA"]
# Self-checks: the static model is green in the calm year and red after the jump;
# the EWMA model is not red in the second year.
assert st["zone1"] == "green" and st["zone2"] == "red", (st["zone1"], st["zone2"])
assert ew["zone2"] != "red" and ew["breaches"][250:].sum() < st["breaches"][250:].sum()

day = np.arange(n_days)
fig = make_subplots(rows=3, cols=1, shared_xaxes=False, row_heights=[0.5, 0.3, 0.2],
                    vertical_spacing=0.08, specs=[[{"type": "xy"}], [{"type": "xy"}], [{"type": "table"}]])
fig.add_bar(x=day, y=pnl, name="daily P&L", marker_color="rgba(255,255,255,0.35)", row=1, col=1)
for (name, color) in (("static", ACCENT), ("EWMA", BLUE)):
    fig.add_scatter(x=day, y=-forecasts[name], name=f"−VaR 99% ({name})", line=dict(color=color, width=2),
                    legendgroup=name, row=1, col=1)
    b = results[name]["breaches"]
    fig.add_scatter(x=day[b], y=pnl[b], mode="markers", marker=dict(color=color, symbol="x", size=8),
                    name=f"breach ({name})", legendgroup=name, showlegend=False, row=1, col=1)
    fig.add_scatter(x=day, y=results[name]["rolling"], name=f"{name}", line=dict(color=color, width=2),
                    legendgroup=name, showlegend=False, row=2, col=1)
fig.add_hrect(y0=-0.5, y1=4.5, fillcolor=GREEN, opacity=0.12, line_width=0, row=2, col=1)
fig.add_hrect(y0=4.5, y1=9.5, fillcolor=ACCENT, opacity=0.12, line_width=0, row=2, col=1)
fig.add_hrect(y0=9.5, y1=max(st["rolling"].max(), 12) + 1, fillcolor=CORAL, opacity=0.12, line_width=0,
              row=2, col=1)
for row in (1, 2):
    fig.add_vline(x=249.5, line=dict(color="rgba(255,255,255,0.4)", dash="dot"), row=row, col=1)
fig.add_annotation(x=255, y=1, xref="x", yref="y domain", text="vol 20% → 35%", showarrow=False,
                   xanchor="left", yanchor="top", font=dict(size=11))
fig.add_table(header=dict(values=["model", "year-2 breaches", "year-2 zone", "Kupiec p (year 2)",
                                  "Christoffersen p (2 years)"],
                          fill_color="rgba(255,255,255,0.08)"),
              cells=dict(values=[list(results), [int(v["breaches"][250:].sum()) for v in results.values()],
                                 [v["zone2"] for v in results.values()],
                                 [f"{v['kupiec']:.3g}" for v in results.values()],
                                 [f"{v['christoffersen']:.3g}" for v in results.values()]],
                         fill_color="rgba(0,0,0,0)"), row=3, col=1)
fig.update_yaxes(title_text="P&L", row=1, col=1)
fig.update_yaxes(title_text="breaches, last 250d", row=2, col=1)
fig.update_xaxes(title_text="day", row=2, col=1)
fig.update_layout(legend=dict(orientation="h", y=1.06), bargap=0)
print(render(fig, height=720))
```

---

## FRTB P&L Attribution Test

The FRTB Internal Models Approach requires a second daily validation on top of the VaR backtest: each desk must demonstrate that its **risk-theoretical P&L (RTPL)** tracks its **hypothetical P&L (HPL)** in both rank order (Spearman) and distribution (Kolmogorov–Smirnov). Failing the PLA test forces the desk off internal models and onto the (usually more punitive) standardized approach.

For the regulatory background and threshold derivation, see [Models & Theory § 7.7](theory/risk-measures.md#77-frtb-pl-attribution-test).

### Spearman rank correlation

```python
from valax.risk import pla_spearman

rho = pla_spearman(rtpl_series, hpl_series)
# rho is a scalar in [-1, 1]
```

Tests monotonic agreement: do RTPL and HPL produce the same ordering of best-to-worst days?

### Kolmogorov–Smirnov statistic

```python
from valax.risk import pla_ks, ks_statistic

D = pla_ks(rtpl_series, hpl_series)
# D is the max distance between empirical CDFs in [0, 1]
```

`ks_statistic(x, y)` is the underlying two-sample KS computation, exposed for general use.

### Traffic-light zone

```python
from valax.risk import pla_traffic_light

zone = pla_traffic_light(spearman=rho, ks_stat=D, n_obs=len(rtpl_series))
# zone in {"green", "amber", "red"}
```

The zone applies the BCBS d558 thresholds: green if Spearman ≥ 0.80 *and* KS $p$-value ≥ 0.264; red if either Spearman < 0.70 or KS $p$-value < 0.055; amber otherwise.

### End-to-end PLA workflow

Putting the pieces together: compute the sensitivities once, build both vectors over the same scenario set (the 250-day historical window), and read the test outputs:

```python
import jax.numpy as jnp
from valax.risk import (
    compute_flat_sensitivities,
    risk_theoretical_pnl_vector,
    hypothetical_pnl_vector,
    pla_spearman,
    pla_ks,
    pla_traffic_light,
)

# scenarios: 250-day historical ScenarioSet
sens   = compute_flat_sensitivities(pricing_fn, instruments, base_market)
rtpl   = risk_theoretical_pnl_vector(sens, scenarios, base_market)
hpl    = hypothetical_pnl_vector(pricing_fn, instruments, base_market, scenarios)

rho = pla_spearman(rtpl, hpl)
D   = pla_ks(rtpl, hpl)
zone = pla_traffic_light(rho, D, n_obs=rtpl.shape[0])
print(f"Spearman={float(rho):.3f}, KS={float(D):.3f}, zone={zone}")
```

If the zone is red, inspect the unexplained vector first — large systematic residuals point to missing risk factors or third-order convexity that the second-order sensitivities don't capture.
