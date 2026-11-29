[← Models & Theory index](index.md)

# 6. Greeks and Automatic Differentiation

### 6.1 Greeks as Derivatives

Greeks measure the sensitivity of an option's price to changes in inputs:

| Greek | Definition | What it measures |
|-------|-----------|------------------|
| Delta ($\Delta$) | $\frac{\partial V}{\partial S}$ | Sensitivity to spot price |
| Gamma ($\Gamma$) | $\frac{\partial^2 V}{\partial S^2}$ | Curvature of delta (hedging cost) |
| Vega ($\mathcal{V}$) | $\frac{\partial V}{\partial \sigma}$ | Sensitivity to implied volatility |
| Theta ($\Theta$) | $\frac{\partial V}{\partial t}$ | Time decay |
| Rho ($\rho$) | $\frac{\partial V}{\partial r}$ | Sensitivity to interest rates |
| Vanna | $\frac{\partial^2 V}{\partial S \,\partial \sigma}$ | Cross-sensitivity of delta to vol |
| Volga | $\frac{\partial^2 V}{\partial \sigma^2}$ | Sensitivity of vega to vol |

### 6.2 Automatic Differentiation

Traditional libraries (QuantLib, etc.) compute Greeks via **finite differences** (bump-and-reprice):

$$
\Delta \approx \frac{V(S + h) - V(S - h)}{2h}
$$

This requires choosing $h$ (too large = truncation error; too small = floating-point cancellation), computing the price twice per Greek, and scales linearly with the number of risk factors.

VALAX uses **automatic differentiation** (*autodiff*) via `jax.grad`, which computes exact derivatives (to floating-point round-off) by applying the chain rule through the computational graph of the pricing function. Reverse mode returns every first-order Greek in one backward pass, at about 2–4× the cost of the price, against $2N$ prices for $N$ Greeks by central differences; higher-order Greeks are nested derivatives (`jax.grad(jax.grad(price_fn))` is gamma). How the derivative crosses each part of a computation — explicit code, a solve (the implicit function theorem), Monte Carlo and PDE time stepping, a chain of calibrations — is the subject of [Gradients: How Sensitivities Flow](gradients.md).

!!! info "Terminology used throughout these docs"

    - **Autodiff** is the general term: JAX's automatic differentiation in
      any mode (`jax.grad`, `jax.jvp`, `jax.jacobian`, `jax.hessian`), and
      properties such as "autodiff-safe" code.
    - **AAD** (adjoint algorithmic differentiation) means *reverse-mode*
      autodiff specifically — one backward pass returning every sensitivity of
      a price. It is used where the adjoint pass is the point: first-order
      Greeks and bucketed sensitivities in one pass, quote risk through a
      calibration chain, and the [AAD audit](../architecture/aad-audit-conformance.md).
    - **Forward mode** is named explicitly where it is used — inside
      `jax.hessian` (forward-over-reverse) and for the directional deltas of
      revaluation grids.

    Quote risk has two reverse-mode routes, checked against each other: the
    **adjoint sweep** (`quote_risk_adjoint` / `chain_adjoint`), which applies
    the implicit function theorem level by level through the calibration
    chain, and the **autodiff path** (`quote_risk_autodiff`), which is
    `jax.grad` through the whole `calibrate_market` call, each solver
    contributing its own implicit adjoint. See
    [Gradients § 6](gradients.md#6-two-routes-one-answer) and
    [From Quotes to Risk](../guide/calibration-to-risk.md).

**VALAX implementation:** `valax/greeks/autodiff.py` provides `greeks()` (all Greeks at once) and `greek()` (single Greek by name). These are thin wrappers around `jax.grad` with appropriate `argnums` selection. Because every VALAX data structure is a JAX pytree, differentiation works through curves (`DiscountCurve`), surfaces, and model parameters — giving key-rate durations, surface sensitivities, and model parameter Greeks automatically.

### 6.3 Pathwise Method for MC Greeks

When computing Greeks of MC prices, `jax.grad` differentiates through the entire path simulation:

$$
\frac{\partial}{\partial \theta}\mathbb{E}[g(S_T(\theta))] = \mathbb{E}\!\left[\frac{\partial g}{\partial S_T} \cdot \frac{\partial S_T}{\partial \theta}\right]
$$

This is the **pathwise (infinitesimal perturbation analysis)** estimator. It works when:

- The payoff $g$ is differentiable w.r.t. $S_T$ (or smoothed to be so)
- The path $S_T(\theta)$ is differentiable w.r.t. the parameter $\theta$

**Seeing it: three engines, one Greek that breaks.** The figure takes delta and gamma of a one-year call by autodiff through three engines: the closed form, the Crank–Nicolson PDE and Monte Carlo (50,000 paths, one fixed key), with central finite differences on the closed form as markers. Delta agrees across all three. Gamma agrees for the closed form and the PDE, but the Monte Carlo pathwise gamma is **identically zero**: the call payoff $\max(S_T - K, 0)$ is piecewise linear in $S_T$, so its second derivative vanishes on every path, and the mass that gamma measures sits on the kink, which no path lands on exactly. A finite difference on the same Monte Carlo price with the same key does recover gamma, because a bump moves paths *across* the kink; so does smoothing the payoff. The general rule is in [Gradients § 2](gradients.md#2-where-plain-autodiff-breaks).

```python exec="on" html="on" source="tabbed-right" title="greeks_engines_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, TEAL, cached, n, render


@cached
def greeks_by_engine(n_paths):
    import jax
    import jax.numpy as jnp

    from valax.instruments.options import EuropeanOption
    from valax.models import BlackScholesModel
    from valax.pricing.analytic.black_scholes import black_scholes_price
    from valax.pricing.mc.engine import MCConfig, mc_price
    from valax.pricing.pde.config import PDEConfig
    from valax.pricing.pde.solvers import pde_price

    vol, r, q = jnp.array(0.25), jnp.array(0.06), jnp.array(0.0)
    option = EuropeanOption(strike=jnp.array(100.0), expiry=jnp.array(1.0), is_call=True)
    model = BlackScholesModel(vol=vol, rate=r, dividend=q)
    engines = {
        "closed form": lambda s: black_scholes_price(option, s, vol, r, q),
        "PDE": lambda s: pde_price(option, s, vol, r, q, PDEConfig(n_spot=300, n_time=200)),
        "Monte Carlo": lambda s: mc_price(option, s, model, MCConfig(n_paths=n_paths, n_steps=50),
                                          jax.random.PRNGKey(0)),
    }
    spots = jnp.linspace(60.0, 150.0, 19)
    out = dict(spots=spots)
    for name, f in engines.items():
        out[name] = dict(delta=jax.vmap(jax.grad(f))(spots),
                         gamma=jax.vmap(jax.grad(jax.grad(f)))(spots))
    h, f_cf, f_mc = 0.5, engines["closed form"], engines["Monte Carlo"]
    fd_gamma = lambda f: jax.vmap(lambda s: (f(s + h) - 2 * f(s) + f(s - h)) / h ** 2)(spots)
    out["fd"] = dict(delta=jax.vmap(lambda s: (f_cf(s + 1e-3) - f_cf(s - 1e-3)) / 2e-3)(spots),
                     gamma=fd_gamma(f_cf))
    out["mc_fd_gamma"] = fd_gamma(f_mc)
    return out


d = greeks_by_engine(n(50_000, 10_000))
cf, pde, mc = d["closed form"], d["PDE"], d["Monte Carlo"]
# Self-checks: autodiff = FD on the closed form; the PDE matches; MC pathwise gamma is
# exactly zero while an FD on the same MC price is not.
assert np.allclose(cf["delta"], d["fd"]["delta"], rtol=1e-4)
assert np.allclose(cf["gamma"], d["fd"]["gamma"], rtol=1e-3, atol=1e-6)
assert np.abs(pde["gamma"] - cf["gamma"]).max() < 1e-3
assert np.abs(mc["gamma"]).max() == 0.0 and d["mc_fd_gamma"].max() > 0.01

S = d["spots"]
fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.08, subplot_titles=["delta", "gamma"])
for col, greek in ((1, "delta"), (2, "gamma")):
    for name, color, dash in (("closed form", "white", "solid"), ("PDE", BLUE, "dash"),
                              ("Monte Carlo", ACCENT, "dot")):
        fig.add_scatter(x=S, y=d[name][greek], name=f"{name} (autodiff)", showlegend=(col == 1),
                        legendgroup=name, line=dict(color=color, width=2.2, dash=dash), row=1, col=col)
    fig.add_scatter(x=S, y=d["fd"][greek], mode="markers", name="finite difference",
                    marker=dict(color="white", size=6, symbol="circle-open"),
                    showlegend=(col == 1), legendgroup="fd", row=1, col=col)
fig.add_scatter(x=S, y=d["mc_fd_gamma"], mode="markers", name="Monte Carlo FD gamma",
                marker=dict(color=TEAL, size=7, symbol="x"), row=1, col=2)
for col in (1, 2):
    fig.update_xaxes(title_text="spot", row=1, col=col)
fig.update_layout(legend=dict(orientation="h", y=1.28), margin=dict(t=90))
print(render(fig, height=460))
```

**When pathwise fails:** Discontinuous payoffs (digital options, barrier knock-in/out). The derivative of an indicator function is zero almost everywhere and infinite at the barrier — the estimator has zero variance but is biased (always returns zero). VALAX addresses this via smooth sigmoid approximations to barriers in `valax/pricing/mc/payoffs.py`. The alternative **likelihood ratio method** differentiates the probability density instead of the payoff, but is not yet implemented.
