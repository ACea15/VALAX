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

**Seeing it: the classical Greek curves.** Six Greeks of a Black-Scholes call
(strike 100, 20% vol, 3% rate) at three expiries, each computed by autodiff
through `black_scholes_price` (lines), with central finite differences at
sparse points for the six-month option (markers). The dropdown switches the
x-axis between **spot** (strike fixed at 100) and **strike** (spot fixed at
100). The shapes to know:

- **Gamma and vega peak near the money** and narrow as expiry approaches:
  short-dated options concentrate their convexity in a narrow band of spots,
  long-dated ones spread it out and carry more vega.
- **Vanna changes sign** across the money. It is the change of delta per vol
  point: raising vol pushes an out-of-the-money call's delta up and an
  in-the-money call's delta down, towards one half.
- **Volga is near zero at the money and positive in the wings,** which is why
  a smile prices wing options above flat vol: their vega grows when vol rises.
- **Theta is most negative near the money and sharpens near expiry,** the cost
  of carrying the gamma.

Every curve is also checked against the closed-form Greeks to $10^{-8}$; the
finite differences agree to the accuracy their bump allows (§6.2).

```python exec="on" html="on" source="tabbed-right" title="greek_atlas_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, TEAL, cached, render

GREEKS = ("delta", "gamma", "vega", "theta", "vanna", "volga")
EXPIRIES = (1 / 12, 0.5, 2.0)


@cached
def greek_atlas(expiries):
    import jax
    import jax.numpy as jnp
    from jax.scipy.stats import norm

    from valax.instruments.options import EuropeanOption
    from valax.pricing.analytic.black_scholes import black_scholes_price

    r, q, vol0 = 0.03, 0.0, 0.2

    def price(S, K, sigma, T):
        option = EuropeanOption(strike=K, expiry=T, is_call=True)
        return black_scholes_price(option, S, sigma, jnp.asarray(r), jnp.asarray(q))

    d_S, d_v = jax.grad(price, 0), jax.grad(price, 2)
    autodiff = {                                  # each (S, K, sigma, T) -> Greek
        "delta": d_S, "gamma": jax.grad(d_S, 0), "vega": d_v,
        "theta": lambda S, K, s, T: -jax.grad(price, 3)(S, K, s, T),   # ∂V/∂t = −∂V/∂T
        "vanna": jax.grad(d_S, 2), "volga": jax.grad(d_v, 2),
    }

    def closed_form(S, K, s, T):                  # textbook formulas, independent of autodiff
        d1 = (jnp.log(S / K) + (r - q + s ** 2 / 2) * T) / (s * jnp.sqrt(T))
        d2, pdf = d1 - s * jnp.sqrt(T), norm.pdf(d1)
        vega = S * jnp.exp(-q * T) * pdf * jnp.sqrt(T)
        return {"delta": jnp.exp(-q * T) * norm.cdf(d1),
                "gamma": jnp.exp(-q * T) * pdf / (S * s * jnp.sqrt(T)), "vega": vega,
                "theta": -S * jnp.exp(-q * T) * pdf * s / (2 * jnp.sqrt(T))
                         - r * K * jnp.exp(-r * T) * norm.cdf(d2)
                         + q * S * jnp.exp(-q * T) * norm.cdf(d1),
                "vanna": -jnp.exp(-q * T) * pdf * d2 / s, "volga": vega * d1 * d2 / s}

    def finite_difference(S, K, s, T, h_S=0.01, h_v=1e-3):
        V = lambda S_, s_: price(S_, K, s_, T)
        return {"delta": (V(S + h_S, s) - V(S - h_S, s)) / (2 * h_S),
                "gamma": (V(S + h_S, s) - 2 * V(S, s) + V(S - h_S, s)) / h_S ** 2,
                "vega": (V(S, s + h_v) - V(S, s - h_v)) / (2 * h_v),
                "theta": -(price(S, K, s, T + 1e-4) - price(S, K, s, T - 1e-4)) / 2e-4,
                "vanna": (V(S + h_S, s + h_v) - V(S + h_S, s - h_v) - V(S - h_S, s + h_v)
                          + V(S - h_S, s - h_v)) / (4 * h_S * h_v),
                "volga": (V(S, s + h_v) - 2 * V(S, s) + V(S, s - h_v)) / h_v ** 2}

    x = jnp.linspace(60.0, 150.0, 181)
    x_fd = jnp.linspace(60.0, 150.0, 19)
    hundred, vol = jnp.asarray(100.0), jnp.asarray(vol0)
    out = {"x": x, "x_fd": x_fd}
    for axis in ("spot", "strike"):
        args = (lambda v, T: (v, hundred, vol, jnp.asarray(T))) if axis == "spot" else \
               (lambda v, T: (hundred, v, vol, jnp.asarray(T)))
        for g in GREEKS:
            out[axis, g] = jnp.stack([jax.vmap(lambda v: autodiff[g](*args(v, T)))(x) for T in expiries])
            out[axis, g, "exact"] = jnp.stack([jax.vmap(lambda v: closed_form(*args(v, T))[g])(x)
                                               for T in expiries])
            out[axis, g, "fd"] = jax.vmap(lambda v: finite_difference(*args(v, 0.5))[g])(x_fd)
    return out


d = greek_atlas(EXPIRIES)
# Self-checks: autodiff equals the closed forms; finite differences agree to their bump.
for axis in ("spot", "strike"):
    for g in GREEKS:
        exact = d[axis, g, "exact"]
        assert np.allclose(d[axis, g], exact, rtol=1e-8, atol=1e-10), (axis, g)
        ref = np.interp(d["x_fd"], d["x"], exact[1])
        assert np.allclose(d[axis, g, "fd"], ref, rtol=1e-3, atol=1e-3 * np.abs(exact[1]).max()), (axis, g)

colors = (ACCENT, BLUE, TEAL)
fig = make_subplots(rows=2, cols=3, horizontal_spacing=0.07, vertical_spacing=0.2, subplot_titles=GREEKS)
traces = []                                       # (axis-key, kind) per trace, for the dropdown
for k, g in enumerate(GREEKS):
    row, col = 1 + k // 3, 1 + k % 3
    for i, T in enumerate(EXPIRIES):
        label = f"{T * 12:.0f}M" if T < 1 else f"{T:g}Y"
        fig.add_scatter(x=d["x"], y=d["spot", g][i], name=f"T = {label} (autodiff)", legendgroup=label,
                        showlegend=(k == 0), line=dict(color=colors[i], width=2), row=row, col=col)
        traces.append((g, i))
    fig.add_scatter(x=d["x_fd"], y=d["spot", g, "fd"], mode="markers", name="finite difference (6M)",
                    legendgroup="fd", showlegend=(k == 0),
                    marker=dict(color="white", size=6, symbol="circle-open"), row=row, col=col)
    traces.append((g, "fd"))


def view(axis):
    ys = [d[axis, g][i] if i != "fd" else d[axis, g, "fd"] for g, i in traces]
    xs = [d["x"] if i != "fd" else d["x_fd"] for g, i in traces]
    titles = {f"xaxis{'' if k == 0 else k + 1}.title.text": axis for k in range(6)}
    return [{"x": [list(map(float, v)) for v in xs], "y": [list(map(float, v)) for v in ys]}, titles]


for k in range(6):
    fig.layout[f"xaxis{'' if k == 0 else k + 1}"].title.text = "spot"
fig.update_layout(
    legend=dict(orientation="h", y=-0.12),
    updatemenus=[dict(type="buttons", direction="right", x=0.0, xanchor="left", y=1.16, yanchor="top",
                      bgcolor="#d5d8e0", font=dict(color="#122a4f"),
                      buttons=[dict(label="vs spot", method="update", args=view("spot")),
                               dict(label="vs strike", method="update", args=view("strike"))])],
    margin=dict(t=90))
print(render(fig, height=620))
```

### 6.2 Automatic Differentiation

Traditional libraries (QuantLib, etc.) compute Greeks via **finite differences** (bump-and-reprice):

$$
\Delta \approx \frac{V(S + h) - V(S - h)}{2h}
$$

This requires choosing $h$ (too large = truncation error; too small = floating-point cancellation), computing the price twice per Greek, and scales linearly with the number of risk factors.

**Seeing it: there is no good bump size, only a least bad one.** The error of a central-difference delta and gamma of an at-the-money one-year call, against the closed form, as the bump $h$ shrinks from 10 to $10^{-7}$ (in float64). Large bumps carry truncation error, falling like $h^2$; small bumps lose digits to cancellation, growing like $\varepsilon / h$ for delta and $\varepsilon / h^2$ for gamma, so each Greek has a different best $h$ (here about $2\times10^{-4}$ for delta and $3\times10^{-3}$ for gamma) and even there keeps only part of the available precision: about 11 significant digits for delta and 8 for gamma, against about 15 for autodiff. The autodiff value of the same Greek is a flat line at round-off, with no step to choose.

```python exec="on" html="on" source="tabbed-right" title="bump_size_plot.py"
import numpy as np
import plotly.graph_objects as go
from _figures import ACCENT, BLUE, cached, render


@cached
def bump_errors():
    import jax
    import jax.numpy as jnp
    from jax.scipy.stats import norm

    from valax.instruments.options import EuropeanOption
    from valax.pricing.analytic.black_scholes import black_scholes_price

    S, vol, r, T = jnp.asarray(100.0), jnp.asarray(0.2), jnp.asarray(0.03), jnp.asarray(1.0)
    option = EuropeanOption(strike=jnp.asarray(100.0), expiry=T, is_call=True)
    V = lambda s: black_scholes_price(option, s, vol, r, jnp.asarray(0.0))

    d1 = (jnp.log(S / 100.0) + (r + vol ** 2 / 2) * T) / (vol * jnp.sqrt(T))
    exact = {"delta": norm.cdf(d1), "gamma": norm.pdf(d1) / (S * vol * jnp.sqrt(T))}
    h = jnp.logspace(1, -7, 49)
    fd = {"delta": jax.vmap(lambda h: (V(S + h) - V(S - h)) / (2 * h))(h),
          "gamma": jax.vmap(lambda h: (V(S + h) - 2 * V(S) + V(S - h)) / h ** 2)(h)}
    ad = {"delta": jax.grad(V)(S), "gamma": jax.grad(jax.grad(V))(S)}
    return dict(h=h, **{f"fd_{g}": jnp.abs(fd[g] / exact[g] - 1) for g in exact},
                **{f"ad_{g}": jnp.abs(ad[g] / exact[g] - 1) for g in exact})


d = bump_errors()
floor = 1e-17                                        # plot exact zeros at the floor
best = {g: d[f"fd_{g}"].min() for g in ("delta", "gamma")}
# Self-checks: the V shape exists; autodiff beats the best bump by orders of magnitude.
for g in ("delta", "gamma"):
    e = d[f"fd_{g}"]
    assert e[0] > 100 * best[g] and e[-1] > 100 * best[g], g
    assert d[f"ad_{g}"] < 1e-13 and d[f"ad_{g}"] < best[g] / 100, g

fig = go.Figure()
for g, color in (("delta", BLUE), ("gamma", ACCENT)):
    fig.add_scatter(x=d["h"], y=np.maximum(d[f"fd_{g}"], floor), mode="lines+markers",
                    name=f"finite-difference {g}", line=dict(color=color, width=2), marker=dict(size=5))
    fig.add_scatter(x=[d["h"].min(), d["h"].max()], y=[max(d[f"ad_{g}"], floor)] * 2,
                    name=f"autodiff {g}", line=dict(color=color, dash="dash", width=2))
fig.update_xaxes(type="log", autorange="reversed", title_text="bump size h (spot units)", exponentformat="power")
fig.update_yaxes(type="log", title_text="relative error vs closed form", exponentformat="power")
fig.update_layout(legend=dict(x=0.02, y=0.3))
print(render(fig, height=430))
```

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

**Where pathwise breaks for a vanilla.** Even a plain call shows the limit: its payoff $\max(S_T - K, 0)$ is piecewise linear in $S_T$, so the pathwise *gamma* is identically zero on every path, and the mass that gamma measures sits on the kink, which no path lands on exactly. A finite difference on the same Monte Carlo price with the same key does recover gamma, because a bump moves paths *across* the kink; so does smoothing the payoff. §6.4 measures this next to the other engines; the general rule is in [Gradients § 2](gradients.md#2-where-plain-autodiff-breaks).

**When pathwise fails:** Discontinuous payoffs (digital options, barrier knock-in/out). The derivative of an indicator function is zero almost everywhere and infinite at the barrier — the estimator has zero variance but is biased (always returns zero). VALAX addresses this via smooth sigmoid approximations to barriers in `valax/pricing/mc/payoffs.py`. The alternative **likelihood ratio method** differentiates the probability density instead of the payoff, but is not yet implemented.

### 6.4 Greeks Across Engines: Autodiff and Finite Differences

The same Greek can be taken from any engine, by autodiff or by bumping, and the
two methods fail in different places. The figure prices a one-year call
(strike 100, 20% vol, 3% rate) at 13 spots from 70 to 130 with four engines
— the closed form, the Crank–Nicolson PDE (300 × 200), the CRR tree (400
steps) and Monte Carlo (50,000 paths, one fixed key) — and takes five Greeks
from each by autodiff and by central differences (bumps of 1 in spot and 1 vol
point). Each cell is the worst error over the 13 spots, scaled by the largest
value of that Greek, against the closed-form Greeks.

- **Closed form: autodiff is exact** (errors around $10^{-15}$); bumping costs
  three to four digits even at a sensible bump (§6.2).
- **PDE: autodiff is right for every Greek** (worst case $3\times10^{-4}$),
  because the read-off is a smooth interpolant and nothing that places the
  grid — spot, vol, expiry — is differentiated
  ([PDE design](../architecture/pde-design.md)). Until 2026-12 the grid width
  moved with vol, so nodes slid past the strike as vol moved and the price
  was wiggly on that scale: autodiff volga was 94% wrong away from the money
  and did not improve with a finer grid
  ([Numerical Pitfalls entry 7](../architecture/numerical-pitfalls.md#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input)).
  Bumping is a different matter: each bumped `pde_price` still builds its
  grid at the bumped input, so a 1-point vol bump is an average over node
  crossings (4% here) and a converged bump lands on the wiggle. To bump,
  hold the grid fixed
  ([PDE guide](../guide/pde.md#the-grid-is-not-differentiated-and-can-be-held-fixed));
  § 6.5 shows both routes with the grid per price and frozen.
- **Tree: autodiff fails for every Greek that moves a node across the
  strike.** At a fixed number of steps the tree price is piecewise *linear* in
  spot: each terminal node scales with spot and its payoff has a kink, so
  autodiff returns the slope of the local piece. Gamma is exactly zero, delta
  jumps by about one node's probability each time a node crosses the strike,
  and vanna, the vol-derivative of that delta, is wrong by more than 100%. The nodes also move with vol, so vega and volga carry
  the same kind of error. The bottom panel shows the delta error falling only
  like $1/\sqrt{n}$ and changing sign, while a bump wider than the node
  spacing averages over the kinks and converges like $1/n$, until it reaches
  the bump's own truncation error (about $6\times10^{-5}$ for a 1-unit
  bump, beyond 800 steps). With a 1-unit bump
  (about one node spacing at 400 steps) even the bumped gamma and volga still
  oscillate.
- **Monte Carlo: pathwise gamma is zero, and vanna and volga cannot be taken
    by autodiff at all.** Gamma vanishes for the reason in §6.3. The
    second-order vol Greeks raise: `greeks()` takes them as reverse over
    reverse, which diffrax's default adjoint does not support, and the
    forward-over-reverse route diffrax documents needs its `DirectAdjoint`
    because the path generator saves every time step. Switching the adjoint
    would make them run but not make them
    right: a pathwise *second* derivative of the kinked payoff drops the mass of
    paths crossing the strike, so vanna and volga come out biased rather than
    zero (in a test with diffrax's `DirectAdjoint`, volga −9.7 against an exact
    2.4); smoothing the payoff kink restores them
    ([Numerical Pitfalls entry 8](../architecture/numerical-pitfalls.md#8-making-a-second-derivative-run-is-not-making-it-right-pathwise-greeks-of-a-kink),
    open). Delta and vega by autodiff, and every Greek by bumping with a common
    key and a 1-unit / 1-point bump, are right to Monte Carlo accuracy
    (0.5–5%); a bumped gamma does not converge as the bump shrinks, and is
    zero from $h = 10^{-3}$ down, like the pathwise one.

The working rule: autodiff for the closed form and the PDE. Bump the PDE only
on a grid held fixed (the sensitivity functions do this themselves). Bump a tree by
clearly more than one node spacing, which is an average of the same kind; for
Monte Carlo, take gamma, vanna and volga by bumping a few units or smooth the
payoff. Whichever route, check it against a convergence study of the finite
difference (the classification in
[Numerical Pitfalls entry 7](../architecture/numerical-pitfalls.md#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input)).

Both routes are one argument apart in the library: every sensitivity function
takes `mode=Reverse()` (the default), `Forward()` or
`FiniteDifference(rel_step=..., abs_step=...)`, and returns the same pytree in
each, so a convergence study is a loop over step sizes and a subtraction
([tutorial § 8](../guide/tutorial-unified-pricing.md#choosing-how-to-differentiate-mode)).
The mode changes how the function is differentiated, not the function: every
defect above is the same in every mode.

The convergence study itself is
[`derivative_study`](../api/greeks.md#derivative-convergence-study): give it
the pricer at two or more resolutions as a function of a few scalar inputs,
the point, the derivative's input positions and the exact value, and it
sweeps the bump over half-decades, finds the plateau, refines, and returns
the classification with its evidence:

```python
import jax.numpy as jnp

from valax.greeks import derivative_study, format_study
from valax.instruments.options import EuropeanOption
from valax.pricing.lattice.binomial import BinomialConfig, binomial_price


def tree(n_steps):              # x = (spot, vol, expiry), a tuple of scalars
    return lambda x: binomial_price(
        EuropeanOption(strike=jnp.asarray(100.0), expiry=x[2], is_call=True),
        x[0], x[1], jnp.asarray(0.03), jnp.asarray(0.0), BinomialConfig(n_steps=n_steps))


study = derivative_study([tree(400), tree(800)], jnp.array([70.0, 0.2, 1.0]),
                         (1, 1), reference=114.539)               # volga at spot 70
study.verdict    # 'non-smooth'
study.reason     # 'autodiff = converged bump = -21.7364 ≠ reference 114.539;
                 #  error 138 → 136 under refinement'
study.bump_ok    # False: bumping the tree is no way out
print(format_study(study))      # every step's finite difference, plateau marked
```

The PDE gave the same verdict for volga before its grid was fixed (−22.5,
2026-12); the same study now reports `"ok"` (114.533 on 600 × 400).

Besides the four verdicts it reports `"raises"` (autodiff could not run, as
for Monte Carlo vanna through diffrax) and separates a kink *at* the point —
the CRR tree at spot 100, where a node sits on the strike and autodiff takes
one one-sided slope while the central bump averages the two — from a bug.
`bump_ok` grades the finite-difference route on its own: on the PDE,
autodiff gamma is right but the converged bump is not, because a bumped spot
re-centres the grid. § 6.5 runs this study on every engine, Greek and spot.

```python exec="on" html="on" source="tabbed-right" title="greeks_across_engines_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, cached, n, render

ENGINES = ("closed form", "PDE", "tree", "Monte Carlo")
GREEKS = ("delta", "gamma", "vega", "vanna", "volga")


@cached
def greeks_across_engines(n_paths):
    import jax
    import jax.numpy as jnp
    from jax.scipy.stats import norm

    from valax.instruments.options import EuropeanOption
    from valax.models import BlackScholesModel
    from valax.pricing.analytic.black_scholes import black_scholes_price
    from valax.pricing.lattice.binomial import BinomialConfig, binomial_price
    from valax.pricing.mc.engine import MCConfig, mc_price
    from valax.pricing.pde.config import PDEConfig
    from valax.pricing.pde.solvers import pde_price

    r, q, T = jnp.asarray(0.03), jnp.asarray(0.0), jnp.asarray(1.0)
    option = EuropeanOption(strike=jnp.asarray(100.0), expiry=T, is_call=True)
    engines = {                                            # each (spot, vol) -> price
        "closed form": lambda S, v: black_scholes_price(option, S, v, r, q),
        "PDE": lambda S, v: pde_price(option, S, v, r, q, PDEConfig(n_spot=300, n_time=200)),
        "tree": lambda S, v: binomial_price(option, S, v, r, q, BinomialConfig(n_steps=400)),
        "Monte Carlo": lambda S, v: mc_price(option, S, BlackScholesModel(vol=v, rate=r, dividend=q),
                                             MCConfig(n_paths=n_paths, n_steps=50), jax.random.PRNGKey(0)),
    }

    def autodiff(f):
        d_S, d_v = jax.grad(f, 0), jax.grad(f, 1)
        return {"delta": d_S, "gamma": jax.grad(d_S, 0), "vega": d_v,
                "vanna": jax.grad(d_S, 1), "volga": jax.grad(d_v, 1)}

    def bumped(f, hS=1.0, hv=0.01):
        return {"delta": lambda S, v: (f(S + hS, v) - f(S - hS, v)) / (2 * hS),
                "gamma": lambda S, v: (f(S + hS, v) - 2 * f(S, v) + f(S - hS, v)) / hS ** 2,
                "vega": lambda S, v: (f(S, v + hv) - f(S, v - hv)) / (2 * hv),
                "vanna": lambda S, v: (f(S + hS, v + hv) - f(S + hS, v - hv)
                                       - f(S - hS, v + hv) + f(S - hS, v - hv)) / (4 * hS * hv),
                "volga": lambda S, v: (f(S, v + hv) - 2 * f(S, v) + f(S, v - hv)) / hv ** 2}

    def exact(S, v):
        d1 = (jnp.log(S / 100.0) + (r + v ** 2 / 2) * T) / (v * jnp.sqrt(T))
        d2, pdf = d1 - v * jnp.sqrt(T), norm.pdf(d1)
        vega = S * pdf * jnp.sqrt(T)
        return {"delta": norm.cdf(d1), "gamma": pdf / (S * v * jnp.sqrt(T)), "vega": vega,
                "vanna": -pdf * d2 / v, "volga": vega * d1 * d2 / v}

    spots, vol = jnp.linspace(70.0, 130.0, 13), jnp.asarray(0.2)
    ref = {g: jax.vmap(lambda S: exact(S, vol)[g])(spots) for g in GREEKS}
    error = lambda x, g: float(jnp.max(jnp.abs(x - ref[g])) / jnp.max(jnp.abs(ref[g])))
    out = {"ad": {}, "fd": {}}
    for name, f in engines.items():
        for method, greeks in (("ad", autodiff(f)), ("fd", bumped(f))):
            for g in GREEKS:
                try:
                    out[method][name, g] = error(jax.vmap(lambda S: greeks[g](S, vol))(spots), g)
                except (ValueError, TypeError) as e:   # not differentiable this way: record it
                    out[method][name, g] = type(e).__name__

    # Delta of the tree as the step count grows: autodiff vs a 1-unit bump.
    S0 = jnp.asarray(100.0)
    steps = [25 * 2 ** k for k in range(8)]
    true_delta = exact(S0, vol)["delta"]
    tree = lambda m: (lambda S: binomial_price(option, S, vol, r, q, BinomialConfig(n_steps=m)))
    out["steps"] = steps
    out["tree_ad"] = [float(jax.grad(tree(m))(S0) - true_delta) for m in steps]
    out["tree_fd"] = [float((tree(m)(S0 + 1.0) - tree(m)(S0 - 1.0)) / 2 - true_delta) for m in steps]
    return out


d = greeks_across_engines(n(50_000, 10_000))
ad, fd = d["ad"], d["fd"]
# Self-checks: each claim in the text. The tree and Monte Carlo checks pin known
# defects: when one is fixed its assertion fails, and the text must change with it.
assert all(ad["closed form", g] < 1e-10 for g in GREEKS)
assert all(ad["PDE", g] < 1e-3 for g in GREEKS)        # grid placement detached (2026-12)
assert fd["PDE", "volga"] < 0.1
assert ad["tree", "gamma"] == 1.0 and ad["tree", "vanna"] > 0.5 and ad["Monte Carlo", "gamma"] == 1.0
assert isinstance(ad["Monte Carlo", "vanna"], str) and isinstance(ad["Monte Carlo", "volga"], str)
assert abs(d["tree_ad"][-1]) > 10 * abs(d["tree_fd"][-1])

fig = make_subplots(rows=2, cols=2, row_heights=[0.55, 0.45], vertical_spacing=0.16,
                    horizontal_spacing=0.1, specs=[[{}, {}], [{"colspan": 2}, None]],
                    subplot_titles=["autodiff", "finite difference (bump 1 in spot, 1 vol pt)",
                                    "tree delta error vs steps (spot 100)"])
for col, table in ((1, ad), (2, fd)):
    z = [[np.log10(max(table[e, g], 1e-16)) if not isinstance(table[e, g], str) else None
          for g in GREEKS] for e in ENGINES]
    text = [[("fails" if isinstance(table[e, g], str) else f"{table[e, g]:.0e}") for g in GREEKS]
            for e in ENGINES]
    fig.add_heatmap(z=z, x=list(GREEKS), y=list(ENGINES), text=text, texttemplate="%{text}",
                    colorscale="RdYlGn_r", zmin=-12, zmax=0, showscale=(col == 2),
                    colorbar=dict(title="log10 error", len=0.5, y=0.78),
                    hovertemplate="%{y} · %{x}<br>error %{text}<extra></extra>", row=1, col=col)
    fig.update_yaxes(autorange="reversed", showticklabels=(col == 1), row=1, col=col)
steps = np.array(d["steps"], dtype=float)
fig.add_scatter(x=steps, y=np.abs(d["tree_ad"]), mode="lines+markers", name="autodiff",
                line=dict(color=ACCENT, width=2), row=2, col=1)
fig.add_scatter(x=steps, y=np.abs(d["tree_fd"]), mode="lines+markers", name="bump 1",
                line=dict(color=BLUE, width=2), row=2, col=1)
fig.add_scatter(x=steps, y=abs(d["tree_ad"][1]) * np.sqrt(steps[1] / steps), name="∝ 1/√n",
                line=dict(color="white", dash="dash", width=1), row=2, col=1)
fig.add_scatter(x=steps, y=abs(d["tree_fd"][1]) * steps[1] / steps, name="∝ 1/n",
                line=dict(color="white", dash="dot", width=1), row=2, col=1)
fig.update_xaxes(type="log", title_text="tree steps n", row=2, col=1)
fig.update_yaxes(type="log", title_text="|delta error|", exponentformat="power", row=2, col=1)
fig.update_layout(legend=dict(x=0.82, y=0.38), margin=dict(t=50))
print(render(fig, height=720))
```

### 6.5 Which Greeks to Trust, per Engine

<!-- coverage-map -->

The § 6.4 figure measures errors at one bump size. This map applies the
[convergence study](../api/greeks.md#derivative-convergence-study) to every
cell instead: the same one-year call (strike 100, vol 20%, rate 3%) through
the closed form, the PDE (300×200 → 600×400; once with the grid each price
builds for itself, once on the grid frozen at the base point), the CRR tree
(400 → 800 steps) and Monte Carlo (10k → 40k paths, fixed key), for six Greeks — theta as
$-\partial V/\partial T$ — at spots 70, 100 and 130. The top panel is
autodiff's verdict; the bottom one grades the other route, the finite
difference shrunk until it converges. Hover a cell for the numbers, the
reason and the [§ 5.8](../roadmap.md#58-autodiff-greeks-through-numerical-engines)
roadmap item that owns a defect.

| Verdict | Meaning |
|---|---|
| ok | autodiff matches the closed form (1% for PDE and tree, 5% for Monte Carlo) |
| discretisation | autodiff = converged bump ≠ closed form, and refinement reduces the error |
| non-smooth | autodiff = converged bump ≠ closed form without improving, the bump never converges, or a kink sits at the point |
| raises | autodiff cannot run |
| bug | autodiff ≠ converged bump (none today) |

Nothing is computed here: the figure reads `tests/golden/engine_derivatives.csv`,
which `tests/test_greeks/test_engine_derivatives.py` re-measures cell by cell.
A change in any verdict fails that test until the file is regenerated
(`REGEN_GOLDEN=1`), and every defective cell must name its owner, so this map
moves with the code.

```python exec="on" html="on" source="tabbed-right" title="engine_derivatives_map.py"
import csv

from plotly.subplots import make_subplots
from _figures import REPO_ROOT, render

with open(REPO_ROOT / "tests/golden/engine_derivatives.csv", newline="") as fh:
    rows = list(csv.DictReader(fh))
engines = list(dict.fromkeys(r["engine"] for r in rows))
greeks = list(dict.fromkeys(r["greek"] for r in rows))
spots = list(dict.fromkeys(r["spot"] for r in rows))
assert len(rows) == len(engines) * len(greeks) * len(spots)
cell = {(r["engine"], r["greek"], r["spot"]): r for r in rows}

# Discrete colour per outcome: green right, amber converging, coral wrong, violet raises.
AUTODIFF = {"ok": (0, "ok"), "discretisation": (1, "disc."), "non-smooth": (2, "non-smooth"),
            "bug": (2, "bug"), "raises": (3, "raises"), "consistent": (1, "—")}
BUMP = {"True": (0, "ok"), "False": (2, "wrong"), "": (2, "no plateau")}
SCALE = [(0.0, "#2e7d4f"), (0.25, "#2e7d4f"), (0.25, "#ffb300"), (0.5, "#ffb300"),
         (0.5, "#ff7a6b"), (0.75, "#ff7a6b"), (0.75, "#9575cd"), (1.0, "#9575cd")]


def fmt(value):
    return f"{float(value):.6g}" if value else "—"


x = [[g for g in greeks for _ in spots], [f"S={float(s):g}" for _ in greeks for s in spots]]
fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                    subplot_titles=["autodiff", "converged finite difference"])
for row, (field, legend) in enumerate((("verdict", AUTODIFF), ("bump_ok", BUMP)), start=1):
    z, text, hover = [], [], []
    for e in engines:
        cells = [cell[e, g, s] for g in greeks for s in spots]
        z.append([legend[c[field]][0] for c in cells])
        text.append([legend[c[field]][1] for c in cells])
        hover.append([
            f"{e} · {c['greek']} · spot {float(c['spot']):g}<br>"
            f"autodiff {fmt(c['autodiff'])} · bump {fmt(c['plateau'])} · "
            f"exact {fmt(c['reference'])}<br>{c['reason']}"
            + (f"<br>owner: {c['owner']}" if c["owner"] else "")
            for c in cells])
    fig.add_heatmap(z=z, x=x, y=engines, text=text, texttemplate="%{text}",
                    customdata=hover, hovertemplate="%{customdata}<extra></extra>",
                    colorscale=SCALE, zmin=-0.5, zmax=3.5, showscale=False,
                    xgap=2, ygap=2, row=row, col=1)
    fig.update_yaxes(autorange="reversed", row=row, col=1)
fig.update_layout(margin=dict(t=40, b=40))
print(render(fig, height=620))
```

The map reads as § 6.4 does, with things a single bump could not show. On
the PDE with the grid built per price, autodiff is right everywhere while
the converged bump is wrong for gamma, vanna and volga (a bumped price
re-centres and re-sizes its grid); on the grid built at the base point and
held fixed (`build_dynamic_config`), both routes are right in every cell —
the same discrete function, differentiated two ways. The tree at spot 100 has
a node on the strike: autodiff returns one one-sided slope and the central
bump averages the two, which the study reports as a kink at the point rather
than a bug. Monte Carlo theta raises by autodiff (the paths integrate up to
the expiry being differentiated) while its converged bump is right.
