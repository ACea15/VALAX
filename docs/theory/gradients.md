[← Models & Theory index](index.md)

# Gradients: How Sensitivities Flow

Every sensitivity VALAX reports — a Greek, a bucketed DV01, a vega in quote
space, a calibration's quote Jacobian — is a derivative of one composite
function. This page is the general theory of how that derivative crosses each
kind of computation the composite contains:

- **explicit code**, by plain autodiff (§1);
- the places where plain autodiff **breaks**, and the fixes (§2);
- a **solve** (root-find, least squares, minimisation), by the implicit
  function theorem (§3);
- **time stepping and fixed-point passes**, by differentiating the steps
  actually taken (§4);
- a **chain of solves**, by the adjoint sweep (§5);
- and how VALAX computes each derivative **two ways** and checks one against
  the other (§6).

Calibration is the main specialisation, but not the only one: a root-find
inside a pricer (Jamshidian's decomposition, an implied-vol inversion) is the
same §3, and a curve bootstrap is §3 applied once. [Calibration
Chains](calibration-chains.md) is the specification of §3–§6 for calibration
levels; §7 lists the other specialisations and where each is documented.
Terminology (*autodiff* vs *AAD*) follows
[Greeks § 6.2](greeks.md#62-automatic-differentiation).

```mermaid
flowchart LR
    Q{"what does the<br/>computation do?"}
    E["<b>explicit code</b><br/>closed forms, payoffs,<br/>curve interpolation"]
    S["<b>converged solve</b><br/>R(θ, x) = 0"]
    T["<b>fixed number of steps</b><br/>MC paths, PDE march,<br/>fixed-point passes"]
    D["<b>discontinuity</b><br/>barrier, digital,<br/>grid placement"]
    E1["plain reverse mode<br/>§1"]
    S1["implicit function theorem<br/>one transposed solve · §3"]
    T1["differentiate the steps taken<br/>§4"]
    D1["smooth or detach first<br/>§2"]
    Q --> E --> E1
    Q --> S --> S1
    Q --> T --> T1
    Q --> D --> D1
```

## 1. Through explicit code

A price is a composite $V = f_K \circ \cdots \circ f_1(x)$ of elementary
operations. Autodiff applies the chain rule to that graph exactly, to
floating-point round-off. JAX evaluates the chain rule in either direction:

**Forward mode** (`jax.jvp`) pushes a tangent $\dot x$ forward,
$\dot V = J_K \cdots J_1 \dot x$. One pass gives one *directional* derivative
of every output.

**Reverse mode** (`jax.vjp`, `jax.grad`) pulls a cotangent back,
$\bar x = J_1^{\top} \cdots J_K^{\top} \bar V$. One pass gives the derivative
of one output with respect to *every* input. A price is one output and its
risk factors are many inputs, so reverse mode is the default for first-order
risk: one backward pass, at about 2–4× the cost of the price, returns every
sensitivity, where central finite differences need $2N$ prices for $N$ factors.

Three consequences shape the whole library:

- **Pytrees are differentiable containers.** Every curve, surface, model and
  `MarketState` is an `equinox.Module`, so `jax.grad` returns a cotangent with
  the same structure as its input: a gradient with respect to a `MarketState`
  is a `MarketState`-shaped object holding a delta for every pillar, vol node
  and spot. Static fields (day counts, ids, `is_call`) carry no cotangent.
- **Second order is nested first order.** `jax.hessian` is forward-over-reverse:
  a full $N \times N$ block costs about $N$ reverse passes
  (`keyed_sensitivities(..., second_order=True)`).
- **Forward mode is used where one direction is wanted.** A revaluation grid
  needs the derivative along a shift direction, not the full gradient, so it
  uses `jax.jvp` ([Revaluation Grids](../risk-revaluation-grids.md)).

## 2. Where plain autodiff breaks

Autodiff differentiates the program, not the mathematics. Where the two
disagree, the program has to be written so its derivative is the one wanted.

| Problem | Symptom | Fix in VALAX | Owner page |
| --- | --- | --- | --- |
| Discontinuous payoff (barrier, digital) | pathwise derivative is zero almost everywhere | sigmoid smoothing of the indicator; likelihood-ratio method planned | [Greeks § 6.3](greeks.md#63-pathwise-method-for-mc-greeks), [Monte Carlo](../guide/monte-carlo.md#when-pathwise-fails-discontinuous-payoffs) |
| Grid placed on the differentiated input | PDE gamma identically zero (price piecewise-linear between nodes) | build the grid on `stop_gradient(spot)`; only the read-off stays live. Shields autodiff only: a bumped re-price still moves the grid unless it is passed in (`dynamic_config`; entry 7 below) | [PDE design](../architecture/pde-design.md) |
| Mesh or nodes that move with vol or spot (**fixed for every PDE; open for the trees**) | PDE volga was wrong away from the money (until 2026-12); CRR-tree gamma zero, vanna and volga wrong; Hull-White-tree volga 3.7% low in the money; a converged finite difference agrees with autodiff, and both stay wrong under refinement | every PDE (equity, Heston, short-rate): each input that places or sizes the grid detached in the grid builder, and the grid passed in and held fixed for bumps and recalibrations (`dynamic_config`); planned: reworked tree Greeks | [Numerical Pitfalls 7](../architecture/numerical-pitfalls.md#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input) |
| Pathwise second derivative of a kinked payoff (**open**) | Monte Carlo gamma zero; vanna and volga raise (diffrax's default adjoint), or run biased with `DirectAdjoint` | not yet fixed: bump a few units with a common key, or smooth the payoff | [Numerical Pitfalls 8](../architecture/numerical-pitfalls.md#8-making-a-second-derivative-run-is-not-making-it-right-pathwise-greeks-of-a-kink) |
| `jnp.where` masking a non-finite branch | NaN gradient although the value is finite | the double-where pattern | [JAX Patterns § 3](../architecture/jax-patterns.md#3-the-double-where-autodiff-safety-pattern) |
| Numerical guard with a flat region | zero or undefined gradient | guards that stay smooth (`jnp.maximum(x, tiny)`) | [JAX Patterns § 4](../architecture/jax-patterns.md#4-numerical-guards-that-dont-poison-autodiff) |
| Differentiating through a failed solve | the implicit derivative's linear solve raises inside `jit` / `vmap` | guarded solves (§3.4) | this page |

`stop_gradient` is never a workaround for a broken derivative — that would
break the Greek-consistency invariant
([Architecture](../architecture/overview.md#invariants-for-contributors)). It is
used only where the dropped term is genuinely not part of the derivative
wanted: a numerical scaffold (grid placement), a solver's starting point (§3.4),
or a diagnostic computed alongside the value. What it does and does not do
(it shields autodiff, not bumps) is
[JAX Patterns § 7](../architecture/jax-patterns.md#7-stop_gradient-and-numerical-scaffolds).

## 3. Through a solve: the implicit function theorem

### 3.1 Unrolling vs the implicit derivative

Suppose part of the computation solves $R(\theta, x) = 0$ for $\theta$ given
inputs $x$, by Newton, Levenberg–Marquardt or BFGS. Autodiff could
differentiate the iterations themselves ("unrolling"), but that derivative
depends on the solver's path, costs memory proportional to the iteration
count, and is only as accurate as the last iterate's derivative. The quantity
wanted is the derivative of the **solution map** $x \mapsto \theta^*(x)$, and
the implicit function theorem gives it from the solution alone.

### 3.2 The theorem

At a solution $\theta^*$ with $\partial R/\partial\theta$ invertible,
differentiating $R(\theta^*(x), x) = 0$ gives

$$
\frac{d\theta^*}{dx} = -\left(\frac{\partial R}{\partial \theta}\right)^{-1}
\frac{\partial R}{\partial x} .
$$

Risk needs the reverse-mode form. For a scalar $V$ that reads $\theta^*$, with
cotangent $\bar\theta = \partial V/\partial\theta$:

$$
\left(\frac{\partial R}{\partial \theta}\right)^{\!\top}\lambda = \bar\theta,
\qquad
\bar x = -\left(\frac{\partial R}{\partial x}\right)^{\!\top}\lambda .
$$

The **adjoint** $\lambda$ is the solve's shadow price: the change in $V$ per
unit of residual. Three properties make this the right tool:

- **One linear solve per cotangent**, whatever the number of inputs and
  however many iterations the solver took. $d\theta^*/dx$ is never formed.
- **$\bar x$ is one vector-Jacobian product** of $R$ with respect to all its
  inputs at once. When $x$ splits into blocks (quotes, upstream objects,
  held-fixed inputs), one VJP returns every block's share.
- **The optimiser is never differentiated**, so the derivative is the same
  whichever algorithm or starting point found $\theta^*$.

### 3.3 Least squares and constrained fits

A fit minimises $\Phi(\theta) = \tfrac12\, r(\theta, x)^{\top} W r(\theta, x)$,
which has no residual equal to zero. It enters the theorem through its
first-order condition, which is a square system:

$$
R(\theta, x) := \nabla_\theta \Phi = J^{\top} W r = 0, \qquad
\frac{\partial R}{\partial \theta} = J^{\top} W J + \sum_k (W r)_k\, \nabla^2_{\theta} r_k,
\qquad J = \frac{\partial r}{\partial \theta}.
$$

VALAX keeps the **full** Hessian, not the Gauss–Newton term $J^\top W J$: the
two coincide only on a perfect fit, and the full form keeps the derivative
correct when the fit is not tight. Stationarity is invariant under a smooth
reparametrisation at an interior optimum, so a solver's unconstrained
coordinates (log-volatilities, a $\tanh$-mapped correlation) can be used
directly. A **constrained** fit uses the KKT system on its active set; the
theorem holds while the active set does not change.

### 3.4 Preconditions, and what happens without them

The theorem needs a **solution** and an **invertible** $\partial R/\partial\theta$.

- **Convergence.** At a non-solution the formula differentiates a system nobody
  solved, and every downstream sensitivity is meaningless. Every VALAX solve
  therefore reports a traceable convergence flag alongside its value.
- **Conditioning.** The transposed solve loses roughly
  $\log_{10}\kappa(\partial R/\partial\theta)$ of the 16 significant digits,
  so each calibration reports the condition number of its Jacobian.
- **Guarded solves.** Differentiating a *failed* solve makes the implicit
  linear solve raise inside `jit` / `vmap`, aborting a whole batch for one bad
  input. The Hull–White Jamshidian root shows the pattern: a gradient-free probe
  solve decides `ok`; the differentiable solve then runs on
  `where(ok, real input, detached stand-in)`. On the healthy path the price
  and gradient are exactly those of the unguarded solve; on failure the result
  is NaN, selected with a `where` rather than a NaN multiplier, so no NaN
  cotangent reaches the linear solve.
- **Starting points are detached.** Initial guesses pass through
  `stop_gradient`: the solution does not depend on where the solver started.

### 3.5 How VALAX implements it

Two implementations, deliberately independent (§6):

- **Inside the solver.** Every calibration solve goes through `run_solver`
  (`valax.calibration.settings`), which calls `optimistix` with its default
  `ImplicitAdjoint`. `jax.grad` through the solve then applies §3.2
  automatically. The inputs to be differentiated must reach the residual
  through the solver's `args`, not a Python closure, or the adjoint cannot see
  them. The same mechanism serves solves inside pricers
  (`hull_white_swaptions`, `g2pp_swaptions`, `bachelier_implied_vol`).
- **As an explicit step.** `level_adjoint` (`valax.calibration.level`) performs
  one theorem step by hand: $(\partial R/\partial\theta)^\top$ is a
  `lineax.FunctionLinearOperator` built from a VJP, so the transposed system is
  solved without ever materialising or transposing a Jacobian, and the input
  contraction is a second VJP. It returns $\lambda$, the input cotangents and
  the residual norm at the solution.

## 4. Through time stepping and fixed points

Not every iterative computation is a solve. A Monte Carlo path, a PDE time
march and a fixed number of fixed-point passes are **explicit** functions of
their inputs: the derivative wanted is the derivative of the steps actually
taken, so they are differentiated by unrolling.

- **Monte Carlo (pathwise).** `jax.grad` flows through path generation, payoff
  and discounting with the random draws held fixed, which gives the pathwise
  estimator $\partial_\theta \mathbb{E}[g(S_T)] = \mathbb{E}[g'(S_T)\,\partial_\theta S_T]$
  ([Greeks § 6.3](greeks.md#63-pathwise-method-for-mc-greeks)). `diffrax`
  paths are differentiated with diffrax's default `RecursiveCheckpointAdjoint`
  (backpropagation through the discretised solve, with checkpointing to bound
  memory). Hand-written schemes (Heston QE, exact Hull–White, G2++, Cheyette,
  local vol, SLV) are a `lax.scan` and differentiate as one. Reusing the same PRNG key keeps every
  Greek consistent with its price.
- **PDE.** The backward march is a single `lax.scan`, and reverse mode runs it
  backwards, storing one grid of values per time step. Implicit steps call
  `lineax` tridiagonal solves, which have their own adjoints.
- **Fixed-point passes.** The SLV leverage $L_K = G(\cdots G(L_0))$ is never an
  exact fixed point (each pass carries Monte Carlo noise), so the theorem's
  hypothesis fails and VALAX differentiates the $K$ passes actually run
  ([Calibration Chains § I.8](calibration-chains.md#i8-fixed-point-levels)).

**Memory.** Reverse mode through $n$ steps stores $O(n)$ intermediate states.
Apart from diffrax's checkpointing, VALAX does not use `jax.checkpoint` today;
it is the remedy if a long scan's tape becomes the bottleneck
([JAX Patterns](../architecture/jax-patterns.md)).

## 5. A chain of solves: the adjoint sweep

### 5.1 The forward chain

Most risk crosses several solves in sequence. Each stage $k$ solves for
$\theta_k$ given its own inputs $x_k$ and the stages before it:

$$
R_k\big(\theta_k;\ x_k,\ \theta_{<k}\big) = 0 \quad (k = 1, \dots, K),
\qquad V = F(\theta_1, \dots, \theta_K).
$$

The price may read any stage directly, not only the last.

### 5.2 The reverse sweep

One reverse pass through $F$ seeds a running cotangent $\bar\theta_k$ on every
stage. The stages are then visited from last to first. For each stage $k$:

1. **Solve** $(\partial R_k/\partial\theta_k)^\top\lambda_k = \bar\theta_k$.
2. **Hand back** $-(\partial R_k/\partial\theta_j)^\top\lambda_k$ to the
   running cotangent of every earlier stage $j < k$.
3. **Report** $\bar x_k = -(\partial R_k/\partial x_k)^\top\lambda_k$, the
   sensitivity to the stage's own inputs.

Steps 2 and 3 are one VJP. By the time a stage is visited, every later stage
has already handed it its share, so its cotangent is complete. The output is
the sensitivity to every stage's inputs from one pass through $F$ and one
transposed solve per stage. Applied to a curve → vol → model calibration it
looks like this:

```mermaid
flowchart TB
    subgraph FWD["Forward · prices flow through three solves"]
        direction LR
        QC[/"curve quotes q_c"/]
        QV[/"vol quotes q_v"/]
        P[/"fixed inputs p"/]
        C["<b>Curves θ_c</b><br/>1a · solve R_c=0"]
        VO["<b>Vol objects θ_v</b><br/>1b · solve R_v=0"]
        M["<b>Model θ_m</b><br/>2 · solve R_m=0"]
        V["<b>Price V</b><br/>e.g. PDE"]
        QC --> C
        QV --> VO
        P --> M
        C --> VO --> M --> V
        C -. "curves also enter the model and the price directly" .-> V
    end

    subgraph ADJ["Adjoint · risk flows back by the IFT, right to left"]
        direction RL
        A1["<b>1 · price adjoint</b><br/>∂V/∂θ_m, direct ∂V/∂θ_c"]
        A2["<b>2 · solve for λ_m</b><br/>risk to p"]
        A3["<b>3 · solve for λ_v</b><br/>vega to q_v"]
        A4["<b>4 · solve for λ_c</b><br/>delta to q_c"]
        A1 ==> A2 ==> A3 ==> A4
    end

    FWD ~~~ ADJ
    classDef adj stroke:#4f8cff,stroke-width:2px
    class A1,A2,A3,A4 adj
    linkStyle 7,8,9 stroke:#4f8cff,stroke-width:3px
```

The hand-back in step 2 is what makes the sweep more than a sequence of
independent derivatives. The vol level was fitted on forwards read from the
curves, so its $\lambda_v$ hands **curve** risk back to the curve quotes; the
model was fitted to the vol surface, so $\lambda_m$ hands **vega** back to the
vol quotes. Bumping each quote and recalibrating the whole chain would capture
the same effects at the cost of one full recalibration per quote.

### 5.3 Linearity: one sweep for a book

Every step of the sweep is linear in its seed. For a book
$V_{\text{book}} = \sum_i n_i V_i$ priced off the same chain,

$$
\bar\theta_{k,\text{book}} = \sum_i n_i\, \bar\theta_{k,i} ,
$$

so the shared stages are swept **once** with the summed cotangent, not once
per trade. Only stages that differ per trade (a per-trade model) are swept per
trade.

## 6. Two routes, one answer

The same derivative is available two independent ways:

| | Explicit sweep (§5.2) | Autodiff through the solves |
| --- | --- | --- |
| How | visits each stage and applies §3.2 by hand | `jax.grad` of $x \mapsto F(\text{solve}(x))$, each solver contributing its own implicit adjoint (§3.5) |
| Reports | per-stage $\lambda_k$, residuals, stationarity | only the final gradient |
| Fails when | a stage's $\partial R/\partial\theta$ is singular or badly conditioned | a calibrator is not traceable end to end |

They share no differentiation code and fail in different ways, so agreement to
solver tolerance validates both. VALAX reports both and the mismatch rather
than silently preferring one (decision D1 in
[Calibration, Pricing & Risk](../architecture/calibration-pricing-risk.md#3-decisions)).
Neither survives a non-converged solve (§3.4).

**Finite differences** appear only in tests, as a third, independent check
(autodiff vs bump-and-reprice to `rtol ≈ 1e-4`), never as a production
fallback.

**Seeing it.** A 2Y-into-5Y Bermudan payer, priced by PDE under a Hull–White
model bootstrapped per trade on its three co-terminal swaptions, on a market
calibrated from curve quotes (OIS and 3M swaps) and swaption-cube vols: the
full chain of the [diagram in § 5](#5-a-chain-of-solves-the-adjoint-sweep).
The top panel is the trade's quote risk by both routes, per quote, for the
largest twenty of the 42 quotes: bars for the explicit sweep, markers for
autodiff through every solve. The middle panel is their absolute difference on
a log scale, at the level of solver tolerance. The bottom panel is the vega
profile: the sensitivity to each co-terminal's target price, read off the same
sweep through zero-valued target shifts
([Calibration Chains § I.10](calibration-chains.md#i10-per-trade-model-levels-and-the-vega-profile)).
Here the first co-terminal carries most of the exposure (about 0.96 per unit
of its price), the two later ones about a quarter each.

```python exec="on" html="on" source="tabbed-right" title="quote_risk_routes_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, TEAL, cached, render


@cached
def quote_risk_two_routes():
    import jax.numpy as jnp

    import valax
    from valax.calibration import (calibrate_market, calibrate_model, coterminal_swaptions,
                                   positive, swaption_basket_node)
    from valax.calibration.chain import CalibrationChain
    from valax.greeks.quote_risk import quote_risk_adjoint, quote_risk_autodiff, reconcile_quote_risk
    from valax.instruments.rates import BermudanSwaption
    from valax.market import (QuoteSet, RatesVolSpec, RatesWorldSpec, SeedRegistry,
                              default_config, rates_vol_snapshot)
    from valax.models.hull_white import HullWhiteModel
    from valax.pricing.pde.config import PDEConfig

    vol_spec = RatesVolSpec(expiry_years=(1, 2, 5), tenor_years=(2, 5), cap_years=(1,))
    snap, world = rates_vol_snapshot(
        SeedRegistry(master_seed=7, library_version=valax.__version__), default_config(),
        RatesWorldSpec(pillar_years=(1, 2, 3, 5, 7, 10)), vol_spec, bp_noise=0.5, vol_bp_noise=0.5)
    chain = CalibrationChain(nodes=snap.chain.nodes[:2])               # curves -> cube
    quotes = snap.quotes.select(chain.quote_keys)

    ref = int(world.rates.reference_date)
    trade = BermudanSwaption(
        exercise_dates=jnp.array([ref + 365 * k for k in (2, 3, 4)], jnp.int32),
        fixed_dates=jnp.array([ref + 365 * k for k in range(3, 8)], jnp.int32),
        strike=jnp.asarray(0.03), notional=jnp.asarray(1.0), day_count=world.rates.day_count,
        discount_id=world.discount_id, forward_id=world.forward_id)
    basket = coterminal_swaptions(trade)
    targets = tuple(f"HW.TARGET.{i}" for i in range(len(basket)))
    hw = swaption_basket_node(
        "hw", template=HullWhiteModel(mean_reversion=jnp.asarray(0.03), volatility=jnp.asarray(0.008)),
        basket=basket, cube_id=vol_spec.cube_id, transforms={"volatility": positive()},
        fixed_fields={"mean_reversion": "HW.MEAN_REVERSION"}, target_keys=targets,
        mode="coterminal_bootstrap")
    fixed = snap.fixed.merge(QuoteSet.from_dict({"HW.MEAN_REVERSION": 0.03, **{k: 0.0 for k in targets}}))

    calibrated = calibrate_market(chain, quotes, fixed, strict=True)
    fit = calibrate_model(hw, quotes, calibrated.market, fixed, strict=True)
    pde = PDEConfig(n_spot=100, n_time=60)
    adjoint = quote_risk_adjoint(trade, None, calibrated, model_result=fit, method="pde", config=pde)
    autodiff = quote_risk_autodiff(trade, None, chain, quotes, fixed, model_node=hw,
                                   method="pde", config=pde)
    keys = list(adjoint.quotes.keys())
    return dict(keys=keys, adjoint=jnp.array([adjoint.quotes[k] for k in keys]),
                autodiff=jnp.array([autodiff.quotes[k] for k in keys]),
                profile=jnp.array([adjoint.fixed[k] for k in targets]),
                agree=reconcile_quote_risk(adjoint, autodiff, rtol=1e-6, atol=1e-10).ok)


d = quote_risk_two_routes()
adj, auto = d["adjoint"], d["autodiff"]
# Self-check: the two independent routes agree to solver tolerance on every quote.
assert d["agree"] and np.abs(adj - auto).max() < 1e-8 * np.abs(adj).max()

top = np.argsort(-np.abs(adj))[:20]
labels = [d["keys"][i].removeprefix("USD.") for i in top]
per_bp = 1e-4 * 1e6                                    # per 1 bp of quote, per 1M notional
fig = make_subplots(rows=2, cols=2, row_heights=[0.65, 0.35], column_widths=[0.76, 0.24],
                    vertical_spacing=0.06, horizontal_spacing=0.08,
                    specs=[[{}, {"rowspan": 2}], [{}, None]],
                    subplot_titles=["quote risk (PV per +1 bp of quote, 1M notional)",
                                    "vega profile ∂V/∂T_k", "|adjoint − autodiff|"])
fig.add_bar(x=labels, y=per_bp * adj[top], name="adjoint sweep", marker_color=BLUE, row=1, col=1)
fig.add_scatter(x=labels, y=per_bp * auto[top], mode="markers", name="autodiff through the solves",
                marker=dict(color=ACCENT, size=9, symbol="diamond"), row=1, col=1)
fig.add_scatter(x=labels, y=np.maximum(np.abs(adj - auto)[top], 1e-18), mode="markers",
                marker=dict(color=TEAL, size=7), showlegend=False, row=2, col=1)
fig.add_bar(x=[f"co-term. {i + 1}" for i in range(len(d["profile"]))], y=d["profile"],
            marker_color=ACCENT, showlegend=False, row=1, col=2)
fig.update_yaxes(type="log", exponentformat="power", row=2, col=1)
fig.update_xaxes(showticklabels=False, row=1, col=1)            # same quotes, labelled below
fig.update_xaxes(tickangle=-45, row=2, col=1)
fig.update_layout(legend=dict(orientation="h", y=1.1))
print(render(fig, height=640))
```

## 7. Specialisations

| Where it applies | What is differentiated | Theory | Implementation |
| --- | --- | --- | --- |
| Any `price()` route | price → every declared market entry (§1) | this page | `valax.greeks.market_risk` |
| Book risk on a `MarketState` | group PV → keyed factors, first and second order (§1) | [Theory § 7.4](risk-measures.md#74-bucketed-sensitivities) | `keyed_sensitivities` |
| Curve bootstrap | curve → par quotes, one solve (§3) | [Curve Framework](curves.md) | `quote_jacobian`, `curve_adjoint`, `curve_quote_deltas` |
| Smile / surface fits | vol parameters → quoted vols and forward (§3.3) | [Volatility](volatility.md) | `vol_quote_vegas` |
| Calibration chains | price → quotes and fixed inputs through every level (§5, §6) | [Calibration Chains](calibration-chains.md) | `chain_adjoint`, `quote_risk_adjoint`, `quote_risk_autodiff`, `reconcile_quote_risk` |
| Held-fixed inputs | price → SABR β, mean reversion, convexity, target shifts (§3.2, $\bar x$ for $p$) | [Calibration Chains § I.10](calibration-chains.md#i10-per-trade-model-levels-and-the-vega-profile) | `fixed_input_adjoints` |
| Roots inside pricers | price → model and curve through the root (§3.4, §3.5) | [Hull-White Swaptions](hull-white-swaptions.md) | `hull_white_swaptions`, `g2pp_swaptions`, `bachelier_implied_vol` |
| Monte Carlo and PDE | price → model and market through the steps (§4) | [Greeks § 6.3](greeks.md#63-pathwise-method-for-mc-greeks), [Underlying Numerical Engines](pricing-methods.md) | the MC / PDE recipes |
| Revaluation grids | P&L along a shift direction, forward mode (§1) | [Revaluation Grids](../risk-revaluation-grids.md) | `revaluation_grid` |
