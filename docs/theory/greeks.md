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

**When pathwise fails:** Discontinuous payoffs (digital options, barrier knock-in/out). The derivative of an indicator function is zero almost everywhere and infinite at the barrier — the estimator has zero variance but is biased (always returns zero). VALAX addresses this via smooth sigmoid approximations to barriers in `valax/pricing/mc/payoffs.py`. The alternative **likelihood ratio method** differentiates the probability density instead of the payoff, but is not yet implemented.
