# Numerical Pitfalls & Debugging Playbook

This page is a **register of hard-won numerical lessons** — discretisation bugs
that were subtle, expensive to find, and *generalisable*. It is a different
register from the other docs:

- It is **not** [`research-ideas.md`](../research-ideas.md) — those are future
  explorations. These are mistakes already made, and almost all of them fixed;
  an entry marked **open** has been diagnosed and reproduced but not yet fixed,
  and is recorded so that nobody trusts the affected numbers in the meantime.
- It is **not** the [architecture specs](pde-design.md) — those describe how the
  code is *meant* to work. This page records how it *failed* to, and how we
  found out.

The value is twofold: the specific gotcha (so it is never reintroduced), and the
**debugging methodology** that localised it (so the next subtle discretisation
bug is cheaper to find). Each entry follows the same shape: symptom → misleading
signals → root cause → fix → the generalisable lesson.

| # | Bug | One-line lesson |
|---|---|---|
| [1](#1-a-locally-correct-operator-can-be-globally-catastrophic-the-adi-mixed-term-boundary) | ADI mixed term wrong on the boundary rows | "Unit-correct" is not "correct" — bugs hide where the tidy interior test stops |
| [2](#2-a-passing-test-at-the-default-setting-is-not-evidence-time-reversed-boundary-sampling) | Backward steppers sampled boundaries at the mirrored time level | Sweep the numerical knobs; a default can hide an error by two orders of magnitude |
| [3](#3-degenerate-fixtures-hide-first-order-errors-midpoint-sampling-of-a-kinked-curve) | Midpoint-sampled `alpha(t)` stalled Hull-White's convergence | A flat-curve fixture is degenerate — it can make a first-order term vanish identically |
| [4](#4-measure-the-convergence-order-not-the-error-cashflow-date-snapping) | Coupon-date snapping swamped a second-order scheme | Small absolute error ≠ correct; and agreeing with an engine that shares your approximation is not validation |
| [5](#5-a-value-correct-guard-with-no-derivative-jnpwhere-on-a-removable-singularity) | `jnp.where` pinned Hagan's `z/x(z)` to a constant at the money | A guard can be exact in value and empty in derivative; and two adjoints agreeing proves nothing if they share the broken primitive |
| [6](#6-graph-size-is-a-cost-an-unrolled-series-made-a-gradient-compile-for-seven-minutes) | An expanded double-sum series in the piecewise G2++ variance term | In traced code, graph size is a cost of its own — invisible to value tests and run-time benchmarks |
| [7](#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input) (**open**) | PDE grid width and tree nodes move with vol / spot, so volga (PDE) and gamma, vanna, volga (tree) are wrong by autodiff and by a converged bump | A converged finite difference that agrees with autodiff and stays wrong under refinement means the function is not smooth — a grid is part of the method; hold it constant while differentiating |
| [8](#8-making-a-second-derivative-run-is-not-making-it-right-pathwise-greeks-of-a-kink) (**open**) | Monte Carlo gamma is zero; vanna and volga raise, then run and come out biased | Making a derivative run is not making it right; a pathwise second derivative never sees a payoff kink |

## Runnable reproductions

This page is the prose register. Several of these failures also live as
**self-contained, runnable scripts** you can open and perturb — flip a solver,
tighten a tolerance, re-break the fix — in
[`examples/pitfalls/`](https://github.com/ACea15/VALAX/tree/main/examples/pitfalls).
Each script carries a SYMPTOM / ROOT CAUSE / KNOBS header and a **WAY OUT**
section, and is wrapped so it runs end-to-end even where the underlying call
diverges: the point is to *observe* the failure, not to avoid it.

| Script | Register entry |
|---|---|
| [`01_sabr_vol_convention_mismatch.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/01_sabr_vol_convention_mismatch.py) | — (calibration-convention mismatch; no PDE counterpart here) |
| [`02_where_guard_kills_the_derivative.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/02_where_guard_kills_the_derivative.py) | [entry 5](#5-a-value-correct-guard-with-no-derivative-jnpwhere-on-a-removable-singularity) |
| [`03_unrolled_series_compile_time.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/03_unrolled_series_compile_time.py) | [entry 6](#6-graph-size-is-a-cost-an-unrolled-series-made-a-gradient-compile-for-seven-minutes) |
| [`04_moving_mesh_breaks_the_derivative.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/04_moving_mesh_breaks_the_derivative.py) | [entry 7](#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input) (fixed for every PDE; open for the trees) |
| [`05_pathwise_second_derivative_of_a_kink.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/05_pathwise_second_derivative_of_a_kink.py) | [entry 8](#8-making-a-second-derivative-run-is-not-making-it-right-pathwise-greeks-of-a-kink) (open) |

---

## 1. A locally-correct operator can be globally catastrophic: the ADI mixed-term boundary

**Context.** The 2-D Heston ADI pricer (`valax/pricing/pde/`). Operator split
`L = A0 + A1 + A2`, where `A0` is the mixed second derivative
`rho*xi*v * d²V/dS dv`.

### Symptom

Every *unit* test was green, and the end-to-end pricer matched the analytic COS
oracle to `rel < 1.5e-3` **as long as `rho = 0`**. Turn correlation on and the
price was **~33% wrong** at the money — an enormous error for a term that, in
the true model, barely moves the ATM level at all.

### The misleading signals (what it was *not*)

Three observations each *individually* pointed away from the real cause:

1. **The `A0` operator had passing unit tests.** `apply_a0` was verified exact
   on `V = S·v` (`V_Sv = 1`) on a *non-uniform* grid. The operator's *interior*
   action was genuinely correct — so attention naturally went elsewhere.
2. **All three ADI schemes (Douglas, Craig–Sneyd, HV) gave the *same* wrong
   answer.** That rules out the scheme-specific correctors and points at a
   shared component — but which one?
3. **The error scaled linearly with `rho`.** Since `rho` only enters through
   `A0`'s coefficient, the error *was* the mixed term — but the mixed operator
   was "known good" from (1).

The trap: (1) proves the operator is correct *on the interior*. The bug lived on
the **boundary rows**, which the interior-only unit test deliberately excluded.

### Root cause

`apply_a0` computes the cross derivative with a **zero-ghost** fallback at the
domain edges: a value beyond the boundary is treated as `0`. On the interior
that never fires; on the four boundary rows it produces a **wrong, non-zero**
one-sided cross stencil. The spurious flux is worst at `v = v_max`, where the
coefficient `rho*xi*v_max` is largest, and it leaks into the interior through the
explicit mixed coupling — an `O(1)`, mesh-refining-away-only-slowly error.

The standard in't Hout & Foulon ADI treatment is that the mixed term is **zero on
the whole boundary**: the cross derivative is applied explicitly only and needs
no boundary data of its own, so suppressing it at the edge is both correct and
stable.

### The fix

One line in `build_operator_2d`: zero `c0` on all four edges after assembly.

```python
c0 = c0.at[0, :].set(0.0).at[-1, :].set(0.0).at[:, 0].set(0.0).at[:, -1].set(0.0)
```

Result: **33% → 0.03%** at the money, with clean second-order convergence
restored. (Regression-guarded by `test_mixed_term_is_zero_on_boundaries`.)

### The generalisable lesson

> **"Unit-correct" is not "correct". A discretisation can be exact on every
> interior node and still be catastrophically wrong because the bug lives at the
> boundary — the one place the tidy interior test omitted.**

Corollaries worth internalising:

- **Boundaries are where discretisation bugs hide.** The interior stencil is the
  part that is easy to reason about and easy to test; the boundary rows are
  where conventions, ghosts, and one-sided fallbacks live, and where "obviously
  fine" defaults (a zero ghost) are silently wrong.
- **A convenient default is a landmine.** `apply_a0`'s zero-ghost made the
  operator *runnable* everywhere, which is exactly why the bug was invisible. A
  default that "just works" removes the crash that would have pointed at the
  problem. Prefer defaults that are *correct* or that *fail loudly*, not merely
  ones that produce a number.
- **Interior-only unit tests must be paired with a global oracle.** The
  `_interior(...)` slicing that made the operator tests clean is the same
  slicing that hid the bug. Every operator that has non-trivial boundary
  behaviour needs at least one end-to-end test against an independent reference
  (here: the COS price), because that is the only test that exercises the edges
  in anger.

### The debugging playbook that localised it

This sequence turned "the pricer is 33% wrong" into "one line in
`build_operator_2d`" in a handful of runs. It generalises to any multi-term,
multi-scheme numerical solver:

1. **Toggle terms to zero, one at a time.** Setting `rho = 0` (killing `A0`)
   restored `rel < 1.5e-3`. That single experiment isolated the guilty *term*
   before touching any code.
2. **Check the error's functional form.** The error was *linear in `rho`* — i.e.
   proportional to the `A0` coefficient — confirming the mixed term was the
   whole story, not an interaction.
3. **Vary the two discretisations independently.** Refining `n_time` (160 → 800)
   changed *nothing*; refining the *spatial* grid *did* help, slowly. That split
   "time-stepping bug" from "spatial-operator bug" — it was spatial.
4. **Check scheme-independence.** Douglas, CS and HV agreed with each other and
   were all wrong → the fault is in a component they *share* (the operator /
   boundary), not in a scheme's corrector.
5. **Localise interior vs boundary with a targeted patch.** A throwaway
   experiment that zeroed `c0` only on the boundary rows dropped the error from
   33% to 0.2% — proving the boundary, not the interior, was the culprit before
   committing to a fix.

The meta-point: **each step halves the search space along a different axis**
(term, order, time-vs-space, scheme, interior-vs-boundary). None of them require
reading the code — they are black-box experiments on a differentiable,
composable pricer, which is exactly the kind of thing a JAX-native design makes
cheap to run.

---

## 2. A passing test at the default setting is not evidence: time-reversed boundary sampling

**Context.** The shared backward time-steppers, `solve_backward_1d`
(`valax/pricing/pde/schemes.py`) and `solve_backward_2d` (`schemes2d.py`). Both
feed Dirichlet boundary values into the theta-scheme as an affine source term,
sampling the user's `Boundary1D` callables at the time-remaining `tau` of the
known and solved levels.

Found while auditing the substrate *before* building the Hull-White PDE on it —
not by a failing test.

### Symptom

None. The full suite was green, including **1298 QuantLib comparisons**. The bug
was found by deliberately sweeping a knob nothing else swept: the domain
half-width `spot_range`.

ATM Black-Scholes European call, `n_spot = n_time = 400`, error vs the analytic
price:

| `spot_range` | before | after |
|---|---|---|
| 2.0 | +1.397e-01 | −2.67e-04 |
| 3.0 | +1.368e-02 | +9.73e-06 |
| **4.0 (default)** | **+4.46e-04** | +1.61e-05 |
| 6.0 | +3.44e-05 | +3.44e-05 |

### The misleading signals (what it was *not*)

1. **Everything passed.** The default `spot_range=4.0` put the error at 4.5e-4 —
   comfortably inside every tolerance in the repo, and *below* the tolerance of
   the QuantLib tests that were supposed to be the safety net.
2. **The error decayed with grid width**, which is exactly what correct
   truncation error does. At `spot_range=6` the buggy and fixed code agree to
   all printed digits. So any test that happened to use a wide domain would
   have seen nothing.
3. **The variable was *named* correctly.** The code read
   `tau_new = (n_time - m) * dt  # time-remaining at the known level`. The
   comment asserted the right semantics; only the arithmetic disagreed.

### Root cause

`lax.scan` marches `m = 0 … n_time-1` starting from the **terminal payoff**, so
the level entering step `m` has time-remaining `m*dt` (`m = 0` is expiry,
`tau = 0`) and the level being solved sits at `(m+1)*dt`. The code passed
`(n_time - m)*dt` and `(n_time - m - 1)*dt` — exactly mirrored. Every
time-dependent boundary was therefore evaluated with the wrong discount factor:
the far field was off by `K(1 - e^{-rT})`, and that error leaked inward.

Identical error in both steppers, because the 2-D one was written to mirror the
1-D one.

### The fix

```python
tau_known  = m * dt          # time-remaining at the known level
tau_solved = (m + 1) * dt    # time-remaining at the solved level
```

### The generalisable lesson

> **A tolerance that passes at the default configuration is not evidence. Sweep
> the numerical knobs — the ones that are *supposed* not to matter are precisely
> the ones that expose boundary and convergence bugs.**

Corollaries:

- **Parameters that should be irrelevant make the best probes.** A converged
  price must be insensitive to `spot_range`, `n_time`, mesh concentration, and
  domain placement. Each such invariance is a free, oracle-free test — and it
  fails loudly for boundary bugs that an absolute-tolerance comparison absorbs.
  This is now guarded by `TestPDEDomainWidthIndependence`.
- **An external oracle is only as strong as the configuration you run it in.**
  1298 QuantLib comparisons did not catch this, because they all ran the default
  grid. Breadth of instruments is not breadth of *numerics*.
- **Don't trust a comment over the arithmetic.** The comment was right and had
  been right since the code was written; it documented intent, and intent is not
  execution.

### The debugging playbook

1. **Sweep the knob that shouldn't matter.** The error fell roughly
   geometrically with domain width — the signature of a boundary-sourced error,
   not an interior one.
2. **Test the hypothesis without editing the source.** Monkeypatch the boundary
   factory to wrap its callables with `tau -> T - tau`. The `spot_range=2` error
   collapsed from 1.4e-1 to 2.7e-4 (500×) and the residual went *flat* in width.
   That confirmed the diagnosis before touching the stepper.
3. **Only then read the code**, knowing exactly what to look for.
4. **Write a decisive unit test, then verify it fails on the old code.** Both
   halves matter — the nine new guards were checked against a `git stash` of the
   fix.

### A sub-lesson from writing the test

The sharpest probe is a **spatially constant solution**: with terminal data
`V = C` and pure discounting, the exact solution has *no* spatial variation, and
the discrete operator annihilates a constant field exactly
(`lower + diag + upper = -r` on every row). So the field must stay constant in
`x` to machine precision — but only if the edge ghosts are taken at the
interior's time level. Mirrored `tau` makes the edge rows inconsistent and
spatial structure appears immediately.

The first draft of that test failed at 1.7e-5 on *correct* code. The reason is
worth recording: it fed the boundary the **exact** exponential `C e^{-r tau}`
while the interior evolves by the **discrete** theta-scheme recursion. The gap
was the scheme's own time-discretisation error, not a bug.

> **When asserting that a discrete scheme is exact, the reference must be
> discrete too.** Feeding an analytic boundary into a discretised interior
> builds a mismatch into the test and blunts it.

---

## 3. Degenerate fixtures hide first-order errors: midpoint sampling of a kinked curve

**Context.** The Hull-White PDE operator stack
(`valax/pricing/pde/coefficients.py`). The discount coefficient is
`r = x + alpha(t)`, where `alpha` is the exact-fit shift carrying the initial
curve. Following the local-volatility recipe's convention, `alpha` was first
sampled at each step's **midpoint in time**.

### Symptom

Hull-White is defined by fitting the initial curve *exactly*, so a zero-coupon
bond is the sharpest possible oracle: the PDE must reproduce `P^M(0,T)`. It did
— to ~4e-6 — and then **refused to improve**. Under time refinement the error
ratios decayed toward 1:

| `n_x = n_t` | error | ratio |
|---|---|---|
| 100 | 1.93e-05 | — |
| 200 | 7.51e-06 | 2.57× |
| 400 | 4.55e-06 | 1.65× |
| 800 | 3.82e-06 | **1.19×** |

A second-order scheme should show 4× per halving. It was converging to the
wrong answer.

### The misleading signals

1. **4e-6 looks converged.** On a discount factor of ~0.64 that is 6e-6
   relative — inside any sane tolerance. Only the *ratio* revealed it.
2. **Spatial refinement was innocent.** Holding `n_t = 800` and varying `n_x`
   changed nothing (3.91e-6 → 3.82e-6). Holding `n_x = 800` and varying `n_t`
   reproduced the stall exactly. So: a time-integration defect.
3. **Domain width was innocent** (4σ through 9σ all gave 4.5e-6), ruling out the
   new zero-curvature boundary treatment, which was the obvious suspect since it
   was the newest code.

### Root cause

Running the same sweep on a **flat** curve gave textbook 4.00× convergence. That
single contrast localised it: the defect is in how the *curve* enters, not in
the scheme.

`alpha(t) = f^M(0,t) + (sigma²/2a²)(1 - e^{-at})²`, and `f^M(0,t)` — the
instantaneous forward of a **log-linear** discount curve, VALAX's interpolation
and the market standard — is **piecewise constant with a jump at every pillar**.
The midpoint rule is second-order only for smooth integrands; on each step
straddling a pillar it is first-order. A flat curve has a *constant* forward, so
the error term vanishes identically and the fixture is blind to it.

### The fix

Integrate `alpha` exactly across each step instead of sampling it
(`hw_alpha_average`). Both halves are closed-form, and the market-forward half
telescopes into a discount ratio:

$$\int_{t_0}^{t_1} f^M(0,s)\,ds = \ln\frac{P^M(0,t_0)}{P^M(0,t_1)}$$

so each step discounts by precisely the market forward discount factor across
it, for any curve shape. Clean second order returned on flat, sloped and humped
curves alike (8.2e-7, 9.8e-7, 2.9e-6 at `n = 400`, each quartering thereafter).

### The generalisable lesson

> **A degenerate fixture can make an error term vanish identically. "Flat",
> "zero", "constant" and "symmetric" test inputs are exactly the ones that
> annihilate the terms you most need to see.**

Corollaries:

- **Every convergence test needs a non-degenerate input.** Flat curves, zero
  correlation, zero dividend, ATM strikes and uniform meshes are all fixtures
  that can silently zero out a coefficient. Keep them for readability, but never
  let them be the *only* case.
- **Interpolation choices are part of the model.** The bug is not in the PDE; it
  is in the interaction between the solver's quadrature and the curve object's
  interpolation. Anything sampling a curve-derived quantity inherits its
  smoothness — log-linear discount factors mean piecewise-constant forwards
  means kinks at pillars.
- **A model's exact-fit property is a free oracle with zero tolerance.** If a
  model claims to reproduce the initial curve exactly, any residual is a bug
  budget rather than noise — which is what made a 4e-6 discrepancy worth chasing
  at all.

---

## 4. Measure the convergence order, not the error: cashflow-date snapping

**Context.** The Hull-White PDE bond recipes
(`valax/pricing/pde/hull_white.py`). Coupon dates rarely coincide with a time
level, so — following the trinomial tree — they were **snapped to the nearest
one**.

### Symptom

With entry 3 fixed, a *zero-coupon* bond repriced the curve to ~1e-6, but a
five-year *coupon* bond was off by **2.2e-3** against the analytic curve price.
Same solver, same curve, same mesh.

### The misleading signals

1. **2.2e-3 on a price of 95.35 is 2.3e-5 relative** — it would pass essentially
   any relative tolerance in the repo, and did pass the first draft of the test
   suite.
2. **The trinomial tree agreed to ~1e-3.** This is the dangerous one: a second,
   independently-written engine corroborating the number *looks* like
   validation. It was not — the tree snaps coupon dates too, so both engines
   shared the same approximation and therefore the same error mode.
3. **The convergence order looked plausible in isolation.** The error did shrink
   with refinement; only by comparing against the *coupon-free* case was it
   obvious that a whole error term had appeared out of nowhere.

### Root cause

Snapping displaces each coupon by up to `dt/2` in time. Discounting a cashflow
over a wrong interval is an **`O(dt)` error** — and an `O(dt)` term inside an
otherwise second-order scheme dominates everything else long before it becomes
visible in absolute terms. At `n = 400` on a 5-year bond, `dt/2 ≈ 2.3` days;
across ten coupons the residuals accumulated to ~2e-3, roughly **1000× the
scheme's own error**.

### The fix

Don't snap — *correct*. Hull-White's affine structure gives the exact discount
factor from the snapped level `t_k` to the true payment date `t_c` at every
node:

$$P(t_k, t_c \mid x) = A(t_k,t_c)\,e^{-B(t_k,t_c)\,x}$$

A coupon is attached to the nearest level and scaled by that factor, which is
the correct analytic continuation for **either sign** of `t_c - t_k` (a payment
before the level becomes an accumulation factor > 1). Cashflow timing then
contributes no discretisation error at all, and second-order convergence is
restored: 2.12e-3 → 5.31e-4 → 1.33e-4 → 3.32e-5 → 8.31e-6, quartering cleanly.

Exercise dates are still snapped — a decision must happen *at* a level — but
that error is second order, because the exercise boundary is smooth in time.

### The generalisable lesson

> **Test the convergence *order*, not the error magnitude. A small absolute
> error is compatible with a completely wrong error term; only the ratio under
> refinement distinguishes "accurate" from "accidentally close".**

Corollaries:

- **Corroboration from an engine that shares your approximation is worthless.**
  Tree and PDE agreeing to 1e-3 meant only that both snapped dates. Independence
  has to be checked at the level of *assumptions*, not implementations. The
  discriminating test was the instrument that differed in exactly one respect —
  a bond with no intermediate cashflows.
- **When two engines disagree, ask which is wrong.** The reflex is to assume the
  new code is. Here, pricing an effectively option-free bond *on the tree*
  showed −2.2e-3 to +3.4e-5 error depending on step count, non-monotone because
  the count decides where dates land. The PDE was the more accurate engine, and
  the callable-bond test tolerances are consequently set by the **tree's**
  accuracy — documented in the test rather than left as an unexplained 5e-3.
- **Prefer an exact correction to a finer mesh.** Snapping error can only be
  refined away at `O(dt)`; the analytic factor removes it outright at no cost.
  Wherever a model has closed-form structure available, use it for the
  *contractual* details and reserve the mesh for the genuinely unknown part —
  here, the continuation value.

### Where this lesson is now enforced

Both halves of it are load-bearing in the audit T-suite
([conformance map](aad-audit-conformance.md)), which is where the lesson stops
being advice and becomes a gate:

| Gate | Which half | How |
|---|---|---|
| **T-8** (smoothness scan) | Convergence *order* | "No steps" is not assertable at any tolerance: every smooth function has non-zero second differences, and a bound on near-linearity would fail on the price's genuine curvature across the scan. The discriminator is the refinement ratio: halving the grid must shrink `max|Δ²price|` fourfold and `max|Δdelta|` twofold, which a single discontinuity pins near one. Observed 3.99 and 2.00. Its anti-vacuity companion — asserting the scan actually moves the price — is entry 3's lesson |
| **T-9** (basket repriced by the PDE) | Convergence *order* | A single residual cannot say whether 1.5e-4 is discretisation error or calibration misfit. Doubling the grid drops it to 3.7e-5 — ratio 4 — which attributes it to the mesh |
| **T-6** (put–call parity) | Shared approximation | VALAX derives the floorlet and the receiver *from* parity, so the identity is exact by construction and asserting it tests nothing. Each leg is checked against an independently written closed form instead, with the put as $K\Phi(-d_2) - F\Phi(-d_1)$ rather than $\text{call} - (F-K)$ |

---

## 5. A value-correct guard with no derivative: `jnp.where` on a removable singularity

**Context.** Hagan's SABR implied-vol expansions
(`valax/pricing/analytic/sabr.py`). Both the lognormal and normal forms contain
the ratio

$$
\frac{z}{x(z)}, \qquad
x(z) = \log\frac{\sqrt{1 - 2\rho z + z^2} + z - \rho}{1 - \rho},
\qquad z \propto \log(F/K),
$$

which is $0/0$ at the money. It was guarded with the pattern every JAX codebase
reaches for:

```python
is_small = jnp.abs(z) < 1e-7
safe_z = jnp.where(is_small, 1.0, z)
safe_x = jnp.where(is_small, 1.0, x_z)
z_over_x = jnp.where(is_small, 1.0, safe_z / safe_x)   # limit is 1
```

Found while building the volatility layer's adjoint — not by a failing test.

### Symptom

$\partial\sigma/\partial F$ at the at-the-money strike was wrong by **18%** in
the lognormal branch (autodiff $-10.910$ against a true $-9.222$) and **identically
zero** in the normal branch (autodiff $0.000$ against a true $0.051$). Every *price*
was correct to machine precision, at every strike, in both conventions.

### The misleading signals (what it was *not*)

This one produced three false exonerations in a row, and the order matters.

1. **A full-rebuild finite difference disagreed, and was dismissed.** The FD was
   stable across four decades of $h$ — the textbook evidence that it has
   converged — and *that stability was read as the FD being suspicious* rather
   than authoritative, because two adjoints disagreed with it.
2. **A second, "independent" adjoint agreed with the first, bit-for-bit.**
   `jax.grad` straight through `calibrate_sabr`, i.e. optimistix's own
   `ImplicitAdjoint` on the Levenberg-Marquardt problem in its *unconstrained*
   parametrisation — different code, different variables, different formulation
   of the implicit function theorem. It shared `sabr_implied_vol` underneath, so
   it shared the defect. Two votes that were really one.
3. **The least-squares Hessian was genuinely ill-conditioned** ($\kappa \approx
   2\times 10^6$), which supplied a *plausible mechanism* for the FD to be
   untrustworthy: a flat valley, a solver stopping short of the optimum, a
   difference quotient measuring the stopping point rather than the minimum.
   The mechanism was real in general and false here — Newton on the first-order
   condition to $10^{-14}$ reproduced the FD exactly. A believable story for why
   the inconvenient evidence is wrong is the most expensive kind of misleading
   signal.

### Root cause

A constant has zero derivative. `jnp.where(is_small, 1.0, ...)` returns the
right *value* at $z = 0$ and propagates **nothing**, so autodiff discarded the entire
$z/x$ contribution. The true limiting slope is
$\mathrm{d}(z/x)/\mathrm{d}z \to -\rho/2 \neq 0$.

Why only $\partial\sigma/\partial F$, and only at the money: $z$ carries a
factor $\log(F/K)$, which vanishes at $F = K$. So every *parameter* derivative
of $z$ (in $\alpha$, $\rho$, $\nu$) is multiplied by zero and genuinely
vanishes — those derivatives were always correct. $\partial z/\partial F$ is the
one that survives, because $\partial \log(F/K)/\partial F = 1/F$. One entry of
one row of the Jacobian, at one strike.

### The fix

Hand over to the **series**, not to a constant, so both branches are smooth
functions that agree to $O(z^3)$ *and* carry the right slope:

$$
\frac{z}{x(z)} = 1 - \frac{\rho}{2} z
  + \left(\frac{1}{6} - \frac{\rho^2}{4}\right) z^2 + O(z^3).
$$

Extracted as `_z_over_x`, shared by both expansions. The outer double-`where`
is retained — that part was doing real work, keeping NaN gradients from leaking
out of the inactive branch.

The crossover moved from `1e-7` to `_ATM_Z_TOL = 1e-4`, chosen by balancing the
two error sources rather than by picking a small-looking number: series
truncation grows like $z^3$, the closed form's cancellation like $\epsilon/z$,
and $z^3 \sim \epsilon/z$ gives $z \sim \epsilon^{1/4} \sim 10^{-4}$, where both
branches are accurate to ~$10^{-12}$. The original `1e-7` was *too small* — it
kept the ill-conditioned closed form in play across a decade where the series
was already the better approximation.

At-the-money *values* are bit-identical before and after, because the series is
exactly $1$ at $z = 0$.

### The generalisable lesson

> **A guard can be exact in value and empty in derivative. And corroboration
> between two implementations is worth nothing when they share the primitive
> that is broken — independence has to hold at the level of assumptions, not
> code.**

Corollaries:

- **Never `jnp.where` a removable singularity onto a constant.** Use the limit's
  series. The constant is right at exactly one point and wrong in every
  derivative; the series is right in a neighbourhood and differentiable.
- **Rank disagreeing evidence by independence, not by vote count.** A finite
  difference shares *no* code with an adjoint, which is precisely why it is
  worth keeping around despite being the noisier instrument. This is entry 4's
  lesson — "corroboration from an engine that shares your approximation is
  worthless" — in a second costume, and it was walked into anyway.
- **Be suspicious of a satisfying explanation for inconvenient data.** The
  ill-conditioning story was coherent, quantitative and wrong. The cheap test
  that would have killed it immediately — solve the first-order condition with
  Newton to $10^{-14}$ and re-difference — took one run.
- **Value tests cannot see derivative bugs.** A differentiable library needs
  derivative tests *at* its singular points, not merely near them. Guarded by
  `tests/test_models/test_sabr.py::TestATMDerivatives`, which checks autodiff against
  FD at the money and asserts the ATM forward derivative is non-zero.

### The debugging playbook

1. **Reduce to the smallest quantity that shows the discrepancy.** From "the
   calibration adjoint is 80% off" down to "$\partial\sigma/\partial F$ of a
   single `sabr_implied_vol` call", by removing the optimiser entirely.
2. **Sweep the strike.** The error appeared only within $|K - F| < 10^{-7}$ —
   i.e. exactly where `is_small` fires. That localised it to the guard without
   reading the expansion.
3. **Check *which* derivatives are affected.** $\alpha$, $\rho$, $\nu$ were
   fine; only $F$ was wrong. That asymmetry is only explicable if the lost term
   carries a $\log(F/K)$ factor, which named the culprit outright.
4. **Verify the suspected mechanism in isolation.** `jax.grad` of the guard
   alone at $z = 0$: `0.0` against the analytic $-\rho/2$. Two lines, no SABR.
5. **Confirm the new branch against the old one where they overlap**, so the fix
   cannot introduce a jump or a kink at the crossover.

A runnable reproduction, with the broken and fixed guards side by side and the
knobs to re-break it, is
[`examples/pitfalls/02_where_guard_kills_the_derivative.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/02_where_guard_kills_the_derivative.py).

---

## 6. Graph size is a cost: an unrolled series made a gradient compile for seven minutes

**Context.** The piecewise-constant G2++ volatilities σ(t), η(t) of Phase 4
(`valax/models/g2pp.py`). The variance term $V(t, T)$ is evaluated bucket by
bucket through

$$
H(s) = \int_0^s \bigl(1 - e^{-pu}\bigr)\bigl(1 - e^{-qu}\bigr)\,du ,
$$

for the rate pairs $(a, a)$, $(b, b)$, $(a, b)$ at both ends of each bucket's
window. On short windows the closed form
$s - \frac{1-e^{-ps}}{p} - \frac{1-e^{-qs}}{q} + \frac{1-e^{-(p+q)s}}{p+q}$
cancels catastrophically (relative error $\sim\epsilon/(ps)^2$), so below
$(p+q)s = 1$ it switches to the series

$$
H(s) = s\sum_{n \ge 3} \frac{(-1)^{n+1}}{n!}
       \sum_{j=1}^{n-2}\binom{n-1}{j}(ps)^j (qs)^{n-1-j},
$$

whose inner terms are all positive. It was written exactly like that: two
nested Python loops to $n = 24$. Found by example 18, not by a test.

### Symptom

Example 18's quote-risk step for one per-trade G2++ Bermudan, bootstrapped
with three σ buckets and priced on the 2-D ADI PDE, did not finish in ten
minutes. Every value was right. Every model test, including quadrature
oracles at $10^{-12}$, passed. Compiled, the 3-bucket Bermudan *ran* in 2.8 ms
against 2.6 ms at constant vol.

| 3-bucket G2++ Bermudan (41×41×40) | constant vol | before | after |
|---|---|---|---|
| value: HLO lines | 4,645 | 94,812 | 7,811 |
| value: compile + run | 0.6 s | 6.3 s | 0.8 s |
| ∂V/∂(model, market) through `price`: compile + run | 1.9 s | **427 s** | **4.1 s** |
| run time once compiled | 2.6 ms | 2.8 ms | — |

### The misleading signals (what it was *not*)

1. **"The PDE time loop is unrolled."** The obvious suspect for a compile-time
   blow-up that scales with the model's time dependence. It was not: the 2-D
   stepper runs `lax.scan` with the per-step operator built inside the loop
   body, so it is traced once regardless of `n_time`. Measured directly: the
   gradient compile was 9.4 s at `n_time` 10, 20 and 40 alike.
2. **"The calibrated market curve, or `price()`'s curve binding."** A probe
   with a hand-built flat curve bound into the model compiled in 9.5 s; the
   same trade through `price()` on the calibrated market took 427 s. But both
   lowered to **the same graph** — 99,503 HLO lines either way — so the curve
   was not the cause. Why two graphs of the same size compiled 40× apart was
   not isolated: the line count is a proxy for compile cost, not a predictor
   of it. The fix removed both.
3. **"Run-time benchmarks would have caught it."** They had been run:
   `scripts/bench_coterminal_bootstrap.py` timed the bootstrap and the PDE
   pricings, all in milliseconds. A benchmark that warms up excludes exactly
   the cost that was exploding.

### Root cause

JAX traces Python. A `for` loop over a static range is unrolled into the
graph, so a formula's trace- and compile-time cost is its operation count *as
written*, not as it runs. The double sum is ~1,000 operations per call (1,502
HLO lines). $V$ called it **six** times, and the G2++ bond price calls $V$
three times for every exercise and payment date. The bucketed price lowered to
20× the constant one. XLA compile time grows with graph size, and in the
reverse-mode graph of a PDE with loops and exercise events it grew far faster
than linearly. In isolation the same bloat costs 4–5×, growing linearly with
call sites (the reproduction script measures it).

### The fix

Two changes, both exact up to round-off:

1. **A recurrence instead of the expanded inner sum.** With $x = ps$,
   $y = qs$, the inner sum is $A_k = (x+y)^k - x^k - y^k$ ($k = n-1$), and

   $$
   A_{k+1} = (x+y)\,A_k + xy\,\bigl(x^{k-1} + y^{k-1}\bigr), \qquad A_1 = 0,
   $$

   whose terms are all non-negative, so there is no cancellation. It is as
   accurate as the binomial sum at a handful of operations per term instead
   of $k$ (325 HLO lines per call instead of 1,502). New against old:
   $2.2\times 10^{-16}$ relative. Both are within $8.9\times 10^{-14}$ of a
   60-digit evaluation over $s \in [10^{-6}, 30]$ and seven rate pairs.
2. **One broadcast call instead of six.** The three rate pairs and two window
   ends are stacked into one `(pair, end, …, bucket)` array and $H$ is
   evaluated once. Elementwise, so every entry is computed exactly as before,
   but the series is traced once (1,882 → 341 lines in the reproduction).

The piecewise `g2pp_V` went from 1,712 to 380 HLO lines (constant: 140). The
constant-vol path was not touched; golden values are bit-identical.

### The generalisable lesson

> **In traced code, graph size is a cost of its own, and value tests and
> run-time benchmarks are blind to it. A formula costs what it says, not what
> it computes.**

Corollaries:

- **Write series as recurrences** (a running term, Horner, a three-term
  recurrence), never as expanded sums. The recurrence is usually also the
  better-conditioned form.
- **Batch repeated elementwise calls.** $k$ calls trace the function $k$
  times; one call on a stacked, broadcast array traces it once and computes
  identical elements.
- **Roll long loops** (`lax.scan`, `fori_loop`); unroll only short, fixed
  ones that benefit from fusion.
- **Compile time is a deliverable.** Time first calls, not only warm ones,
  especially for reverse mode through a solver, where graph size is amplified.

### The debugging playbook

1. **Find out *where* the time goes before theorising.** A periodic stack dump
   (`faulthandler.dump_traceback_later(150, repeat=True)`) showed the process
   inside `jax._src.compiler.backend_compile_and_load`, under
   `quote_risk_adjoint`'s `filter_grad`. Not computing, compiling.
2. **Reduce to value vs gradient, constant vs bucketed.** Timing the four
   combinations isolated the cost to "gradient × buckets".
3. **Census the graph instead of compiling it.** `jit(f).lower(x).as_text()`
   costs no XLA compilation. Counting its lines across variants (curve type,
   `price()` vs direct recipe) eliminated suspects in seconds, then the same
   census per model primitive (`g2pp_V`, bond price, φ integral, covariance,
   diffusion rates) put the bulk in `g2pp_V`'s series.
4. **Fix, re-census, re-time**, and compare the new values with the old over a
   wide grid against an independent high-precision reference.
5. **Guard the size, not the time.** Compile time is noisy and slow to test.
   `tests/test_models/test_g2pp_piecewise.py::test_piecewise_variance_term_graph_stays_small`
   lowers the piecewise $V$ (no compile, sub-second) and asserts it stays under
   5× the constant one. It is 2.7× now and was 12× before.

A runnable reproduction, with both writings of the series, the HLO census,
compile timings and the broadcast trick, is
[`examples/pitfalls/03_unrolled_series_compile_time.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/03_unrolled_series_compile_time.py).

---

## 7. Autodiff differentiates the function you wrote: a mesh that moves with the input

**Status: fixed for every PDE — equity, Heston and short-rate (2026-12);
open for the CRR and Hull-White trees.** The grid builders now detach every
input that places or sizes the grid, and the grid can be passed in and held
fixed for bumps and recalibrations (`PDEDynamicConfig`,
`build_dynamic_config`; see *The fix* below).
The symptom, diagnosis and measurements below are kept as found. Tree
gamma, vanna and volga are still not reliable by autodiff *or* by a converged
bump; the current state of every engine is
[Greeks § 6.5](../theory/greeks.md#65-which-greeks-to-trust-per-engine).

**Context.** The 1-D Black–Scholes PDE (`pde_price`, grid from
`uniform_log_spot_grid` in `valax/pricing/pde/grids.py`) and the CRR tree
(`binomial_price`). Found while building the engines × Greeks figure in
[Greeks § 6.4](../theory/greeks.md#64-greeks-across-engines-autodiff-and-finite-differences),
not by a test.

### Symptom

One-year call, strike 100, 20% vol, 3% rate, at spot 70. Closed-form volga
114.539. Autodiff volga through `pde_price`, and central second differences in
vol for a range of bumps $h$:

| Grid (spot × time) | autodiff | $h$ = 3e-2 | 1e-2 | 3e-3 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|---|
| 300 × 200 | **−22.621** | 113.327 | 113.755 | 114.089 | −22.621 | −22.621 | −22.619 |
| 600 × 400 | **−22.504** | 113.379 | 114.121 | 114.542 | 81.410 | −22.504 | −22.503 |

At the money the same autodiff volga is right. The tree fails in more Greeks:
at 400 steps autodiff gamma is **exactly zero**, delta is off by −0.019 (at
3200 steps by +0.0068: the error falls only like $1/\sqrt{n}$ and changes
sign), vega is 2.6% off, volga 93% and vanna more than 100%.

### The misleading signals (what it was *not*)

1. **A one-vol-point bump matched the closed form, so autodiff looked
   broken.** The natural reading is "a bug in the derivative". But that bump
   was never a converged finite difference. Shrinking it, the estimate drifts
   (113.3, 113.8, 114.1) and then settles on a plateau at exactly the
   autodiff value, which holds over two decades of $h$ before round-off. The
   *converged* finite difference agrees with autodiff.
2. **Every way of taking the derivative agreed.** Reverse-over-reverse,
   forward-over-reverse and forward-over-forward give identical numbers, and
   so does replacing the `lineax` tridiagonal solve with a dense one. That
   correctly rules out a custom adjoint or a solver rule, but it is easy to
   read as "then it must be discretisation error", which points at grid
   refinement.
3. **Grid refinement does not help**: the plateau moves from −22.62 to −22.50
   on a grid twice as fine. That looks like a missing term rather than a
   discretisation error, and sends the search into the operator.
4. **At the money it is fine**, which is where most PDE Greek tests live.
5. **The design note argued for the current behaviour.** The
   [PDE design note](pde-design.md#read-off-grid-detachment-and-second-order-greeks-gamma)
   detaches spot from the grid and states that `vol` is left live on purpose
   ("detaching them regresses vega"). The measurement below says the opposite
   for the 1-D European. The sentence came with the gamma fix (commit
   `398f94dc`), which added gamma tests only; no measurement supported it,
   and it has been corrected.

### Root cause

Autodiff is exact for the function as written; the function is not smooth in
vol. `pde_price` builds its grid inside the priced function, with half-width
$4\sigma\sqrt{T}$ around spot. As vol moves, every node slides, and the nodes
near the strike cross it. At spot 70 on the 300-node grid a node crosses the
strike about every 0.003 of vol (the cell is 0.0054 in log spot, and a node at
the strike's distance from the centre moves 1.8 per unit of vol). Each
crossing changes how the payoff kink is sampled, so the price carries a
wiggle of that period on top of the smooth true price.

**Bumping is not immune: a bumped re-price rebuilds the grid too.** A bump
smaller than the wiggle period measures its curvature, which is why the
converged finite difference reproduces autodiff. A bump of a few periods
averages over the wiggle and lands near the true volga, but that is a
pre-asymptotic accident with no plateau of its own, not a derivative.

**Why refinement does not help:** the wiggle's amplitude shrinks like the
discretisation error, $O(\Delta x^2)$, but its period shrinks like $\Delta x$,
so its second derivative stays $O(1)$. The price converges and volga does not
(the first derivatives converge, at first order: vega is 0.5–1.2% off). At the
money the strike sits at the grid centre, which the scaling leaves fixed, so
no node ever crosses it.

Holding the grid constant confirms it. Build the grid once at the base inputs
(spot 70, vol 0.2), and reuse it for the autodiff pass and for every bumped
re-price, with the operator coefficients and the read-off still live:

| Constant grid | autodiff | $h$ = 3e-2 | 1e-2 | 3e-3 | 1e-3 | 1e-4 | 1e-5 |
|---|---|---|---|---|---|---|---|
| 300 × 200 | 114.516 | 113.440 | 114.398 | 114.506 | 114.515 | 114.516 | 114.516 |
| 600 × 400 | 114.533 | 113.457 | 114.415 | 114.523 | 114.532 | 114.533 | 114.535 |

The finite differences converge to the autodiff value, and that value
converges to the closed form under refinement, as a discretisation error
should. The vega error drops to 0.005% across spots 70–130.

**The same trap is live in spot, for bumps only.** The grid is centred on
`lax.stop_gradient(spot)`, which fixed autodiff gamma (it is 0.008797 against
an exact 0.008795). But `stop_gradient` only affects autodiff; a bumped
re-price still re-centres the grid on the bumped spot, so the grid moves
rigidly with spot. Bumped gamma through `pde_price`: 0.008803 at $h = 3$,
0.008659 at 1, 0.008257 at 0.3 and **0.000000 for every $h \le 0.1$**. The
converged bumped gamma is zero, which is exactly the co-moving-grid collapse
the design note describes for autodiff. Today autodiff and bump-and-reprice
through `pde_price` differentiate two different functions.

**The tree has no grid to hold constant.** Its nodes $S u^j d^{n-j}$, with
$u = e^{\sigma\sqrt{\Delta t}}$, *are* the method, and they move with both spot
and vol. At a fixed number of steps the price is piecewise linear in spot.
Bumped delta at 400 steps converges, for $h \le 0.1$, to 0.066706, the
autodiff value, against an exact 0.062592. A 1-unit bump gives 0.062095 and a
3-unit bump 0.064025: an average whose accuracy depends on the bump relative
to the node spacing, not a converged derivative.

### The fix

- **PDE (applied to the equity recipes).** Two parts, each fixing one route
  ([JAX Patterns § 7.3](jax-patterns.md#73-which-to-use)):
    - *Autodiff:* the grid builders apply `stop_gradient` to every input
      that places the grid — spot, vol and expiry in `uniform_log_spot_grid`
      and the barrier recipe. Volga at spot 70 is now 114.516 (300 × 200)
      and 114.533 (600 × 400), vega 8.618 (was 8.660); prices are
      bit-identical.
    - *Bumps:* the grid is an input. `price(..., dynamic_config=...)` takes a
      `PDEDynamicConfig` holding it, `build_dynamic_config` builds the one a
      route would build at a base point, and the sensitivity layer passes it
      to every re-price (`mode=Forward()` / `FiniteDifference()`). On it,
      bumped gamma converges to autodiff (0.010200 at $h = 0.5$ against
      0.010203 at spot 70) instead of to zero. The grid is dynamic data, not
      part of the static `PDEConfig`. For scenario revaluation with large
      shocks a grid fixed at the base inputs must be wide enough, or rebuilt
      per scenario; that is valuation, not differentiation, so rebuilding
      (passing no grid) is fine there.
- **PDE (applied to the short-rate recipes).** Their grids are anchored at
  the origin, but sized by the state's standard deviation — σ and the mean
  reversions — so they stretched as those moved. `centred_state_grid` now
  detaches that size (and the exact-`y` grid its accumulator axis): volga of
  an in-the-money Hull-White 2Y×5Y payer at 150 / 300 / 600 nodes was
  139.24 / 140.76 / 139.38 (exact 138.89), and is 138.93 / 138.93 / 138.92.
  Every short-rate recipe takes `dynamic_config`. A calibration that prices
  its basket on a PDE is a function of grids too: hold them fixed for a
  bumped recalibration (`swaption_basket_node(dynamic_configs=)`), or the
  difference measures the grids' move (Cheyette quote risk: 1.2e-3 relative
  off the adjoint with rebuilt grids, 5.3e-6 on fixed ones).
- **Tree:** a lattice centred on a constant reference spot with an
  interpolated read-off (which makes it a fixed-grid scheme), a smoothed
  terminal payoff, or documented bump Greeks with a bump wider than the node
  spacing $S\sigma\sqrt{T/n}$ and the bias that implies.
- **The other meshes sized by a differentiated input:** the barrier
  recipe's half-width and `centred_state_grid` are detached (above). The
  Hull-White tree's $\Delta x = \sigma\sqrt{3\,\Delta t}$ is open: its volga
  one point in the money is 3.7% low and does not converge, while vega and
  $\partial V/\partial a$ are right
  ([Greeks § 6.5](../theory/greeks.md#65-which-greeks-to-trust-per-engine),
  [roadmap § 5.8](../roadmap.md#58-autodiff-greeks-through-numerical-engines)).

### The generalisable lesson

> **Autodiff differentiates the function you wrote. If a converged finite
> difference agrees with it and both stay wrong under refinement, the
> discrete function's derivative does not converge: fix the function, not the
> derivative. A grid is part of the numerical method, so hold it constant
> while differentiating, for autodiff and for bumps.**

Corollaries:

- **Run a convergence study on the finite difference, not one bump.** Shrink
  $h$ until the estimate stops changing, before round-off takes over at very
  small $h$, and compare autodiff with that plateau:
    - autodiff ≠ plateau: a derivative bug (a guard, a custom rule, a
      `stop_gradient` in the wrong place);
    - autodiff = plateau, and the plateau approaches the reference as the grid
      is refined: ordinary discretisation error;
    - autodiff = plateau, and the plateau does not move under refinement: the
      discrete function is not smooth enough to differentiate (a moving mesh,
      a kink);
    - a bump that matches the reference only outside any plateau is an
      average, not a derivative.

    [`valax.greeks.derivative_study`](../api/greeks.md#derivative-convergence-study)
    runs exactly this classification, plus a one-sided check that separates a
    kink *at* the point from a bug.
- **A scaffold is not part of the model.** A grid, a lattice or a quadrature
  node set is there to compute the value. Letting it depend on the inputs is a
  modelling choice nobody made on purpose, and `stop_gradient` only hides that
  choice from autodiff.
- **Fixing one input is not fixing the class.** The spot half of this trap was
  found, fixed for autodiff and documented; the vol half, and the bumped spot
  half, sat next to it.
- **Test Greeks away from the money.** The symmetric point is the one place a
  moving mesh is harmless.

A runnable reproduction, with both convergence studies, the constant grid and
the tree, is
[`examples/pitfalls/04_moving_mesh_breaks_the_derivative.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/04_moving_mesh_breaks_the_derivative.py).

---

## 8. Making a second derivative run is not making it right: pathwise Greeks of a kink

**Status: open.** Diagnosed and reproduced; the code is unchanged. Until it is
fixed, take Monte Carlo gamma, vanna and volga by bumping with a common key
and a bump of a few units of spot, or smooth the payoff.

**Context.** Monte Carlo pricing of a European call (`mc_price`, GBM paths from
`generate_gbm_paths`, which solves the SDE with `diffrax`). Found while
building the same figure as entry 7.

### Symptom

One-year at-the-money call, 20% vol, 3% rate, 20,000 paths. Exact: gamma
0.0193, vanna −0.0967, volga 2.4167. By autodiff:

| Pathwise autodiff | gamma | vanna | volga |
|---|---|---|---|
| `greeks()` (reverse over reverse), default adjoint | 0 | raises | raises |
| `diffrax.DirectAdjoint` | 0 | 0.3844 | −9.7237 |
| `DirectAdjoint`, softplus payoff, width 2 | 0.0186 | −0.0736 | 7.5381 |
| width 1 | 0.0187 | −0.0806 | 3.3922 |
| width 0.5 | 0.0187 | −0.0820 | 2.3460 |

Delta and vega by autodiff are right to Monte Carlo accuracy.

### The misleading signals (what it was *not*)

1. **The error looked like a library bug.** "Reverse-mode differentiation does
   not work for `lax.while_loop`…" reads as a defect to work around. It is a
   documented limitation, and VALAX was asking for the one mode diffrax does
   not offer (below).
2. **Making it go away produced plausible numbers.** With `DirectAdjoint`
   every Greek runs and returns a finite value of a reasonable size. A volga
   of −9.7 is wrong in sign, but nothing raises, warns or returns NaN. A run
   that succeeds is the strongest false signal there is.
3. **Every route that runs gives the same number.** Reverse-over-reverse and
   forward-over-reverse, `DirectAdjoint` or the default adjoint, all agree
   to every printed digit (volga −9.7237). Agreement between autodiff modes
   only says they compute the same derivative of the same function.
4. **Gamma being exactly zero looks like a different, known problem** (the
   pathwise gamma of a call, [Greeks § 6.3](../theory/greeks.md#63-pathwise-method-for-mc-greeks)),
   so it is easy to treat vanna and volga as a separate, purely technical
   failure. They are the same failure, partly hidden.

### Root cause

Two independent causes, either of which is enough to spoil the result.

- **Library (makes them fail).** diffrax's default adjoint,
  `RecursiveCheckpointAdjoint`, supports one reverse pass. Its backward pass is
  a `while_loop` with dynamic bounds, which cannot be reverse-differentiated
  again; and it is a `custom_vjp`, which cannot be forward-differentiated. Both
  are documented: the
  [`RecursiveCheckpointAdjoint` reference](https://docs.kidger.site/diffrax/api/adjoints/)
  says it "cannot be forward-mode autodifferentiated" and points to
  `DirectAdjoint` for both modes, and the
  [second-order sensitivities example](https://docs.kidger.site/diffrax/examples/hessian/)
  takes second derivatives as `jax.hessian` (forward over reverse), adding
  `adjoint=DirectAdjoint()` when saving with `SaveAt(ts=...)`. VALAX's
  `greeks()` takes second order as reverse over reverse
  (`jax.grad(jax.grad(...))`), the mode the default adjoint never supports, and
  `generate_gbm_paths` saves with `SaveAt(ts=...)`, so forward over reverse
  fails too ("can't apply forward-mode autodiff (jvp) to a custom_vjp
  function"). Which combination of save mode, adjoint and composition runs,
  and what `DirectAdjoint` costs, is measured in
  [JAX Patterns § 9](jax-patterns.md#9-diffrax-adjoints-and-higher-order-derivatives).

- **Mathematics (makes them wrong).** The payoff $\max(S_T - K, 0)$ has a kink.
  Its second derivative in $S_T$ is a spike at the strike, and the exact
  second-order Greek includes the probability mass of paths crossing it. A
  pathwise derivative differentiates each path at a fixed point and never
  lands on the spike. Gamma loses all of that term (exactly zero); vanna and
  volga, which also have smooth parts from $\partial S_T/\partial\sigma$, lose
  part of it and come out biased. Smoothing the kink restores the mass, at a
  bias set by the smoothing width: gamma and vanna converge quickly, volga
  only as the width shrinks.

A convergence study on the bumped gamma (common random numbers) shows the same
thing from the other side. It has no plateau at the true value: 0.0187 at
$h = 5$, 0.0188 at 2 and 1, then drifting with the noise of the few paths
whose kink falls inside the bump (0.020 at 0.5, 0.024 at 0.02), and **zero for
every $h \le 10^{-3}$**, the pathwise value. For each fixed set of paths the
price is piecewise linear in spot; the finite difference converges to that
function's derivative, as autodiff does.

### The fix (not yet applied)

1. **Make them run:** take second order as forward over reverse
   (`jax.hessian`, as diffrax documents), with `DirectAdjoint` or a terminal
   `SaveAt` where the paths are not needed; or an exact GBM sampler written
   with `lax.scan`, which also removes the Euler bias of the current paths.
2. **Make them right:** a smoothed payoff with the width / bias trade-off
   measured and stated, the likelihood-ratio or a mixed pathwise–likelihood-
   ratio estimator, or a conditional expectation over the last step. Or refuse
   second-order Monte Carlo Greeks by autodiff.

### The generalisable lesson

> **Making a derivative run is not making it right. A pathwise derivative
> never sees a kink, so any pathwise second derivative of a kinked payoff is
> biased, even when every first derivative is fine.**

Corollaries:

- **Read the library's documented differentiation modes before working
  around an error.** Here the error was the documented boundary of the
  default adjoint, and the documented route existed.
- **Validate after unblocking.** When a configuration change turns an error
  into a number, that number has had no test at all. Check it against a
  converged finite difference *and* a closed form before trusting it: the
  finite difference alone agrees with the biased value.
- **A failure can have two causes on two levels.** Here a library limitation
  sat on top of a mathematical one; removing the first exposed the second.
  Ask whether the derivative *exists* pathwise before asking how to compute
  it.
- **First-order success does not carry to second order.** Pathwise delta and
  vega of a call are unbiased because the kink has measure zero; one
  derivative further, the kink is all that is left.

A runnable reproduction, with both adjoints, both save modes, the smoothing
sweep and the finite-difference convergence study, is
[`examples/pitfalls/05_pathwise_second_derivative_of_a_kink.py`](https://github.com/ACea15/VALAX/blob/main/examples/pitfalls/05_pathwise_second_derivative_of_a_kink.py).
