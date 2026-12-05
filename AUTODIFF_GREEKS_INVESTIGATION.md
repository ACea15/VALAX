# Investigation plan: autodiff Greeks that disagree with the model

Status: open. Written 2026-12-02 at the end of the docs-figures session; start a
new session from this file. Evidence is reproducible from the scripts quoted
below and from the self-checking figure in `docs/theory/greeks.md` § 6.4.

## 1. What we know

Three engines give wrong Greeks by autodiff. **Two are understood, one is
diagnosed, none is fixed.** In every case autodiff computes the *exact*
derivative of the function we wrote; the problem is what that function is.

| Engine | Symptom | Cause | Confidence |
|---|---|---|---|
| PDE (`pde_price`, 1-D BS) | volga by autodiff wrong away from the money (spot 70: −22.6 vs exact 114.5); not cured by grid refinement; ATM fine | **Mesh moves with the differentiated input.** `uniform_log_spot_grid` scales the grid width with `vol`, so nodes slide past the strike as vol moves; the price is wiggly in vol on the scale of one node crossing. Autodiff and a small-bump FD (h = 1e-3) both give −22.6; only a 1-vol-point bump averages to ~114. ATM is immune because the strike sits mid-cell at the grid centre. | **Confirmed**: `stop_gradient(vol)` in the grid gives volga within 0.02% and vega within 0.005% at spots 70–130 (vega was 0.5–1.2% off). |
| CRR tree (`binomial_price`) | gamma ≡ 0; delta error O(1/√n), sign-alternating (−0.019 at 400 steps); vanna > 100% off; vega 2.6%, volga 93% | Same mechanism in spot *and* vol: terminal nodes `S·u^j·d^(n−j)` move with S and σ and cross the strike; at fixed n the price is piecewise linear in S. | Understood (expected behaviour of autodiff on this function). |
| MC (`mc_price`, GBM via diffrax) | gamma ≡ 0 (pathwise); vanna and volga **raise** in reverse-over-reverse (`while_loop`) and, through `mc_price`, forward-over-reverse (`custom_vjp`) | Two independent causes. (a) **Library**: `generate_gbm_paths` calls `diffeqsolve` with the default `RecursiveCheckpointAdjoint`, whose backward pass is a `while_loop` and cannot be reverse-differentiated again. (b) **Mathematics**: the payoff kink. Any pathwise *second* derivative of `max(S_T − K, 0)` drops the mass of paths crossing the strike: gamma loses all of it (≡ 0), vanna and volga part of it (biased, not zero). | **Confirmed** (standalone replica of the generator, 20k paths, 1Y ATM call): with `DirectAdjoint` everything runs but vanna = 0.384 (exact −0.097) and volga = −9.72 (exact 2.42); fwd(rev) with the default adjoint also runs (−9.72) in the replica with `SaveAt(t1=True)`; the `custom_vjp` error in `mc_price` comes from `SaveAt(ts=...)` (resolved, see below). Adding a softplus-smoothed payoff, width ε: gamma 0.0187 (exact 0.0193), vanna −0.082, volga 7.54 / 3.39 / 2.35 at ε = 2 / 1 / 0.5. |

Key diagnostic, use it everywhere: **a convergence study of the finite
difference, then grid refinement** (not "a small and a large bump").

1. Shrink h until the FD estimate plateaus (before round-off at tiny h).
2. AD ≠ plateau → a genuine AD bug (guard, custom rule, misplaced stop_gradient).
3. AD = plateau, plateau → reference under refinement → discretisation error.
4. AD = plateau, plateau does not move under refinement → the discrete
   function's derivative does not converge (moving mesh, payoff kink): fix the
   *function*, not the derivative.
5. A bump that matches the reference only outside any plateau is an average.

**Bumping is not immune.** A bumped re-price rebuilds the grid, so on the
moving grid the converged FD volga is −22.621, identical to AD; the 1-point
bump only looked right. Same in spot: `stop_gradient(spot)` shields AD only,
and bumped PDE gamma through `pde_price` converges to **0** for h ≤ 0.1 (AD
gamma is right). On a grid built once at the base inputs and held constant
for AD and bumps, FD converges to AD (114.516 on 300×200, 114.533 on
600×400), which converges to the closed form 114.539. Design principle
(user): the grid is numerical configuration, chosen outside the
differentiated function and held constant; `stop_gradient` inside the
pricer is the AD-only half of that. Scripts: `examples/pitfalls/04_*.py`.

**MC custom_vjp question resolved.** It is documented diffrax behaviour:
`RecursiveCheckpointAdjoint` is a custom_vjp (no forward mode) whose backward
pass is a while_loop (no reverse-of-reverse). diffrax's documented route is
`jax.hessian` (fwd-over-rev), plus `DirectAdjoint` with `SaveAt(ts=...)`;
`generate_gbm_paths` uses `SaveAt(ts=...)`, and `valax/greeks/autodiff.py`
uses rev-over-rev. 2×2×2 table in numerical-pitfalls entry 8 and
`examples/pitfalls/05_*.py`.

Reproduce: `/tmp` scripts are gone after the session; the core probe is

```python
# volga of pde_price at spot 70, by AD and by FD at two bump sizes
f = lambda v: pde_price(opt, S, v, r, q, PDEConfig(n_spot=300, n_time=200))
jax.grad(jax.grad(f))(v), (f(v+1e-3)-2*f(v)+f(v-1e-3))/1e-6, (f(v+1e-2)-2*f(v)+f(v-1e-2))/1e-4
```

and the detached variant builds the grid with `uniform_log_spot_grid(S, lax.stop_gradient(v), T, ...)`.

## 2. Open questions

1. **Why does `docs/architecture/pde-design.md` say detaching vol "regresses vega"?**
   Our measurement says the opposite for the 1-D BS European. Find the test or
   case behind that sentence (git log / blame on the paragraph; search
   `tests/test_pde/` for vega tolerances). It may hold for barriers, local vol
   or Heston, or it may be stale.
2. **Which other meshes move with a differentiated input?** Suspects from a grep:
   - `valax/pricing/pde/recipes.py:260` — barrier grid half-width ∝ `model.vol`;
   - `centred_state_grid` (`grids.py`) — short-rate PDE grids (HW, G2++,
     Cheyette) sized by σ-dependent std-dev; they cell-average payoff kinks,
     which may or may not neutralise the effect;
   - `valax/pricing/lattice/hull_white_tree.py:237` — `dx = σ·√(3dt)`: node
     spacing moves with σ, so **bucketed vega and model-parameter Greeks through
     the HW tree** are suspect (the lattice guide only claims they are "finite");
   - local-vol and Heston PDE recipes (`v0`/`theta` already detached for the
     mesh; check the grid-width reference vol);
   - time grids: does `expiry` (theta) move a mesh? does anything snap exercise
     dates with `round(t/dt)` on a differentiated `t`?
3. **Does the fix change prices?** Detaching only stops *gradients* through the
   mesh; forward values are unchanged. Confirm bit-identical prices.
4. **Quote-risk chains:** calibrations that price through the PDE or a tree
   (Cheyette through the frozen-y PDE, PDE-engine basket fits, `method="pde"`
   co-terminal bootstrap) differentiate through these meshes. Re-run the
   adjoint = autodiff = full-recalibration-FD tests at small *and* large bumps.

## 3. Plan

**Step 1 — Harness (do first).** Add a test helper that, for a pricing
function and a parameter, returns AD, FD(small h), FD(large h) and a
classification (bug / non-smooth / discretisation). Parametrise it over
engines × Greeks × spots, including second order and cross terms. Mark slow
cases `@pytest.mark.slow`. This turns every item below into a red/green test.

**Step 2 — PDE fix. Design decided (with the user, 2026-12-05;
`docs/architecture/jax-patterns.md` § 7.3):**
(1) `stop_gradient` inside the grid builder on **every** placement input
(spot, vol, expiry if it sizes the grid, barrier width, …), coefficients and
read-off live — applies to `uniform_log_spot_grid`, the barrier recipe,
`centred_state_grid`, Heston / local-vol grids and anything Step 4 finds;
(2) pricers take an optional explicit grid (absent → built from inputs);
(3) FD helpers / tests / ladders build the grid at X0 and evaluate the whole
stencil on it (X0 ± ε/2 first order; X0 − h, X0, X0 + h second; four corners
for cross terms). Open: how `PDEConfig` / `price()` carry the grid (an
explicit grid field vs a reference point). `stop_gradient` alone fixes AD but
leaves bumps moving the grid (bumped gamma → 0 today); the explicit grid
fixes bumps.
Resolve open question 1 before merging. Acceptance: § 6.4's PDE row all green
(volga < 1%), existing PDE / QuantLib comparison tests unchanged, prices
bit-identical.

**Step 3 — Tree.** Options, to be compared with the harness:
(a) fixed node lattice centred on `stop_gradient(spot)` with an interpolated
read-off at spot (the PDE approach); (b) smoothed terminal payoff (cell
averaging, or Black-Scholes at the penultimate step, "BBS"); (c) document
bump-only Greeks. Acceptance: delta error O(1/n), non-zero correct gamma, or
an explicit documented refusal.

**Step 4 — Audit the suspects** in open question 2 with the harness, HW tree
bucketed vega first (it feeds per-trade calibration risk).

**Step 5 — Monte Carlo second order.** Two independent changes, both needed:
(a) make second derivatives *run*: exact GBM sampler with `lax.scan` (already
on the fix list; also removes the Euler bias), and/or diffrax `DirectAdjoint`
where an SDE has no exact scheme; switch `greeks()` second order to
one `jax.hessian` over (spot, vol) (roadmap § 5.8; identical values measured
on closed form / PDE / tree / SABR calibration) — `SaveAt(ts=...)` in the
path generators then still needs `DirectAdjoint`, with `max_steps=n_steps`
(at diffrax's default 4096 the gradient is 58% slower; at n_steps 6%).
Measurements: `docs/architecture/jax-patterns.md` §§ 7–9. (b) make them *right*: a running
second derivative of a kinked payoff is still biased (vanna, volga) or zero
(gamma). Options: a smoothed payoff with a documented width / bias trade-off
(the existing `smoothing` used for barriers generalises), the likelihood-ratio
or a mixed pathwise-LR estimator (already planned), or conditional
expectation over the last step. Decide whether second-order MC Greeks should
be refused, warned about, or smoothed by default. Acceptance: vanna, volga,
gamma by autodiff within MC error of FD and of the closed form, with the
smoothing bias measured and stated.

**Step 6 — Docs.** The `docs/theory/greeks.md` § 6.4 self-checks pin today's
behaviour (they assert the PDE volga error > 50%), so each fix will fail the
docs build until the text is updated: update § 6.4, the warning boxes in
`docs/guide/pde.md` § 4 and `docs/guide/lattice.md` (Greeks via Autodiff), the
pde-design note, the two **open** entries 7 and 8 in
`docs/architecture/numerical-pitfalls.md` (rewrite as fixed, with the fix and
its evidence), the open rows in `docs/theory/gradients.md` § 2, the scripts
`examples/pitfalls/04_*.py` / `05_*.py` (keep them as reproductions; update
the header to "fixed in …"), and flip the items in roadmap § 5.8 plus the
caveat in its "Current State" Greeks row.

## 4. Related items already on the fix list

1. Exact GBM sampler; `paths.py` docstring calls Euler unbiased for GBM.
2. `flat_curve` docstring says flat extrapolation keeps the zero rate constant
   (it holds the discount factor flat).
3. Default `RatesWorldSpec` pillars (to 10Y) cannot span the default cube's 5Y×10Y cell.
4. `keyed_parametric_scenarios` silently treats an unknown `distribution` as normal.
