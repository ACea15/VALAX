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
   - time grids and theta: see question 5.
3. **Does the fix change prices?** Detaching only stops *gradients* through the
   mesh; forward values are unchanged. Confirm bit-identical prices.
4. **Quote-risk chains:** calibrations that price through the PDE or a tree
   (Cheyette through the frozen-y PDE, PDE-engine basket fits, `method="pde"`
   co-terminal bootstrap) differentiate through these meshes. Re-run the
   adjoint = autodiff = full-recalibration-FD tests with an FD convergence
   study (every stencil on frozen numerics, Step 0), and check whether the
   moving-mesh error in the calibration Jacobian disturbs the solver's
   convergence.
5. **Theta (added 2026-12-05).** The equity grid width also scales with
   √expiry (`grids.py:90`, `x_width = half_width * vol * jnp.sqrt(expiry)`),
   and `market_greeks.theta` takes PDE / MC theta by a one-day calendar bump
   (`market_greeks.py` ~line 392), which rebuilds the grid at T − dt. Estimate
   at spot 70, 300 nodes: a node at the strike's distance moves ~0.18 in
   log-spot per year of T, so it crosses the strike every ~0.03 y (~11 days);
   a one-day bump therefore measures the local wiggle slope — expect a
   first-order error like vega's 0.5–1% (unmeasured). Also: the time grid
   `dt = T / n_time` moves with T, and the short-rate PDEs snap dates with
   `jnp.round(times / dt)` (`rates_payoffs.py:112, 253, 374, 488`), piecewise
   constant in T. Quick check: a bump-size sweep on PDE theta vs the closed
   form, moving vs frozen grid.
6. **Kinks a fixed grid does not remove (added 2026-12-05).** On a fixed grid
   the American / Bermudan exercise boundary still crosses nodes as inputs
   move; the short-rate recipes smooth the projection (`project_max`), the
   equity recipes ignore `smooth_payoff`. Expect equity American gamma /
   volga to wiggle even after Step 2 — measure with the harness. Same
   question, one order worse, for payoff *discontinuities* on a grid
   (digitals, barrier knock-outs): the cell average of a step is C⁰, not C¹.
   Feeds Step 2c.
7. **Heston / SLV QE branch switch in MC (added 2026-12-05).** The QE scheme
   picks its branch with `jnp.where(psi <= psi_c, v_quad, v_exp)`,
   `psi_c = 1.5` (`valax/pricing/mc/paths.py:212`,
   `valax/pricing/mc/slv_paths.py:168`). If the two branches map the same
   random draw to different `v_next` at `psi = psi_c`, the fixed-seed price
   *jumps* as parameters move, and pathwise *first-order* Heston / SLV Greeks
   (v0, kappa, theta, xi, rho) miss the jump contribution, i.e. are biased —
   not only second order. Quick check: evaluate both branches at
   `psi = psi_c ± 1e-9` for the same draw; if they differ, measure the bias
   of pathwise vega vs a CRN finite-difference convergence study and vs COS.
8. **Interpolated vol surfaces (added 2026-12-05).** `GridVolSurface`
   (`valax/surfaces/grid.py`) is bilinear in (strike, expiry), and Dupire
   (`valax/pricing/analytic/dupire.py:152-156`) takes `∂²w/∂k²` by autodiff:
   within a cell that misses the curvature concentrated at the strike nodes,
   so local vol may be wrong next to them. `SVIVolSurface` interpolates total
   variance linearly in expiry (`svi.py:161, 206`), so `∂w/∂T` jumps at
   every expiry pillar. The SLV leverage surface is bilinear too
   (`valax/surfaces/leverage.py`), so pathwise second-order Greeks through it
   carry the kink problem of entry 8. Measure: local vol from a Grid surface
   built from a smooth (e.g. SVI) surface vs the smooth surface's own local
   vol, near and between nodes; LV-PDE / LV-MC prices and Greeks on both.

Suggested order for the next session: the quick checks first (1: git blame;
5: theta bump sweep; 7: QE branch match at `psi_c`), since each takes minutes
and may reorder the plan; then 6 and 8, the most likely to reveal new
defects; then Step 0 / Step 1.

## 3. Plan

**Status 2026-12-06 — Step 0 modes done, freezing open.** Implemented in
`valax/greeks/modes.py`: `Reverse()`, `Forward(batch_size=None)`,
`FiniteDifference(rel_step=1e-4, abs_step=1e-6, scheme="central",
batch_size=1)` — mode *objects*, not strings, dispatched on the exact type;
pytree kernels `value_and_gradient` / `gradient` (same structure as
`eqx.filter_grad`, optional `filter_spec`) and `hessian` (flat vector). Wired
into `market_gradient`, `model_gradient`, `spot_delta`,
`curve_pillar_deltas`, `dual_delta`, `theta`, `market_greeks`, `market_risk`,
`greeks()`, `greek()`; `mode=None` is bit-identical to before (theta keeps
its rule). Forward / FD differentiate only the declared entries. Per-kind
bump conventions were *not* built: the FD step is per element,
`max(rel·|x|, abs)`, and the result is in derivative units like the other
modes (reporting units stay in `KeyedSensitivities`). Quote risk keeps its
two functions. Tests: `tests/test_greeks/test_modes.py`. Still open
(roadmap § 5.8 "Freeze the numerics"): the PDE grid (needs Step 2's explicit
grid) and the diffrax adjoint (`Forward()` raises a TypeError through the
diffrax MC routes). Observed while documenting: PDE theta by `Reverse()`
runs (−6.414132 vs exact −6.414028; the default one-day bump gives
−6.417010) — input for open question 5. PDE delta differs between modes
(autodiff 0.636813, central FD 0.636832; closed form 0.636831), the
moving-grid effect in spot for bumps.

**Step 0 — Sensitivity modes + frozen numerics (design discussed with the
user, 2026-12-05; do with Step 1).** A thin layer on the sensitivity
functions, not on `price()` (whose `method=` already names the engine):
`mode="reverse"` (default; today's `eqx.filter_grad`), `mode="forward"`
(`jvp` / `jacfwd`: few inputs, many outputs — spot-ladder vega, revaluation
directions), or `mode=FiniteDifference(h=..., scheme="central")` (a spec
object, since FD needs per-input-kind bump conventions: relative spot,
absolute vol, bp on zero rates vs DFs, …). Second order: `jax.hessian` /
second differences. Every mode returns the same pytree (`MarketRisk`,
gradient pytrees), so comparing modes is a pytree subtraction. Applies to
`market_gradient`, `model_gradient`, `market_risk`, `market_greeks`,
`greeks()`; unifies the existing ad-hoc choices (theta's autodiff-vs-bump
rule, quote risk's adjoint / autodiff routes).
It is only thin if every mode differentiates the same function, so the layer
first calls `freeze_numerics(instrument, model, market, method, config)`,
which materialises everything input-dependent at the base point X0 and returns
a config used by all modes: the PDE grid (fills the optional explicit grid of
Step 2 — this answers Step 2's open question: an array field on
`PDEConfig`), the MC key (common random numbers) and, for `mode="forward"`,
the diffrax adjoint (`DirectAdjoint`, `max_steps=n_steps`). The CRR tree has
nothing to freeze (its lattice moves with spot and vol): FD through it is an
average, and the layer should say so. FD is the non-thin part: bump
conventions per leaf kind, and which leaves (`declared_entries`, as
`market_risk` already uses) — two prices per declared input.

**Status 2026-12-06 — Step 1 done for the European call.** Library module
`valax/greeks/convergence.py` (`derivative_study`, `DerivativeStudy`,
`LevelStudy`, `format_study`; user decision: library, not a test helper).
Functions take the inputs as a tuple of scalars so only the studied entries
carry a tangent (needed: diffrax refuses a traced expiry even when spot is
differentiated); the sweep runs through one cached `jit(vmap(f))` per
function, with the stencils of `FiniteDifference` / `hessian`. Additions
found necessary while measuring: a one-sided check (forward vs backward
plateaus) that reclassifies a first-order "bug" as a kink at the point
(CRR delta at spot 100: autodiff 0.585 is the backward slope, the central
bump 0.5987 averages 0.612 / 0.585 — the `jnp.maximum` tie question);
`bump_ok` (the bump route's own verdict); `bump_rtol`; verdict `"raises"`.
Tests: `tests/test_greeks/test_convergence.py` (18, synthetic) and
`tests/test_greeks/test_engine_derivatives.py` (72 cells pinned in the
artifact `tests/golden/engine_derivatives.csv`, regenerated with
`REGEN_GOLDEN=1`; fast 42 in ~12 s, slow 30 in ~2 min). The docs plot that
file without computing anything (`docs/theory/greeks.md` § 6.5, a coverage
map on `docs/coverage.md`); a fix regenerates the artifact and the figure
follows. `OWNERS` (in the test) must name a § 5.8 item for every defective
cell and drop it when fixed. Measured (beyond § 1): PDE autodiff gamma is
right at every spot but its converged bump is ≈ 0 (also vanna at 70 / 130);
PDE volga at 130 has no plateau; tree vega and theta at 70 are 3–4% off
(classified discretisation over 400 → 800); MC theta's bump is right while
autodiff raises; MC vega at 130 is 4.9% off at 40k paths / 25 Euler steps
(inside the 5% MC tolerance; candidate evidence for fix-list item 1, Euler
bias). No noise model for MC: tolerances are per engine. Theta is in the
matrix (`scale=-1`).

**Step 1 — Harness (do first, on Step 0).** A test helper that, for a pricing
function and an input, returns AD and a finite-difference convergence study
(a list of h, every stencil on the frozen numerics of Step 0), plus grid
refinement, and classifies the result with § 1's key diagnostic (bug /
non-smooth / discretisation / average). Parametrise over engines × Greeks ×
spots, including second order and cross terms. Mark slow cases
`@pytest.mark.slow`. This turns every item below into a red/green test.
Include theta (by `mode=Reverse()` against the closed form and an FD study
on frozen numerics) in the Greeks axis.

**Step 1b — deferred (user, 2026-12-06; roadmap § 5.9, "Coordinate arrays
in market and model objects (explore later)").** Not a prerequisite of
Step 2: the explicit PDE grid lives on `PDEConfig`, which the sensitivity
layer never differentiates, so `stop_gradient` where it is read is enough;
`static=True` cannot hold it (arrays are unhashable, a static value keys
compilation, and grids are built under `jit`). What remains is the float
array leaves that *place* market / model objects (surface strikes /
expiries / tenors, leverage grids, piecewise-σ `volatility_times`): reverse
mode differentiates them and `FiniteDifference` bumps them. Accepted for now
(a sensitivity to a coordinate is well defined; the reporting layer can drop
it). Explore later: what a bumped coordinate does at a `bucket_index` /
interpolation axis, and whether to mark them in the field definition.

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
Expiry is a placement input too (`x_width ∝ vol·√T`), so this step also
cleans PDE theta by autodiff (Step 5c).
Resolve open question 1 before merging. Acceptance: § 6.4's PDE row all green
(volga < 1%), existing PDE / QuantLib comparison tests unchanged, prices
bit-identical.

**Status 2026-12-06 — Step 2 done for the equity recipes.** Design changed
with the user from "array field on the config" / "static anchor" to a
separate **dynamic config** (`price(..., dynamic_config=...)`): `config`
stays all static (hashed, compared on `PricingResult.config` and calibration
provenance, compilation key), `dynamic_config` is traced, never-differentiated
data (`PDEDynamicConfig(grid, vanilla_grid)`; `key` is the MC analogue).
Implemented: (1) `stop_gradient` on spot, vol and expiry in
`uniform_log_spot_grid` and the barrier half-width (barrier edge live); (2)
equity recipes split into a registered grid builder (`register_grid`) and a
solve that takes `dynamic_config` (validated before tracing: increasing,
covers the read-off, barrier edge on the barrier, Grid2D for Heston);
`pde_price(grid=)`; `build_dynamic_config` in `valax.core`; routes without a
grid refuse one (analytic, lattice, MC, short-rate PDE); (3) the sensitivity
layer passes a dynamic config to every price and builds one at the base point
for `Forward` / `FiniteDifference`. Evidence: 108 prices across all equity
recipes bit-identical before / after; frozen config at the base point
reproduces the price bit for bit (every recipe); PDE volga at 70 114.516
(300×200) / 114.533 (600×400), vega 8.618 / 8.6186; all PDE autodiff Greeks
within 3.3e-4 over spots 70–130 (§ 6.4); PDE FD delta = AD to 5e-9; bumped
gamma on the frozen grid converges to AD (moving grid → 0); engine matrix: a
"PDE, frozen grid" row is `ok` / bump `ok` in all 18 cells, the per-price-grid
row `ok` by autodiff with bump wrong for gamma / vanna / volga (by design).
Open question 1 answered: the vega claim came with the gamma fix (commit
`398f94dc`), which added gamma tests only; the claim is corrected. Open:
short-rate grids (roadmap § 5.8 "PDE: the short-rate grids", Step 4).

**Step 2b — PDE gamma from the read-off.** Spot Greeks on a fixed grid are
derivatives of `read_off_1d` (a C¹ cubic Hermite), so gamma's error jumps at
nodes. Measured on a fixed ±8-sd, 600 × 200 grid, 200 spots from 40 to 160
(1-year call, K 100, vol 0.2): delta max error 3.5e-5; gamma median 3.5e-5,
max 4.9e-4 (2.7%) at spot 81, 0.08 cells from a node; about 1% relative at
spots 40, 130, 160; about 2e-4 relative at 70 and 100. Try reading gamma
from the grid's own second difference (the discrete V_SS, as the operator
sees it), interpolated, and compare with the harness; also a C² read-off
(cubic spline). Keep the curvature-carrying property the design note needs
(pde-design.md, read-off section). Evidence and table:
`docs/guide/pde.md` § 4, "Where each input enters".

**Step 2c — Payoff smoothing as a shared layer, not per engine (user,
2026-12-05).** Today smoothing lives in four places with three conventions:
`valax/pricing/pde/payoff_smoothing.py` (exact cell average in 1-D,
bias-neutral C¹ kernel in 2-D; width = the node's cell half-variation;
switch `PDEConfig.smooth_payoff`, applied by the short-rate recipes, **ignored
by the equity recipes**); the Hull-White trinomial tree, which imports those
kernels from the PDE package (`smooth_payoff` on its config); MC sigmoid
smoothing of barrier and exercise indicators (`valax/pricing/mc/payoffs.py`,
`recipes.py`), with the width stored **on the instrument**
(`EquityBarrierOption.smoothing`, static) or a recipe argument (default 0.1%
of the exercise price); and nothing for the CRR tree or the MC European.
Design: a shared module of payoff primitives (positive part, indicator,
exercise max / projection) taking a kernel and a width source, configured
through each engine's config (not the instrument: instruments are data-only).
Keep the two kinds distinct, because they do different jobs:
- *resolution-scaled* (numerical remedy): width from the engine's resolution
  (grid cell, tree node spacing), bias → 0 under refinement, prices the true
  contract — the PDE/tree cell average; MC's analogue is a different
  mechanism (conditional expectation over the last step, Brownian bridge);
- *fixed-width* (contract regularisation): width ε in payoff units,
  independent of resolution, bias that does not vanish and must be stated —
  what MC pathwise second order needs (pitfall 05's softplus sweep: volga
  7.54 / 3.39 / 2.35 at ε = 2 / 1 / 0.5 vs exact 2.42).
Consumers: equity PDE recipes (cell average would shrink the volga wiggle of
entry 7 — C¹ only, so not remove it; measure), CRR tree (Step 3 b), MC
(Step 5 b). Moving `payoff_smoothing.py` out of `pricing/pde/` must keep the
short-rate and HW-tree results bit-identical. Migrating
`EquityBarrierOption.smoothing` off the instrument is an API change: plan a
deprecation path.

**Step 3 — Tree.** Options, to be compared with the harness:
(a) fixed node lattice centred on `stop_gradient(spot)` with an interpolated
read-off at spot (the PDE approach); (b) smoothed terminal payoff through the
Step 2c layer (cell averaging at the node spacing, or Black-Scholes at the
penultimate step, "BBS"); (c) document bump-only Greeks. Acceptance: delta error O(1/n), non-zero correct gamma, or
an explicit documented refusal.

**Step 4 — Audit the suspects** in open question 2 with the harness, HW tree
bucketed vega first (it feeds per-trade calibration risk).

**Status 2026-12-06 — short-rate PDE grids done; open questions 2 (short-rate
part) and 4 answered.** `centred_state_grid` detaches its std dev and
`_exact_y_grid` its `ybar` / `ypeak`; prices bit-identical (63 route prices).
Every short-rate recipe takes `dynamic_config` with a registered builder
sharing `short_rate_horizon` with the recipe; `cheyette_exact_price` takes one
(`cheyette_exact_dynamic_config`). Measured: HW 2Y×5Y payer (3% vs 4.42%
forward) volga 139.24 / 140.76 / 139.38 → 138.93 / 138.93 / 138.92 (exact
138.89) at 150 / 300 / 600 nodes; frozen-grid FD = AD to ≤ 4e-9 on HW, G2++,
Cheyette 1F / 2F, moving-grid FD 1e-5 to 3e-3 off. Question 4: the
recalibration-FD oracles must freeze every grid — the trade's and, for a PDE
basket, the basket's: new `swaption_basket_node(dynamic_configs=)` +
`basket_dynamic_configs`. Then FD = adjoint ≤ 5.3e-6 everywhere (HW, G2++,
Cheyette per-trade, all bootstraps; up to 1.8e-3 with rebuilt grids; freezing
only the Bermudan made Cheyette worse, 1.2e-3). Solver convergence was not
disturbed (every fit converged; the frozen-grid fit at the base inputs lands
within the stopping tolerance, Cheyette σ 1.6e-8, β 1.1e-6). Phase-4 golden:
8 PDE-gradient entries re-captured (exactly the grid-sizing parameters).
HW tree audit (`tests/test_greeks/test_short_rate_derivatives.py`): vega,
∂/∂a right; cross within 1.1%; volga one point in the money 3.7% low and not
converging — open (roadmap § 5.8 "Hull-White tree: level spacing moves with
σ").

**Status 2026-12-07 — Step 4 audit complete.** General HW tree
(`price(method="lattice")`, 100 → 200 steps), σ(t) with buckets [0,1), [1,2),
[2,3), [3,∞) = 1.2%, 0.9%, 1.1%, 1.0%, a = 5%; 3Y×5Y European payer (reference:
Jamshidian with σ(t), by autodiff) and a Bermudan exercising 1–4Y into a swap
ending 6Y (reference: autodiff of the PDE on a 1200×600 frozen grid), ATM and
1 point ITM. Bucketed vegas within 0.53% (most ≤ 0.3%), ∂V/∂a within 0.12%,
σ₀·a cross within 0.16%, autodiff = converged bump in every cell — so lattice
calibration Jacobians are exact for their discrete map and bucketed risk is
first-order accurate. Bucket volgas: ATM ≤ 0.74%; ITM 2.2–2.6% off and
oscillating under refinement (European volga₂ −7.2% → +2.2%; Bermudan volga₁
+0.9% → −2.6%, volga₂ −9.1% → −2.6%). PDE frozen grid in the same cells:
vegas ≤ 1.8e-4, volgas ≤ 3.2e-3. Conclusion: one open tree item (second
order in σ), no first-order defect; Step 3 should cover the HW tree with the
CRR tree. Script: the σ(t) cases of `/tmp/tree_audit.py` (not pinned in a
test).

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
(the fixed-width kind of the Step 2c layer), the likelihood-ratio
or a mixed pathwise-LR estimator (already planned), or conditional
expectation over the last step. Decide whether second-order MC Greeks should
be refused, warned about, or smoothed by default. Acceptance: vanna, volga,
gamma by autodiff within MC error of FD and of the closed form, with the
smoothing bias measured and stated.

**Step 5c — Theta by autodiff (user, 2026-12-06; roadmap § 5.8, "Theta by
autodiff on every engine").** The default rule's premise ("the time grid
cannot be differentiated") is wrong: `n_time` is static, `dt = T / n_time`
is a float. Measured with `mode=Reverse()`: European PDE −6.414132 (exact
−6.414028, one-day bump −6.417010); American PDE −2.237416 (bump −2.239735,
FD at 1e-3·T −2.237349); the tree already uses autodiff. To switch the
default: (a) MC fails ("t0 cannot be autodifferentiated": paths integrate
over `[0, T]` with save times from `T`) — time change to `[0, 1]` with `T`
in the coefficients (`μT`, `σ√T`), which also helps Step 5's exact sampler;
(b) PDE grid width ∝ √T — Step 2; (c) event dates snapped to the time grid
(`rates_payoffs.py` `jnp.round(times / dt)`) — event-aligned time grids, or
document the limit. Then `theta(mode=None)` uses autodiff everywhere and the
one-day bump stays as `FiniteDifference(rel_step=0, abs_step=1/365,
scheme="backward")`. Fix the `theta` docstring and the tutorial § 8 text with
it. Date-based (rates) trades: the valuation-time leaf of § 4 below.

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

**Sequence.** 0 (modes, done) → 1 harness (done) → 2 PDE
(+ 2b gamma read-off) → 2c smoothing layer → 3 tree → 4 audit → 5 MC second
order → 5c theta → 6 docs (as each step lands, not at the end — the § 6.4
self-checks force it). Deferred: 1b (coordinate arrays, explore later).
Separately, not part of this plan: the dispatch
change (exact-type dispatch, tuple `register_pricer`, rule rewording in
CONTRIBUTING § 2.7 / AGENTS.md).

## 4. Beyond the engines: risk over the input pytrees

Direction agreed with the user (2026-12-06); roadmap § 5.9. A risk engine
reports thousands of factors, not named Greeks. `price()` is a pure function
of pytrees, so the gradient over `(instrument, model, market)` *is* the full
risk; names are a separate reporting layer. Principles:

- Differentiate every differentiable leaf. A leaf that is not a risk factor
  is harmless (the reporting layer maps or drops it), coordinates included
  (Step 1b, deferred); numerical configuration stays on the engine config,
  out of the differentiated trees.
- Labels come from key paths (`tree_flatten_with_path`), reusing the
  `KeyedFactorLayout` identifiers rather than a second flattening.
- Trader factors (buckets, quotes, units, zero rates vs DFs, tenor-stable
  identities) are composable linear maps applied after the gradient.
- Adjoint chains need not run end to end: stop at a level (risk to curve or
  surface nodes), sweep a sub-chain (model leg only, or curves → vols with
  the model fixed), and expose the cotangent at every level. Today
  `chain_adjoint` always sweeps to the quotes and returns only quote /
  fixed-input cotangents.
- Theta as a gradient entry for date-based trades: a float valuation-time
  leaf `τ` on `MarketState`, with a declared hold-fixed convention;
  instantaneous `∂V/∂t` (no cash-flow / fixing / exercise jumps) vs the
  one-day roll of roadmap § 4.4 (with them).
- Scale: one reverse pass for a book total; per-trade risk sparse via
  `declared_entries`; second order by Hessian-vector products and bucketed
  gammas, not full Hessians.

Prerequisite: the engine steps of § 3 — with thousands of factors finite
differences are a cross-check, so autodiff has to be right on every engine.
Suggested order after § 3: whole-input sensitivity in one call → path-labelled
factor table → partial adjoint chains → reporting layer → `τ` → second order
at scale → book-level pass.

## 5. Related items already on the fix list

1. Exact GBM sampler; `paths.py` docstring calls Euler unbiased for GBM.
2. `flat_curve` docstring says flat extrapolation keeps the zero rate constant
   (it holds the discount factor flat).
3. Default `RatesWorldSpec` pillars (to 10Y) cannot span the default cube's 5Y×10Y cell.
4. `keyed_parametric_scenarios` silently treats an unknown `distribution` as normal.
