# Hull-White Finite Differences: Bermudans and Callables

## Overview

The Hull-White trinomial tree and the exact-OU Monte-Carlo engine each have a
blind spot. The tree handles early exercise naturally but is awkward to
differentiate (its width $j_{\max}$ is a *shape*, so it must be pinned outside
the trace) and its accuracy is capped by date snapping. Monte Carlo is
differentiable and flexible but needs a regression proxy for the exercise
decision, which turns an exact policy into an estimated one.

The backward PDE has neither problem. Early exercise is a **pointwise
projection on the value function** — no regression, no policy error — and the
whole solve is a fixed-shape sequence of tridiagonal solves, so `jax.grad`
flows through it directly. That makes it the natural engine for **Bermudan
swaptions** and **callable/puttable bonds**, and the third independent route to
prices the other two engines already produce.

---

## 1 · Choosing the State Variable

Written directly in the short rate, the pricing PDE has a drift $\theta(t) - ar$
whose time dependence would force the mesh to move. The standard remedy is the
same change of variable the tree and the MC engine use — split off a
deterministic shift:

$$
r(t) = x(t) + \alpha(t), \qquad dx(t) = -a\,x(t)\,dt + \sigma\,dW(t), \quad x(0) = 0
$$

$$
\alpha(t) = f^M(0,t) + \frac{\sigma^2}{2a^2}\bigl(1 - e^{-at}\bigr)^2
$$

(See [Hull-White MC](hull-white-mc.md) §1 for the derivation; the identity that
makes the drift *exactly* $-ax$ with no residual term is
$\theta(t) = \alpha'(t) + a\,\alpha(t)$.)

Three things fall out, all of which the numerics want:

- the drift does not depend on time, and the diffusion is constant (piecewise
  constant in time with a bucketed $\sigma(t)$, see
  [below](#with-a-time-dependent-volatility)), so the mesh is built once;
- the state starts exactly at the **origin**, so the price is always read off at
  $x = 0$ — a fixed point, unlike the equity solvers whose read-off slides with
  spot and needs `stop_gradient` scaffolding to keep gamma well defined (the
  mesh's width, $\propto$ the state's standard deviation, is still detached,
  [§6](#6-differentiability));
- all dependence on the initial curve is compressed into the scalar
  $\alpha(t)$.

For a claim with value $V(x,\tau)$, $\tau = T - t$, the backward equation is

$$
\frac{\partial V}{\partial \tau}
  = \tfrac{1}{2}\sigma^2 \frac{\partial^2 V}{\partial x^2}
  - a x \frac{\partial V}{\partial x}
  - \bigl(x + \alpha(t)\bigr) V
$$

Only the **discount** coefficient varies — and it varies in both space and
time, because it *is* the short rate. This is why the operator is assembled as
a stack of per-step bands rather than once.

---

## 2 · Why $\alpha$ Must Be Integrated, Not Sampled

The obvious discretisation evaluates $\alpha$ at each step's midpoint, which is
second-order accurate for smooth $\alpha$. It is not smooth. A log-linear
discount curve — VALAX's interpolation, and the market standard — has a
**piecewise-constant instantaneous forward** $f^M(0,t)$ that jumps at every
pillar. Midpoint sampling then leaves an $O(\Delta t)$ error on each step
straddling a pillar.

The symptom is unmistakable: on a flat curve the scheme converges cleanly at
second order, while on a sloped curve it **stalls**, plateauing at a
zero-coupon-bond repricing error of $\sim 4\times10^{-6}$ no matter how finely
time is refined. That is a violation of Hull-White's defining property — it is
supposed to fit the initial curve *exactly*. (Written up as entry 3 of
[Numerical Pitfalls](../architecture/numerical-pitfalls.md) — the flat-curve
fixture is what hid it.)

The fix is to average $\alpha$ exactly across each step. Both halves integrate
in closed form, and the market-forward half telescopes into a discount ratio:

$$
\int_{t_0}^{t_1} f^M(0,s)\,ds = \ln\frac{P^M(0,t_0)}{P^M(0,t_1)}
$$

so each step discounts by precisely the market forward discount factor across
it, for any curve shape. With `hw_alpha_average` in place, convergence is clean
second order on flat, sloped and humped curves alike:

| mesh $n_x = n_t$ | flat | sloped | humped |
|---|---|---|---|
| 100 | 1.31e-05 | 1.56e-05 | 4.68e-05 |
| 200 | 3.29e-06 | 3.91e-06 | 1.17e-05 |
| 400 | 8.23e-07 | 9.78e-07 | 2.94e-06 |
| 800 | 2.06e-07 | 2.45e-07 | 7.36e-07 |

### With a time-dependent volatility

With a piecewise-constant $\sigma(t)$ the convexity part of $\alpha$ changes,
and the diffusion also varies by step. The averaging discipline above carries
over unchanged. Each step's operator row uses the exact step average of
$\sigma^2$ (`hw_mean_variance_rate`) and the exact step average of the
piecewise $\alpha$. A step that straddles a bucket breakpoint therefore carries
exactly its variance and its discount, and the time grid does not need to be
aligned to the breakpoints. The mesh is still built once. Its half-width is set
by the state's standard deviation at the horizon,
$\sqrt{\int_0^{T}\sigma(u)^2e^{-2a(T-u)}du}$. The derivation is in
[Time-Dependent Volatility §4.2](time-dependent-volatility.md#42-pde-exact-step-averages).

Against the Jamshidian closed form with the same $\sigma(t)$, the scheme stays
**second order**, including for a 5× steep $\sigma(t)$, whose finest-mesh error
is $1.4\times10^{-5}$ (`tests/test_pde/test_hull_white_piecewise.py`).

---

## 3 · Boundaries Without a Far-Field Formula

Every Dirichlet boundary in the equity solvers relies on knowing the value
function's asymptotics in closed form. No such formula exists for a callable
bond: its far-field value depends on the entire remaining exercise schedule.

So instead of imposing a *value*, impose a *shape* — zero curvature at both
edges:

$$
\left.\frac{\partial^2 V}{\partial x^2}\right|_{x_{\min}}
= \left.\frac{\partial^2 V}{\partial x^2}\right|_{x_{\max}} = 0
$$

Linearly extrapolating the exterior ghost and folding it back into the stencil
zeroes the first row's sub-diagonal and the last row's super-diagonal, so no
boundary data is consumed at all. This is the 1-D analogue of the
$v = v_{\max}$ treatment in the Heston ADI operator, and it matches how
QuantLib's short-rate FD operators behave.

Two properties bound what it buys:

- it is **exact on affine fields** — where $V$ is linear in $x$ the
  extrapolated ghost *is* the true value, so the folded rows reproduce the
  operator to machine precision;
- the convection term at the edges degrades to a **one-sided** difference
  (forward at the lower edge, backward at the upper), hence first order there.

Both are harmless once the domain is wide enough that the edges carry
negligible probability, and empirically prices are flat in the domain width
from about four standard deviations outward.

---

## 4 · Discrete Events: Cashflows and Exercise

Coupons and exercise decisions enter through a per-step hook on the backward
sweep. Two details carry real money:

**Exercise is decided ex-coupon.** Call and put prices are quoted ex-coupon, so
a holder redeemed on a coupon date still collects that coupon. The projection
therefore runs *before* the coupon is added. Reversing the order undervalues a
callable bond by up to a full coupon — a bug that really occurred in the tree
implementation and was caught by the QuantLib harness.

**Cashflow dates are not snapped.** Snapping a coupon to the nearest time level
displaces it by up to $\Delta t/2$, an $O(\Delta t)$ error that dominates
everything else (it costs $\sim 2\times10^{-3}$ on a five-year bullet, three
orders of magnitude worse than the scheme's own error — entry 4 of
[Numerical Pitfalls](../architecture/numerical-pitfalls.md)). Instead a coupon due at
$t_c$ is attached to the nearest level $t_k$ and scaled by the **analytic**
Hull-White bond price $P(t_k, t_c \mid x)$, exact at every node and for either
sign of $t_c - t_k$. Cashflow timing then contributes no discretisation error
at all.

Exercise dates *are* snapped — a decision has to happen at a time level — but
that error is second order, since the exercise boundary is smooth in time.

For a Bermudan swaption the exercise value is likewise analytic: exercising at
$T_e$ enters the tail swap on the remaining fixed dates, worth

$$
\pm N\Bigl(1 - \sum_{i \ge e} c_i P(T_e, T_i \mid x)\Bigr),
\qquad c_i = K\tau_i + \delta_{in}
$$

at every node, straight from the affine bond price. So the *only* numerical
error in the whole scheme is in the continuation value.

### Kinks: cell-averaged payoff and exercise

The terminal payoff $\max(f, 0)$ (a swaption's swap value, a caplet's
moneyness) and the exercise projection
$\max(C, E) = C + (E - C)^+$ are kinked, and sampling them at the nodes
makes the discrete price only **piecewise** smooth in the inputs. As a
parameter moves, the exercise boundary slides continuously, but each node
switches branch all at once. Every crossing puts a kink in the price, and two
things go wrong:

- the pointwise convergence order in the grid is erratic (a node near the
  boundary flips sign of error as the mesh is refined);
- finite-difference risk becomes step-dependent. A central difference that
  straddles a crossing measures the average slope of two pieces. Autodiff is
  exact on each piece, but on a kink it returns that piece's slope, which can
  differ from the smooth sensitivity by several percent.

The remedy (Pooley, Vetzal & Forsyth 2003) gives each node the **cell average**
of the kinked function rather than its point value. Take $f$ linear across the
node's cell, with $\delta$ its half-variation over the cell, so $f$ ranges over
$[f_i - \delta, f_i + \delta]$. The average of $f^+$ over the cell is then exactly

$$
\overline{f^+}(f, \delta) =
\begin{cases}
\max(f, 0), & |f| \ge \delta, \\[2pt]
\dfrac{(f + \delta)^2}{4\delta}, & |f| < \delta .
\end{cases}
$$

Value and both partial derivatives match at $|f| = \delta$, so this is $C^1$
jointly in $(f, \delta)$. It recovers $\max(f, 0)$ as $\delta \to 0$. Only
nodes whose cell straddles the kink change, each by at most $\delta/4 = O(h)$,
on a band of width $O(h)$. The integrated bias is therefore $O(h^2)$, the order
of the Crank–Nicolson / Craig–Sneyd schemes that consume it.

$\delta$ is read off the grid. Along one axis, the cell of node $i$ is
$[x_{i-1/2}, x_{i+1/2}]$, and the central-difference linearisation gives

$$
\delta_i = \tfrac14\,|f_{i+1} - f_{i-1}| = \tfrac12\,|\partial_x f|\,\bar h_i ,
$$

which is valid on non-uniform grids too. Edge nodes use the one-sided
$\tfrac12|f_1 - f_0|$. On the 2-D (G2++, two-factor Cheyette, exact-$y$) grids
the per-axis values are combined in quadrature,
$\delta = \sqrt{\delta_x^2 + \delta_y^2}$. This is a **separable
approximation**: across a rectangle a linear $f$ is a sum of two uniforms
(trapezoidal), and the formula above swaps that for the uniform with the same
mean and variance. The support-matching choice $\delta_x + \delta_y$
over-smooths by the cross term.

**On 2-D grids the kernel is bias-neutral rather than the cell average.** The
cell average is one-signed: $\int(\overline{f^+} - f^+)\,df = \delta^2/6$ per
crossing. In 1-D that excess is exactly what removes the offset-dependent
error of pointwise sampling. In 2-D an oblique exercise boundary crosses the
nodes at every cell offset, so pointwise sampling is already self-averaging,
and the excess is pure added bias. On a G2++ OTM receiver at 61² nodes with
the time error converged out, it gave a spatial error of
$+8.9\times10^{-3}$, against $+2.7\times10^{-3}$ pointwise. The 2-D recipes
therefore use the $C^1$ kernel with the same band and **zero integrated
bias**:

$$
s(f, \delta) = \delta\Bigl[\tfrac14(u+1)^2 - \tfrac{5}{32}(1 - u^2)^2\Bigr],
\qquad u = f/\delta,\ |u| < 1 ,
$$

and $\max(f, 0)$ outside. The quartic term and its derivative vanish at
$u = \pm1$, so the kernel stays $C^1$, and its integral cancels the
$\delta^2/6$. The price then tracks the pointwise price to within a few
percent of the pointwise error, and it is $C^1$. The cost is a dip of at most
$0.0256\,\delta$ below $f^+$ near $u \approx -0.52$. That is $O(h)$, confined
to the band, and zero in the integral.

!!! note "Design decision: the 2-D kernel"
    The first design applied the exact cell average on every grid. It was
    replaced on 2-D grids by the bias-neutral kernel above because it broke an
    independent oracle: the G2++ dual-curve receiver of
    `tests/test_pricing/test_dual_curve_swaptions.py` (PDE vs the
    Brigo-Mercurio closed form, rtol $2\times10^{-3}$) went from
    $4.6\times10^{-4}$ pointwise to $6.6\times10^{-3}$ with the cell average;
    the bias-neutral kernel gives $3.8\times10^{-4}$. Loosening the oracle's
    tolerance to keep a smoother-looking formula was ruled out. The kernel
    choice is made by grid rank in a single place
    (`valax.pricing.pde.payoff_smoothing.positive_part`), so it is a one-line
    change. **Not tried:** the exact 2-D cell average for a linear $f$ (a
    trapezoidal distribution rather than the uniform-equivalent used for
    $\delta$), which might give both zero excess bias and exact averaging.
    **Not covered:** the equity PDEs (terminal payoffs, the equity Bermudan
    projection, Heston) do not smooth yet.

For exercise, $\delta$ is computed from $E - C$ at the exercise level, and the
projection becomes $C + \overline{(E - C)^+}$, with the 2-D kernel in place of
the overline on 2-D grids. Issuer calls use $C - \overline{(C - E)^+}$. Non-exercise levels are masked out explicitly,
because the neutral $\mp\infty$ obstacle would give an undefined cell
variation. All guards are double-`where`, so gradients are finite everywhere.

The engines apply this by default (`smooth_payoff=True` on `PDEConfig` /
`PDEConfig2D`; see the [PDE guide](../guide/pde.md#55-non-smooth-payoffs-rannacher-start-up-and-cell-averaging)).
Measured effect on the European swaption against the closed form. The ratios
are successive errors as the grid doubles; 4 is clean second order.

| Model / grid refinement | pointwise | smoothed |
|---|---|---|
| Hull-White 3Y×5Y ATM (50→800 nodes), error ratios | 0.81, −63, 4.2, 5.4 | 4.2, 4.0, 4.0, 4.0 |
| Hull-White 3Y×5Y K+100bp, error ratios | 212, 0.12, 2.3, −54 | 3.7, 4.1, 4.1, 4.0 |
| G2++ 3Y×5Y ATM (31²→121²), errors | −3.80e-5, −1.14e-5, −3.24e-6 | −3.91e-5, −1.16e-5, −3.21e-6 |

In 1-D the smoothing fixes the convergence. In 2-D it leaves the accuracy as
it was, and what it adds is the $C^1$ dependence on inputs. That dependence
holds in both cases: central differences of a Bermudan agree with `jax.grad`
to $10^{-8}$–$10^{-9}$ for relative steps from $10^{-4}$ to $10^{-6}$, even at
a point where the pointwise G2++ price has a kink (pointwise spread across
those steps: $6.7\times10^{-4}$). A 401-point parameter scan has no jumps in
its first differences, where the pointwise G2++ scan had 100.

---

## 5 · Validation

| Instrument | Oracle | Agreement |
|---|---|---|
| Fixed-rate bond | analytic curve price | 8e-6, second order |
| European swaption | Jamshidian (VALAX and QuantLib) | ~3e-5 relative |
| European swaption | `ql.FdHullWhiteSwaptionEngine` | ~3e-5 relative |
| Bermudan swaption | `ql.FdHullWhiteSwaptionEngine` | ~2e-4 relative |
| Bermudan swaption | `ql.TreeSwaptionEngine` | ~1.2e-3 relative |
| Callable / puttable bond | VALAX HW tree, `ql.TreeCallableFixedRateBondEngine` | < 5e-3 |
| European swaption, $\sigma(t)$ | Jamshidian with the same $\sigma(t)$ | second order (finest 1.4e-5, 5× steep) |
| Bermudan swaption, $\sigma(t)$ | general HW tree and QuantLib `Gsr` | ~1e-5 ([details](time-dependent-volatility.md#8-validation)) |

Two structural checks complement the numerical ones, and are sharper because
they hold *exactly* rather than to tolerance:

- a callable bond whose call is struck far out of the money reproduces the
  bullet bond to machine precision, isolating the exercise machinery from the
  diffusion;
- a Bermudan swaption with a single exercise date reproduces the European.

A note on the tree comparison tolerance: it is set by the **tree's** accuracy,
not the PDE's. Pricing an effectively option-free bond *on the tree* leaves
$-2.2\times10^{-3}$ to $+3.4\times10^{-5}$ of error depending on the step count —
non-monotone, because the count decides where dates land — against $8\times10^{-6}$
and cleanly second-order for the PDE. Likewise QuantLib's own FD and tree
engines disagree with each other by more than VALAX's PDE disagrees with
QuantLib's FD.

---

## 6 · Differentiability

The solve is a fixed-shape `lax.scan` of tridiagonal solves, so it composes
with `eqx.filter_jit` and `eqx.filter_grad` with nothing special required.
Unlike the trinomial tree — whose half-width $j_{\max}$ determines array shapes
and so must be computed outside the trace — the PDE recipes have no concrete
inputs at all: schedules are scattered with traced indices, so dates stay
traceable.

The mesh's half-width is a number of standard deviations of $x$ at the
horizon, a function of $a$ and $\sigma$, so it would stretch as they move and
slide nodes across the exercise boundary; it is **detached** from autodiff
(`centred_state_grid`), and $a$ and $\sigma$ stay live in the operator, the
terminal values and the events. Before the detachment, volga of a 2Y×5Y
payer struck 1.4 points in the money oscillated under refinement (139.24 /
140.76 / 139.38 at 150 / 300 / 600 nodes, exact 138.89); after, 138.93 /
138.93 / 138.92. The grid can be held fixed for bumps with
`dynamic_config` (built by `build_dynamic_config`).

On that fixed grid, autodiff sensitivities to both $a$ and $\sigma$ match
central differences to $10^{-6}$–$10^{-10}$ across callable bonds, European
swaptions and Bermudan swaptions — including through the exercise
projection. That holds for every step size, not only inside one smooth piece,
because the projection is cell averaged
([§4](#kinks-cell-averaged-payoff-and-exercise)). With
`smooth_payoff=False`, a step that straddles a node crossing returns the mean
slope of two pieces instead. A difference that rebuilds the grid at each
bump adds the grid's own move (1.5e-4 relative on a swaption vega at
201 × 200), which shrinks under refinement.

---

## References

- Hull & White (1990), "Pricing Interest-Rate-Derivative Securities."
- Brigo & Mercurio (2006), *Interest Rate Models — Theory and Practice*, ch. 3.
- Andersen & Piterbarg (2010), *Interest Rate Modeling*, vol. 3.
- in't Hout & Foulon (2010), "ADI finite difference schemes for option pricing
  in the Heston model with correlation."
