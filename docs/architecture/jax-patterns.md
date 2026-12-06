# JAX Patterns in VALAX

VALAX is JAX-native end to end. Every model, instrument, curve, surface, payoff,
and pricer is a `jax.jit`-compilable, `jax.grad`-differentiable,
`jax.vmap`-vectorisable function. This document is the canonical reference for
the JAX idioms that recur throughout the codebase — what they are, why they
work, and which file:line shows each one in production use.

It is deliberately opinionated. JAX has many ways to express the same thing,
and VALAX picks one per situation and uses it consistently so that contributors
can read across modules without re-deriving the conventions every time.

The intended audience is anyone touching VALAX source: contributors writing new
pricers, reviewers checking that a PR doesn't accidentally break autodiff, and
quants who want to understand why the code is shaped the way it is.

---

## §1 — Trace time vs runtime: the foundational distinction

The single mental model that unlocks everything else.

When you call a JAX-transformed function (`jax.jit`, `jax.grad`, `jax.vmap`),
JAX runs your Python code **once** with abstract placeholders standing in for
the array arguments. This is *tracing*. The result of tracing is a *jaxpr* — a
small, typed IR — that gets compiled to XLA and executed at *runtime*.

Two kinds of values flow through your code:

| Value kind | Resolved | Visible to JAX | Examples |
|---|---|---|---|
| **Python values** | At trace time | Used to *select* control flow | strings, Python ints, Python bools, `eqx.field(static=True)` leaves, dict keys, tuple structures, dataclass type identities |
| **JAX abstract values** | Inside the jaxpr at runtime | Become tensors in XLA | `jnp.ndarray`, `Float[Array, ""]`, anything coming out of `jnp.` |

The rule is short:

> Python `if`, `for`, `isinstance` are fine on Python values.
> Python `if`, `for`, `isinstance` on JAX abstract values raise
> `ConcretizationTypeError`.

When you see a Python `if` or `isinstance` in VALAX, you are looking at a
*trace-time* branch — it runs once, in Python, before any JAX value exists.
The unselected branch is not compiled. The selected branch becomes part of the
jaxpr. JAX never sees the condition.

When the branch genuinely depends on a runtime value (a comparison of two
arrays, a stopping criterion, an early-exit), the right tool is `lax.cond`,
`lax.switch`, `lax.scan`, `lax.fori_loop`, or `lax.while_loop`. These get
compiled into XLA control flow primitives.

The rest of this document is a catalogue of patterns that exploit this
distinction.

---

## §2 — Static dispatch patterns

VALAX uses three forms of trace-time static dispatch. All three are
mechanically equivalent — Python decides at trace time which branch enters the
jaxpr. They differ in *what gets dispatched on* and where the choice lives in
the API.

### 2.1 Python `if` on a kwarg literal

The most direct form. A keyword argument is a Python string (or Python int /
bool); the Python interpreter runs the `if` before tracing starts.

**Example.** `valax/pricing/mc/local_vol_paths.py:179,197` (the same pattern recurs in `valax/pricing/mc/slv_paths.py:184` for SLV scheme dispatch):

```python
def generate_local_vol_paths(model, spot, T, n_steps, n_paths, key,
                              *, scheme: Literal["midpoint_euler", "milstein"] = "midpoint_euler"):
    ...
    if scheme == "midpoint_euler":
        def step(carry, scan_input):
            ...  # cheaper, weak-order-1 step
    else:  # scheme == "milstein"
        _sigma_and_grad_scalar = jax.value_and_grad(
            lambda kk, tt: dupire_local_vol(surface, kk, tt), argnums=0,
        )
        def step(carry, scan_input):
            ...  # strong-order-1 step using value_and_grad
    ...
    _, log_S_seq = jax.lax.scan(step, log_S0, (times, keys))
```

Only the selected `step` closure enters the `lax.scan` body. The other branch
is never traced. Under `jax.jit`, each distinct `scheme` value gets its own
compilation cache entry — Python strings are hashable and JAX treats them as
static cache keys by default.

**Why not `jnp.where` or `lax.cond` here?** Both alternatives would *compile
both* branches and select between their results at runtime — defeating the
entire point of having a "cheap default scheme" and an "opt-in expensive
scheme." Python `if` produces strictly less XLA code.

### 2.2 `isinstance(model, …)` on a pytree type

Same mechanism, but the trace-time information is the **Python type** of the
input model rather than a kwarg literal.

**Example.** `valax/pricing/mc/engine.py:55-65`:

```python
def mc_price(option, spot, model, config, key, payoff_fn=european_payoff):
    T = option.expiry
    if isinstance(model, HestonModel):
        paths, _ = generate_heston_paths(model, spot, T, config.n_steps, config.n_paths, key)
        rate = model.rate
    elif isinstance(model, LocalVolModel):
        paths = generate_local_vol_paths(model, spot, T, config.n_steps, config.n_paths, key)
        rate = model.rate
    else:
        paths = generate_gbm_paths(model, spot, T, config.n_steps, config.n_paths, key)
        rate = model.rate
    ...
```

`type(model)` is a Python type object — fully concrete at trace time. The
`isinstance` check runs in pure Python; JAX never sees it. The selected
generator function gets traced into the jaxpr, the others don't.

The same pattern appears in `valax/pricing/mc/recipes.py:126,130` inside
`_equity_paths`, which is the helper the unified MC dispatcher uses for every
single-asset equity recipe.

**Why this works for autodiff.** `jax.grad(mc_price)(model)` will traverse only
the differentiable leaves of `model` (the parameters); the *type* of the
container pytree is structural metadata, not a differentiable input. JAX's
pytree machinery (via `equinox`) treats the type identity as compilation-cache
metadata exactly like the static fields in §2.3.

### 2.3 `eqx.field(static=True)` for compilation-cache metadata

When a leaf of a pytree is conceptually a configuration choice rather than a
differentiable value, marking it static moves it from "JAX abstract value" to
"compilation cache key." It is then available to Python branching inside
methods of the pytree.

**Examples** (`grep -rn 'static=True' valax/` finds 21 files; the most
characteristic):

```python
# valax/pricing/mc/engine.py:23-27 — MC configuration
class MCConfig(eqx.Module):
    n_paths: int = eqx.field(static=True)
    n_steps: int = eqx.field(static=True)

# valax/pricing/mc/bermudan.py:21-29 — LSM regression configuration
class LSMConfig(eqx.Module):
    poly_degree: int = eqx.field(static=True, default=3)

# valax/instruments/options.py:19 — payoff direction
class EuropeanOption(eqx.Module):
    strike: Float[Array, ""]
    expiry: Float[Array, ""]
    is_call: bool = eqx.field(static=True, default=True)
```

`n_paths` and `n_steps` are static because they determine the *shape* of the
sampled path tensor — shapes must be known at trace time to allocate XLA
buffers. `is_call` is static because the payoff branches on it via a Python
`if`. `poly_degree` is static because it determines the polynomial basis
dimension in the LSM regression.

These fields are still part of the pytree (so they round-trip cleanly through
`jax.tree_util` operations), but JAX treats them like keyword arguments: they
are part of the compilation cache key, not part of the traced computation. A
different `MCConfig(n_paths=10_000, n_steps=50)` triggers a different XLA
compilation; a different `n_paths=20_000` triggers another. For a given static
config, every call with the same shapes/dtypes hits the cache.

**Anti-pattern.** Marking a *differentiable* value static (e.g.
`spot: float = eqx.field(static=True)`) silently breaks `jax.grad` — the
gradient w.r.t. that field is meaningless because JAX never traced through it.
The discipline is: parameters → traced leaves; configuration → static fields.

### 2.4 When you genuinely need runtime control flow

If the branch condition is a JAX abstract value (a comparison of two arrays, a
flag computed inside the function), Python `if` is wrong and will raise
`ConcretizationTypeError` inside a transformed function. Pick the smallest
`jax.lax` primitive that fits:

| Primitive | Use when |
|---|---|
| `lax.cond(pred, true_fn, false_fn, *operands)` | Two-way branch on a traced bool — both branches compile, runtime picks one |
| `lax.switch(index, branches, *operands)` | Multi-way branch on a traced integer index |
| `jnp.where(cond, x, y)` | Elementwise selection — **both** `x` and `y` are computed everywhere, then masked. See §3 for the autodiff trap |
| `lax.scan(f, init, xs)` | Bounded loop with carry state — the workhorse, see `valax/pricing/mc/paths.py:223` (Heston QE), `valax/pricing/mc/local_vol_paths.py:217` (LV stepper) |
| `lax.fori_loop(lower, upper, body, init)` | Bounded loop without inputs — see `valax/pricing/mc/bermudan.py` (LSM backward induction) |
| `lax.while_loop(cond, body, init)` | Unbounded loop — **no reverse-mode autodiff** (`jax.grad` raises; forward mode works); use only when convergence depends on a runtime condition |

The cost ordering, lowest-to-highest XLA footprint, is roughly: Python `if` (one
branch in the graph) < `lax.cond` (both branches in the graph, runtime select)
< `jnp.where` (both expressions computed everywhere, masked) ≈ `lax.switch`.
Prefer Python `if` whenever the condition resolves at trace time.

### 2.5 When you genuinely need a *value* at trace time (data-dependent shapes)

§2.4 is about control flow. This is its shape-shaped twin, and the harder of
the two: some computation needs an array whose **length depends on the value**
of your data. XLA requires every shape at trace time, so this is not a style
question — it is the one thing that genuinely cannot be traced.

The canonical case in VALAX is the arithmetic average of an overnight index.
It is defined *per rate day*, so the accrual period must be subdivided into
its actual days, and the grid's length is `end - start`:

```python
# valax/curves/instruments.py — _daily_boundaries
n_days = int(np.asarray(end_date) - np.asarray(start_date))   # needs a value
return jnp.asarray(start_date) + jnp.arange(n_days + 1)       # shape n_days + 1
```

**The rule, and the thing to internalise:**

> **Static is for shapes. Dynamic is for values.**

The temptation is to reach for the data's *representation* — "make the dates
NumPy, or static, so they're not traced." Measured, on the pinned
`equinox 0.13.6` / `jax 0.9.2`:

| Dates represented as | Value readable at trace time? | Compilations over 4 distinct schedules | Stack + `vmap` across trades? |
|---|---|---|---|
| `jnp` array, normal field | ✗ | **1** | ✓ |
| `np` array, normal field | ✗ — `eqx.is_array(np.ndarray)` is `True`, so `filter_jit` traces it identically | 1 | ✓ |
| `np` array, `static=True` | ✓ | per schedule | ✗ |
| `tuple[int, ...]`, `static=True` | ✓ | **3** | ✗ |

Three things to take from it:

1. **NumPy is not an escape hatch.** `eqx.filter_jit` partitions on
   `eqx.is_array`, which is true for `np.ndarray`. Inside the trace the field
   is a `DynamicJaxprTracer` either way.
2. **A static `np.ndarray` makes equinox itself complain** —
   *"A JAX array is being set as static! This can result in unexpected
   behavior and is usually a mistake to do."* Treedefs are compared with `==`,
   which is elementwise for arrays. Only hashable Python data (a `tuple` of
   `int`) is a sound static field.
3. **Static dates cost far more than they buy.** They recompile per distinct
   schedule, and — decisively — make legs *unstackable*:
   `tree_map(stack, …)` fails with `Mismatch custom node data`. That collides
   with the portfolio grouping key in `PRICING_ONTOLOGY.md` § 0.1, where
   differing statics already mean instruments "cannot be stacked at all":
   static dates would put **every distinct schedule in its own portfolio
   group**.

So do not promote the data. Promote the **minimum shape-determining scalar**
and leave the data dynamic. VALAX has exactly three sanctioned ways out:

| Escape hatch | Shipped example |
|---|---|
| **1. Precompute eagerly in Python.** Keep the value-dependent work entirely outside any trace. | `valax.dates.schedule.generate_schedule` — roll, stub and EOM logic never enter a trace; the trace sees only the finished date arrays |
| **2. Promote a static *bound*, then clip or mask.** One hashable integer fixes the shape; the data stays dynamic. | `HolidayCalendar.max_closure_run` bounding the unrolled roll in `adjust`; `FloatingLeg.max_days` bounding the daily subdivision of an averaged leg |
| **3. Read concretely *before* indexing.** Only works when the array is a compile-time constant (closed over, not passed in). | `valax.pricing.analytic.legs.floating_leg_pv`, averaged branch |

Hatch 2 is the general one, and clipping is what makes it exact rather than
approximate. Padding each period's grid to a common length and clipping at the
period's own end makes the surplus boundaries contribute
`P(T_e)/P(T_e) - 1`, which is **exactly** zero in IEEE-754 — a float divided
by itself is exactly `1.0`. No mask, no bias, and one bound serves a schedule
of ragged periods.

Its hazard is the mirror image: a bound that is too *small* does not error, it
silently truncates. A 200-day bound on annual periods returned roughly half
the correct average. Any static bound therefore needs a runtime check, and
`eqx.error_if` is the right tool because it fires eagerly, under `jit` **and**
under `vmap`.

Hatch 3 has a trap worth stating explicitly, because the two orderings look
interchangeable and are not:

```python
np.asarray(dates)[i]   # ✓ concrete — NumPy read first, then NumPy index
np.asarray(dates[i])   # ✗ tracer   — jnp index is itself a traced operation
```

Even when `dates` is a compile-time constant, `dates[i]` *inside* a trace is a
tracer, because JAX records the indexing rather than folding it. This is why
`MoneyMarketFuture`, whose dates are **scalar** fields and never indexed, has
always priced fine when closed over, while an array-dated leg did not until
the read was hoisted.

!!! warning "`__check_init__` cannot do this validation"
    A static bound must be checked against the data, and `__check_init__` is
    the wrong place: it re-runs on **any `__init__` executed inside a trace**,
    where the array fields are tracers and reading a value raises
    `TracerBoolConversionError`. (Measured on equinox 0.13.6: flattening and
    unflattening an already-built module does *not* re-run it, so passing a
    module through a `jit` boundary is safe — the rule is about where a module
    is **built**, not about pytree transport.) Keep `__check_init__` to
    structure — `.ndim`, `.shape`, static fields, `is None` — and put value
    checks in an eager builder (`HolidayCalendar.build`,
    `valax.instruments.legs.max_period_days`) or in `eqx.error_if` at the
    point of use.

---

## §3 — The "double where" autodiff-safety pattern

The most subtle JAX issue, and the source of most "my gradient is NaN"
debugging sessions. VALAX uses the double-where pattern in at least four
places; understanding it once unlocks all of them.

### 3.1 The trap

`jnp.where(cond, safe, expr)` looks like it should mean "compute `expr` only
where `cond` is True, otherwise return `safe`." For the *value*, that is
correct. For the *gradient*, it is not.

JAX computes gradients by reverse-mode autodiff over the jaxpr. `jnp.where`
desugars into a primitive that computes *both* `safe` and `expr` everywhere
and then masks. If `expr` contains a divide-by-zero or `log(0)` or
`sqrt(negative)` anywhere — even at points where `cond` is False and the value
would be masked out — the gradient at those points is `NaN` or `Inf`, and that
propagates back through the entire backward pass.

A canonical broken pattern:

```python
# BROKEN: gradient at z=0 is NaN even though the value is "safe"
z_over_x = jnp.where(jnp.abs(z) < 1e-7, 1.0, z / x_z)
```

At `z = 0`, the value is `1.0` (fine). The gradient backward through `z / x_z`
sees a division by `x_z = 0` (because `x_z` is also zero at the ATM SABR
limit), produces `Inf`/`NaN`, and even though `jnp.where` masks the value, it
does *not* mask the gradient flowing into the unselected branch.

### 3.2 The fix: double-where

Substitute safe inputs *into* the problematic expression before the operation,
so the unselected branch evaluates to a benign value with benign gradient. Then
the outer `jnp.where` only picks between two healthy quantities.

**Real example — SABR's `z / chi(z)` ratio at the ATM limit**
(`valax/pricing/analytic/sabr.py:62-65`):

```python
is_small = jnp.abs(z) < 1e-7
safe_z = jnp.where(is_small, 1.0, z)        # inner: replace z with 1 in the divide
safe_x = jnp.where(is_small, 1.0, x_z)      # inner: replace x_z with 1 in the divide
z_over_x = jnp.where(is_small, 1.0, safe_z / safe_x)  # outer: pick the answer
```

The inner `safe_z` and `safe_x` substitute `1.0` *before* the division runs.
The division `safe_z / safe_x = 1.0 / 1.0` is finite with finite gradient. The
outer `jnp.where` then picks between the analytic ATM limit (`1.0`) and the
genuine ratio. The gradient backward through `safe_z / safe_x` is well-defined
everywhere; the outer `jnp.where` masks the value cleanly.

**Real example — Heston COS payoff coefficients at `k = 0`**
(`valax/pricing/analytic/heston.py:163,186-187`):

The `psi_k` integral has a removable singularity at `k = 0`. The fix:

```python
# valax/pricing/analytic/heston.py:186-187
safe_k = jnp.where(k == 0, 1.0, k)
psi_nonzero = (b - a) / (safe_k * jnp.pi) * (sin_d - sin_c)
# ... outer where selects between psi_nonzero and the k=0 analytic limit
```

The same idiom: substitute a benign `safe_k` into the divisor before the
divide, so the unselected branch is never an `Inf` waiting to poison the
gradient.

**Real example — `kappa·dt → 0` Taylor fallback in Andersen QE**
(`valax/pricing/mc/paths.py:143-147`):

```python
kdt_safe = jnp.where(jnp.abs(kdt) > 1e-8, kdt, 1.0)
taylor = 1.0 - 0.5 * kdt + kdt * kdt / 6.0
one_minus_E_over_kappa = dt * jnp.where(
    jnp.abs(kdt) > 1e-8,
    one_minus_E / kdt_safe,    # safe denominator
    taylor,                    # Taylor expansion near zero
)
```

Same pattern: `kdt_safe` ensures the division `one_minus_E / kdt_safe` is
always finite, then the outer `where` picks between the exact ratio (when
`kdt` is non-trivial) and the truncated Taylor series (when `kdt` is small).

### 3.3 The rule

> If a `jnp.where` branch contains a divide, `log`, `sqrt`, `pow`, or any other
> operation that can produce a non-finite value at the unselected points,
> substitute the inputs to that operation with their safe values *first*. The
> outer `jnp.where` should only pick between two values that are both
> mathematically well-defined and have well-defined gradients.

The mnemonic: *the gradient sees everywhere `where` doesn't*.

---

## §4 — Numerical guards that don't poison autodiff

Companion to §3. The double-where pattern handles divide-by-zero-style issues;
this section is about the lighter-weight guards that show up in MC steppers and
calibration routines.

### 4.1 `jnp.maximum(x, tiny)` is smooth and safe

A simple lower clamp:

```python
xi_safe = jnp.where(jnp.abs(xi) > tiny, xi, tiny)   # paths.py:155
# or equivalently
w_safe = jnp.maximum(w, 1e-10)                        # dupire.py:139
```

Both produce the same value. `jnp.maximum` is mildly preferable because it has
a single, locally smooth gradient (1 on the unclamped side, 0 on the clamped
side); `jnp.where` produces a *discontinuous* selection that is technically
non-differentiable at the boundary but JAX defines the gradient by branch
selection so it works in practice.

The danger is the same as §3: if the clamp's argument was *itself* derived
from a problematic computation, you still get NaN gradients. The clamp guards
the **output**, not the intermediate steps. If `w = something / kappa` and
`kappa = 0` is in scope, `jnp.maximum(w, 1e-10)` does not save you — the
division already produced an `Inf`.

### 4.2 The deliberate non-guard: Dupire's denominator

The Dupire local-vol formula has a g-function in the denominator whose sign
detects butterfly arbitrage. VALAX deliberately does **not** clamp it
(`valax/pricing/analytic/dupire.py:40-41,155`):

```python
# numerator clamped (calendar-arb floating-point noise)
numerator = jnp.maximum(dw_dT, 0.0)

# denominator left UNCLAMPED — non-positive denominator is an arb signal
g = 1.0 - (log_moneyness / w_safe) * dw_dk + ...

sigma2 = numerator / g
return jnp.sqrt(sigma2)   # NaN if g <= 0 — intentional diagnostic
```

A NaN at the output here is not a bug. It is the formula telling the caller
that their input vol surface contains a butterfly-arbitrage violation at the
queried `(k, T)`. Clamping `g` would silently produce a wrong answer and lose
the diagnostic. The unit test `TestArbitrageDetection` in `test_dupire.py`
verifies that the NaN does in fact propagate when fed a pathological SVI
slice.

The lesson is that not every numerical issue deserves a guard. A guard should
exist to handle *floating-point noise* in a region where the math is
analytically fine. It should not exist to mask *genuine* numerical problems
that signal upstream issues.

### 4.3 Avoid Python `if` on traced values for "numerical safety"

A very common anti-pattern from quant code ported from C++ or NumPy:

```python
# BROKEN inside any JAX-transformed function
if jnp.any(v < 0):
    v = jnp.maximum(v, 0)
```

The Python `if` on a traced array is `ConcretizationTypeError`. The fix is
simpler than people expect — just always clamp:

```python
v = jnp.maximum(v, 0)   # unconditional, zero overhead, autodiff-clean
```

`jnp.maximum(v, 0)` is a single XLA op. It is faster than the broken pattern
even if it were legal, and it works under `jit`, `grad`, and `vmap` without
qualification.

---

## §5 — Pytrees and equinox

VALAX uses `equinox` as its pytree library. The contract is:

1. Every model, instrument, curve, surface, payoff config, etc. is an
   `eqx.Module`.
2. Differentiable leaves are typed `Float[Array, ""]` or
   `Float[Array, " n_something"]` via `jaxtyping`.
3. Configuration / shape-determining leaves are marked
   `eqx.field(static=True)`.
4. Field declaration order is the pytree flatten order; it is documented in
   docstrings and treated as a stable contract for `eqx.tree_at` consumers.

### 5.1 The field-order contract

`equinox` pytrees flatten in the order fields are declared. Downstream code
that uses `eqx.tree_at(lambda m: m.<field>, model, new_value)` relies on the
field position being stable. VALAX commits to this in docstrings:

```python
# valax/models/heston.py
class HestonModel(eqx.Module):
    """Heston stochastic volatility model.

    Field order (stable contract for ``eqx.tree_at`` consumers):
        v0, kappa, theta, xi, rho, rate, dividend
    """
    v0: Float[Array, ""]
    kappa: Float[Array, ""]
    theta: Float[Array, ""]
    xi: Float[Array, ""]
    rho: Float[Array, ""]
    rate: Float[Array, ""]
    dividend: Float[Array, ""]
```

Same convention for `LocalVolModel`, `SVISlice`, `SVIVolSurface`,
`SABRVolSurface`, `BlackScholesModel`, `LMMModel`, etc. — every Module
in `valax/models/` and `valax/surfaces/` documents its field order
explicitly.

### 5.2 Functional updates via `eqx.tree_at`

Pytrees are immutable. To "change" a field, build a new pytree with the change
applied:

```python
# Bump only v0, keep everything else
bumped_model = eqx.tree_at(lambda m: m.v0, heston_model, heston_model.v0 + 0.001)
```

This is the idiom used throughout calibration (`valax/calibration/heston.py`,
`valax/surfaces/svi.py::calibrate_svi_slice`) and bumping for finite-difference
Greeks (which exist as the QuantLib-comparison sanity check against autodiff
Greeks — production code uses `jax.grad` directly).

### 5.3 `jax.grad` traverses only the differentiable leaves

When you call `jax.grad(f)(model)`, JAX returns a *pytree of the same
structure* whose leaves are the gradients at the differentiable positions.
Static fields are passed through unchanged. Non-array leaves (like a `bool`
that wasn't marked static) raise an error.

Concretely, for `jax.grad(price_fn)(heston_model)` you get back a
`HestonModel` whose `v0`, `kappa`, ..., `dividend` are the seven first-order
parameter sensitivities of the price. No keyword juggling, no manual
unpacking — the gradient pytree has the same shape as the input pytree, which
is why every Greek in VALAX is just one `jax.grad` call.

---

## §6 — JIT cache semantics and autodiff-through-autodiff

### 6.1 The compilation cache key

`jax.jit(fn)` caches compiled XLA programs keyed on:

1. The function identity (`id(fn)`).
2. The *abstract* shape and dtype of every traced input — concrete values are
   not part of the key (that's the whole point of jit).
3. The *concrete* values of every static input — kwarg literals, Python ints
   marked static, `eqx.field(static=True)` leaves.
4. The pytree structure of every input (which fields are present, in what
   order).

A new entry in the cache means a new XLA compilation, which takes
milliseconds-to-seconds. A cache hit is sub-microsecond. The practical
implication:

> Vary your traced inputs all you want (spot, vol, rate — JAX caches once and
> reuses). Vary your static inputs sparingly (every distinct `n_steps`
> recompiles).

For functions where the user might toggle a configuration kwarg in a hot loop
(e.g. the `scheme="midpoint_euler" | "milstein"` choice on
`generate_local_vol_paths`), make the staticness explicit with
`static_argnames` so the recompilation behaviour is documented and
predictable:

```python
jit_fn = jax.jit(generate_local_vol_paths,
                 static_argnames=("scheme", "n_steps", "n_paths"))
```

Without `static_argnames`, JAX's auto-static-detection still works for hashable
types (strings, ints) but the behaviour becomes implicit. The explicit form is
self-documenting and protects against the function signature changing in a way
that flips a kwarg from static-by-default to traced.

### 6.2 Autodiff is composable: nested `jax.grad`, `jax.value_and_grad`, and friends

JAX autodiff is built around composable transformations. Anything that works
with `jax.grad` can be combined arbitrarily with `jax.jit`, `jax.vmap`,
`jax.value_and_grad`, and other transforms — including being differentiated
again.

**Concrete example: Milstein step uses autodiff inside autodiff inside scan.**
The Milstein scheme on `generate_local_vol_paths`
(`valax/pricing/mc/local_vol_paths.py:200-205`) needs `∂σ_loc / ∂k` at every
time step:

```python
_sigma_and_grad_scalar = jax.value_and_grad(
    lambda kk, tt: dupire_local_vol(surface, kk, tt),
    argnums=0,
)

def step(carry, scan_input):
    ...
    sigma, dsigma_dk = jax.vmap(lambda kk: _sigma_and_grad_scalar(kk, t_n))(k)
    ...
    return log_S_next, log_S_next

_, log_S_seq = jax.lax.scan(step, log_S0, (times, keys))
```

This composes three things:

1. `dupire_local_vol` itself uses `jax.grad` internally to compute
   `∂w/∂k`, `∂²w/∂k²`, `∂w/∂T` from the surface.
2. `jax.value_and_grad(dupire_local_vol, argnums=0)` differentiates *through*
   that — so we're taking a `jax.grad` of a function that already contains
   `jax.grad`. JAX handles this cleanly.
3. The whole thing sits inside `lax.scan`, which sits inside `jax.lax.scan`,
   and may itself be wrapped in `jax.grad(price_fn)` by the caller for vega
   sensitivities.

The contract is: every JAX transform is a pure function on functions, with no
hidden state. They commute (`jit ∘ grad = grad ∘ jit`), they nest, and they
expose the same API at every nesting depth. This is the property that makes
`jax.grad(monte_carlo_price)(svi_surface)` work as a single expression and
return a vega-bucketed gradient pytree — every layer is autodiff-clean by
construction.

### 6.3 `jax.value_and_grad` vs `jax.grad`

When you need both the value and its gradient (Newton solvers, MC steppers
that need `σ` and `∂σ/∂k`), `jax.value_and_grad` is strictly preferable to
calling the function twice or computing both separately. JAX shares the
forward pass between the two outputs at zero extra cost.

VALAX uses `jax.value_and_grad`:

- In the Milstein step (above) — one combined call per path per step.
- In Newton-style implied-vol inversion
  (`valax/pricing/analytic/black_scholes.py::black_scholes_implied_vol`) —
  one call per Newton iteration gets you the price and the vega.

---

## §7 — `stop_gradient` and numerical scaffolds

### 7.1 What `stop_gradient` does

`lax.stop_gradient(x)` returns `x` unchanged. Its tangent (forward mode) and
its cotangent (reverse mode) are zero, at every order: JAX's docstring says it
"prevents the flow of gradients during forward or reverse-mode automatic
differentiation", including nested ones. So to `jax.grad`, `jax.jvp`,
`jax.hessian` and any composition of them, the value is a constant.

It does nothing outside autodiff. A second evaluation at a different input
(a bumped re-price, another `vmap` lane, a scenario) recomputes everything
from the new value, including whatever was built from the detached copy.

### 7.2 On a grid: a constant grid, re-anchored at every evaluation

The PDE grid is the case that matters. `uniform_log_spot_grid` centres its
nodes on the detached spot (`valax/pricing/pde/grids.py:89`) and leaves the
read-off query live:

```python
x_center = jnp.log(lax.stop_gradient(spot))   # grid placement: a constant to autodiff
...
price = read_off_1d(grid, values, jnp.log(spot))  # read-off: live
```

At the evaluation point $x_0$, the autodiff derivatives of
$f(x) = P(\text{grid}(\text{sg}(x)), x)$ are exactly those of
$g(x) = P(\text{grid}(x_0), x)$, the same scheme on a grid built once at $x_0$
and held fixed: `stop_gradient` *is* a constant grid, as far as autodiff at
that point can see. Away from the point the two functions differ, because $f$
builds a new grid at every input. Measured on the 1-D Black–Scholes PDE
(one-year call, strike 100, 20% vol, 300 × 200; spot 70 is the base point),
with `stop_gradient` on both spot and vol at the placement site:

| | Price and every 1st / 2nd derivative by autodiff at the base point | Bumped volga, $h = 10^{-4}$ | Bumped gamma, $h = 10^{-2}$ | Scenario at spot 300 (exact 202.955) |
|---|---|---|---|---|
| Grid from `stop_gradient(spot)`, `stop_gradient(vol)` | identical to 12 digits (volga 114.5162567750) | −22.621 | 0.000000 | 202.954 |
| Grid built once at spot 70, vol 0.2 | identical to 12 digits (volga 114.5162567750) | 114.516 | 0.008797 | 57.929 (outside the grid, which spans spot 31.5–155.8) |

So `stop_gradient` gives the right autodiff Greeks *and* an adaptive grid that
follows every scenario, but bump-and-reprice through it differentiates a
different function: the one whose grid moves. A converged bump then measures
the grid's movement (zero gamma, the wrong volga), which is
[Numerical Pitfalls entry 7](numerical-pitfalls.md#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input).

### 7.3 Which to use

Neither dominates.

- **`stop_gradient` at the placement site** suits valuation: the grid adapts
  to every evaluation, so `vmap`-ed scenario sets and wide shocks stay inside
  it, and autodiff Greeks equal the constant-grid ones. Its cost is that
  autodiff and bumping disagree, so finite-difference validation, bumped
  Greeks, and a P&L explain that compares a Taylor prediction with full
  revaluation all see the grid's re-anchoring (an error of the order of the
  discretisation error in value, but an $O(1)$ error in a converged second
  difference).
- **A grid built once, outside the differentiated function** makes autodiff
  and bumping differentiate the same function, and the grid is explicit
  rather than an invisible convention. Its cost is sizing. The solve lives on
  a truncated domain with approximate boundary conditions: inside it a value
  is an interpolation of the solution, near its edges the boundary condition
  contaminates the solution, and beyond them `read_off_1d` returns the flat
  edge value. A grid sized for the base point (±4 standard deviations of log
  spot, spot 31.6–155.0 at spot 70 and 20% vol) prices spot 70 to 1.8e-4,
  spot 140 to 1.5e-2, spot 160 to −5.1 and spot 300 to −145; at spot 70 and
  60% vol, where the same domain is only about ±1.3 of the new standard
  deviations, the error is −0.34. Sized once for the whole scenario set it is
  fine: at ±8 standard deviations with the node count doubled (same spacing),
  the four points spot 70 / 140 / 300 at 20% vol and spot 70 at 60% vol are
  within 1.9e-4. So a fixed grid costs nodes, chosen up front for the widest
  scenario, rather than accuracy.
- **Cost is not "solve once versus solve every time".** Either way, each
  call of the price or its `jax.grad` re-runs the solve. The difference is
  what `vmap` can share: it batches only what depends on the batched input.
  On a fixed grid spot enters only the read-off, so a spot ladder is one
  solve plus many read-offs; a rebuilt grid depends on spot, so every lane
  solves. Value and delta at 200 spots from 40 to 160: 1.0 ms on a fixed
  ±8-standard-deviation grid of 600 nodes (the same as one point), 100.5 ms
  on a rebuilt ±4 grid of 300 nodes (0.6 ms for one point), with max delta
  errors of 3.5e-5 and 4.3e-4. Vol and rate scenarios change the operator,
  so they need a solve per scenario on either grid.

**The design VALAX uses** (implemented for the equity PDE recipes; the
short-rate recipes follow,
[roadmap § 5.8](../roadmap.md#58-autodiff-greeks-through-numerical-engines))
uses both, each for what it fixes:

1. **`stop_gradient` lives in the grid builder, on every placement input**
   (spot, vol, expiry, and anything else that sizes or centres the grid). A
   grid can then never move under autodiff, whoever builds it and wherever.
   `uniform_log_spot_grid` and the barrier recipe detach spot, vol and
   expiry; vol used to be live, which is what made `pde_price`'s autodiff
   volga wrong: a detach that has to be remembered per input gets forgotten.
2. **Pricers accept an explicit grid**: `pde_price(..., grid=)`, and through
   `price()` a `dynamic_config=PDEDynamicConfig(grid=...)`. Left out, the
   pricer builds one from its inputs (adaptive, right for one-off prices and
   scenarios). Passed in, it is used as is (validated before tracing). It is
   *dynamic* data, not a field of the static `PDEConfig`: configs are hashed
   and compared, and a static grid would also recompile for every base
   point.
3. **Finite differences pass the grid built at the base point $X_0$**
   (`build_dynamic_config`), and evaluate every point of the stencil on it:
   $X_0 \pm \varepsilon/2$ for a first derivative, $X_0 - h, X_0, X_0 + h$
   for a second, the four corners for a cross derivative. Calling the pricer
   at $X_0 + h$ *without* the grid would rebuild it there, and the bump would
   measure the grid's movement again. On that shared grid the finite
   difference converges to the autodiff value
   ([Numerical Pitfalls entry 7](numerical-pitfalls.md#7-autodiff-differentiates-the-function-you-wrote-a-mesh-that-moves-with-the-input),
   constant-grid table). The sensitivity layer does this for every mode that
   re-prices (`Forward`, `FiniteDifference`). Spot ladders pass one grid
   too, and cost one solve.

Two rules whichever way you go:

- **Detach at the placement site only.** `stop_gradient(vol)` returns a
  detached *copy*; every other use of `vol` stays live, so nothing needs
  re-activating afterwards. The same input must stay live in the operator
  coefficients and the read-off. Measured at spot 70 (300 × 200), with `vol`
  detached in different places:

    | `vol` detached in | vega (exact 8.61873) | volga (exact 114.539) |
    |---|---|---|
    | nowhere (as shipped until 2026-12) | 8.65952 | −22.621 |
    | the grid only | 8.61834 | 114.516 |
    | the operator only | 0.04119 | −137.809 |
    | both | 0 | 0 |

    The shipped vega is the operator's contribution plus the grid's movement
    (8.61834 + 0.04119, exactly, by the chain rule); volga also has a cross
    term. Detaching the grid removes only the movement, the discretisation
    artefact. The reverse is not available: no outer transform can restore a
    term a function has detached internally, so a pricer that wants the
    placement term measurable must expose the grid.
- **Never use `stop_gradient` to make a wrong derivative go away.** It is for
  terms that are genuinely not part of the derivative wanted, such as a
  scaffold's placement or a solver's starting point
  ([Gradients § 2](../theory/gradients.md#2-where-plain-autodiff-breaks)).

---

## §8 — Second derivatives: forward over reverse

A second derivative is a derivative of a derivative, and JAX can take each
level in either mode. Two compositions matter:

- **Reverse over reverse**, `jax.grad(jax.grad(f, a), b)`: differentiates the
  backward pass backwards. One call per entry.
- **Forward over reverse**, `jax.jacfwd(jax.grad(f))`, which is what
  `jax.hessian` is: pushes tangents through the backward pass. One call
  returns the whole block, for example gamma, vanna and volga from
  `jax.hessian(price, argnums=(spot, vol))`. This is the composition the
  [Autodiff Cookbook](https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html)
  builds its Hessian from, and it carries one level of reverse-mode tape
  rather than a tape of a tape.

Both compute the same mathematical object. Measured on a one-year call at
spot 90 (gamma, vanna and volga; three `grad(grad)` calls against one
`jax.hessian`):

| Pricer | Values | `grad(grad)` ×3: first call / warm | `jax.hessian`: first call / warm |
|---|---|---|---|
| Closed form | identical | 0.15 s / 0.02 ms | 0.09 s / 0.02 ms |
| PDE 300 × 200 | identical | 1.01 s / 8.4 ms | 0.74 s / 5.9 ms |
| CRR tree, 400 steps | identical | 0.15 s / 1.2 ms | 0.13 s / 1.0 ms |
| Monte Carlo (diffrax paths) | — | raises (`while_loop`) | raises (`custom_vjp`) |
| SABR smile vol, through `calibrate_sabr` (Hessian in the five quotes) | identical | 2.62 s / 0.11 ms (`jacrev(grad)`) | 2.26 s / 0.09 ms |

Where the modes differ is in which custom rules they can pass through.
Reverse over reverse fails through a backward pass that cannot itself be
reverse-differentiated (a `while_loop` with dynamic bounds); forward over
reverse fails through a `custom_vjp` with no forward rule. VALAX defines no
custom derivative rules of its own; its dependencies' rules (optimistix's
implicit adjoint, lineax's solves) support both, as the SABR row shows, and
diffrax's are in §9. No route measured in VALAX runs in reverse over reverse
and fails in forward over reverse (not every route has been tried).

VALAX is split today: the risk layer (`valax/risk/state_sensitivities.py`,
`valax/risk/sensitivities.py`) uses `jax.hessian`; `greeks()` and `greek()`
(`valax/greeks/autodiff.py`) use `jax.grad(jax.grad(...))`. Moving `greeks()`
to one `jax.hessian` over spot and vol gives the same values in one call and
the mode diffrax supports ([roadmap § 5.8](../roadmap.md#58-autodiff-greeks-through-numerical-engines)).

Running is not the same as being right: either mode returns the exact second
derivative of the function as written, including a zero gamma of a
piecewise-linear price
([Numerical Pitfalls entry 8](numerical-pitfalls.md#8-making-a-second-derivative-run-is-not-making-it-right-pathwise-greeks-of-a-kink)).

---

## §9 — diffrax: adjoints and higher-order derivatives

`diffeqsolve` takes an `adjoint=` argument that decides how it is
differentiated, and the choice limits which derivatives exist. From the
[diffrax adjoint reference](https://docs.kidger.site/diffrax/api/adjoints/) and
the [second-order sensitivities example](https://docs.kidger.site/diffrax/examples/hessian/):

| Adjoint | Reverse mode | Forward mode | Second order |
|---|---|---|---|
| `RecursiveCheckpointAdjoint` (default) | yes, one level (binomial checkpointing) | no | `jax.hessian` yes, unless saving with `SaveAt(ts=...)`; reverse over reverse no |
| `DirectAdjoint` | yes | yes | both compositions |
| `ForwardMode` | no | yes | — |

The default's backward pass is a `while_loop` with dynamic bounds (no reverse
over reverse) wrapped in a `custom_vjp` (no forward mode on the primal). The
example page takes second derivatives as `jax.hessian`, asks for
`scan_kind="bounded"` on Runge–Kutta solvers, and for `DirectAdjoint` when
saving at many times. Measured on a replica of VALAX's GBM generator (Euler,
50 steps; volga):

| Save | Adjoint | Reverse over reverse | Forward over reverse |
|---|---|---|---|
| `SaveAt(t1=True)` | default | raises | runs |
| `SaveAt(t1=True)` | `DirectAdjoint` | runs | runs |
| `SaveAt(ts=...)` | default | raises ("Reverse-mode differentiation does not work for `lax.while_loop`…") | raises ("can't apply forward-mode autodiff (jvp) to a `custom_vjp` function") |
| `SaveAt(ts=...)` | `DirectAdjoint` | runs | runs |

Every route that runs returns the same number to every printed digit.

**`DirectAdjoint` costs scale with `max_steps`**, which diffrax defaults to
4096 whatever the step count. On the same generator (20,000 paths, 50 steps)
the warm gradient took 0.94 s with the default adjoint, 1.48 s with
`DirectAdjoint` at the default `max_steps`, and 1.00 s with `DirectAdjoint`
and `max_steps=n_steps`. With a fixed step size, pass `max_steps=n_steps`.

**In VALAX** the diffrax path generators (`generate_gbm_paths`,
`sabr_paths.py`, `lmm_paths.py`) use the default adjoint with
`SaveAt(ts=ts)`, so no second derivative runs through them in either mode;
first-order Greeks are unaffected. The other generators are `lax.scan`
loops, which have neither limit. Making them run is the smaller half of
the problem: the pathwise second derivative of a kinked payoff is biased
whichever adjoint computes it
([Numerical Pitfalls entry 8](numerical-pitfalls.md#8-making-a-second-derivative-run-is-not-making-it-right-pathwise-greeks-of-a-kink)).

---

## §10 — Common breakage modes (quick reference)

The most-failure-prone JAX patterns and their fixes. Bookmark this section; it
catches 80% of real bugs.

| Error / symptom | What you probably wrote | Fix |
|---|---|---|
| `ConcretizationTypeError` | `if some_jax_array > 0:` inside a jit/grad'd function | Use `lax.cond` if the branch must happen at runtime, or make the value static via `static_argnames` / `eqx.field(static=True)` if it should resolve at trace time |
| `TracerArrayConversionError` | `np.asarray(some_traced_value)` or `float(traced)` inside a transformed function | Stay inside `jnp.` for arithmetic; convert to host arrays only *after* the outermost transform returns |
| Silent NaN coming out of `jax.grad` | `jnp.where(cond, safe, problem_expr)` where `problem_expr` is non-finite at the masked points | Apply the double-where pattern from §3 — substitute safe values into `problem_expr`'s inputs first |
| Function recompiles on every call | `jax.jit(fn)`, then varying a Python kwarg in a hot loop | Add `static_argnames=("the_kwarg",)` to make the staticness explicit; vary only the JAX array inputs to hit the cache |
| `TypeError: ... is not a valid JAX type` from a pytree leaf | A non-array Python value (bool, int, str) sitting as a regular `eqx.Module` field without `static=True` | Mark it `eqx.field(static=True)` |
| `jax.grad` returns zero w.r.t. a parameter you expected it to depend on | The parameter was marked `static=True` — JAX never traced through it | Remove the `static=True` marker; if shape determinism is needed, factor the shape out into a separate static config |
| `jax.grad` fails with "input has integer dtype" | `jax.grad` requires floating-point inputs | Cast to float explicitly: `jnp.asarray(x, dtype=jnp.float64)` |
| `jax.vmap` returns wrong shape | `in_axes` defaults to `0` (leading axis); your batch dim is somewhere else | Pass `in_axes=...` explicitly. For pytree inputs, `in_axes=HestonModel(0, None, None, ...)` or use `None` to broadcast |
| Gradient explodes through a `lax.scan` of many steps | Recursive forward-mode accumulation; vanishing/exploding gradient through long sequences | Use `jax.checkpoint` (also known as `jax.remat`) inside the scan body to trade memory for stability |
| `jnp.einsum` returns the wrong values | Subscripts use the wrong axis order, or `jnp.einsum` was called on a list (gets cast to array of objects) | Pass arrays explicitly with `,`-separated subscripts; if in doubt, write it out as an explicit `jnp.sum(a * b, axis=...)` first |
| `ValueError: Reverse-mode differentiation does not work for lax.while_loop or lax.fori_loop with dynamic start/stop values` | Reverse over reverse (`jax.grad(jax.grad(...))`) through a dynamic loop, e.g. diffrax's default adjoint | Take second order as `jax.hessian` (§8); through diffrax see §9 |
| `TypeError: can't apply forward-mode autodiff (jvp) to a custom_vjp function` | Forward mode (`jax.jvp`, `jax.jacfwd`, `jax.hessian`) through a `custom_vjp`, e.g. diffrax's default adjoint with `SaveAt(ts=...)` | `adjoint=diffrax.DirectAdjoint()` with `max_steps=n_steps` (§9) |
| Bumped Greek disagrees with the autodiff Greek through a PDE, even with a converged bump | The grid is rebuilt from the inputs under `stop_gradient`, so bumps move it and autodiff does not | Bump on a grid built once and passed in (§7) |

---

## §11 — Further reading

- **The official JAX documentation** is the canonical reference for primitive
  semantics. Particularly worth reading:
  [How to think in JAX](https://jax.readthedocs.io/en/latest/notebooks/thinking_in_jax.html),
  [JAX Sharp Bits](https://jax.readthedocs.io/en/latest/notebooks/Common_Gotchas_in_JAX.html),
  and the [Autodiff Cookbook](https://jax.readthedocs.io/en/latest/notebooks/autodiff_cookbook.html).
- **Equinox documentation** —
  [`eqx.Module`](https://docs.kidger.site/equinox/api/module/module/) and
  [`eqx.field`](https://docs.kidger.site/equinox/api/module/advanced_fields/)
  cover the static-field machinery.
- **The double-where idiom** is folklore-level JAX wisdom; for a careful
  treatment see the
  [Common Gotchas page](https://jax.readthedocs.io/en/latest/notebooks/Common_Gotchas_in_JAX.html#NaN-in-grad).

In-tree references that walk through specific applications:

- **MC architecture overview** — [`architecture/overview.md`](overview.md)
- **Multi-curve solver design** — [`architecture/production.md` §11](production.md#11-multi-curve-framework),
  with workstream status in
  [`roadmap.md`](../roadmap.md#multi-curve-framework-what-ships-whats-left)
- **Why VALAX is JAX-native** — [Positioning & Design Rationale § 4](../positioning/index.md#4-the-seven-choices-valax-commits-to-and-what-each-one-buys)
  §3 and §4 connect the architectural commitment to JAX with the specific
  pain points it lets VALAX skip.
