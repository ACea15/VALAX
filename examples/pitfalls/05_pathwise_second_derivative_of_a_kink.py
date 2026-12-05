"""Pitfall 05 — making a second derivative run is not making it right.

SYMPTOM
    Second-order Greeks of a Monte Carlo call by autodiff: gamma is exactly
    zero, and vanna / volga raise ("Reverse-mode differentiation does not work
    for lax.while_loop"). Switching the diffrax adjoint to ``DirectAdjoint``
    makes them run, returning vanna 0.38 (exact -0.097, wrong sign) and
    volga -9.7 (exact 2.4).

DIAGNOSIS
    Two independent problems.
    (a) Library, and documented. diffrax's default
        ``RecursiveCheckpointAdjoint`` supports one reverse pass: its backward
        pass is a while_loop (cannot be reverse-differentiated again) inside a
        custom_vjp (cannot be forward-differentiated). diffrax documents
        second derivatives as ``jax.hessian`` (forward over reverse), adding
        ``DirectAdjoint`` when saving with ``SaveAt(ts=...)``. VALAX's
        ``greeks()`` uses reverse over reverse, and ``generate_gbm_paths``
        saves with ``SaveAt(ts=...)``, so both routes fail with the default.
    (b) Mathematics. The payoff max(S_T - K, 0) has a kink. Its second
        derivative is a spike at the strike, and the exact Greek includes the
        mass of paths crossing it; a pathwise derivative evaluates each path at
        a fixed point and never sees the spike. Gamma loses all of it (zero),
        vanna and volga part of it (biased, plausible-looking). Every route
        that runs gives the same biased number, and a bumped gamma converges
        to the same zero as the bump shrinks. Smoothing the kink restores them.

KNOBS
    EPS (smoothing width: volga is very sensitive to it), N_PATHS, the bumps.

See docs/architecture/numerical-pitfalls.md, entry 8, and
docs/theory/greeks.md sections 6.3-6.4.
"""

# %%
import diffrax
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from valax.models.black_scholes import GBMDiffusion, GBMDrift

SPOT, STRIKE, RATE, VOL, EXPIRY = 100.0, 100.0, 0.03, 0.2, 1.0
N_STEPS, N_PATHS = 50, 20_000
EPS = (2.0, 1.0, 0.5)
SPOT_BUMPS = (5.0, 2.0, 1.0, 0.5, 0.1, 0.02, 1e-3, 1e-4)

keys = jax.random.split(jax.random.PRNGKey(0), N_PATHS)
S, v = jnp.asarray(SPOT), jnp.asarray(VOL)
TS = jnp.linspace(0.0, EXPIRY, N_STEPS + 1)


def terminal_spots(spot, vol, adjoint, saveat):
    """GBM paths as ``generate_gbm_paths`` builds them, with a choosable adjoint and save mode."""
    dt = EXPIRY / N_STEPS

    def one(key):
        bm = diffrax.VirtualBrownianTree(t0=0.0, t1=EXPIRY, tol=dt / 2, shape=(), key=key)
        terms = diffrax.MultiTerm(diffrax.ODETerm(GBMDrift(mu=jnp.asarray(RATE))),
                                  diffrax.ControlTerm(GBMDiffusion(sigma=vol), bm))
        return diffrax.diffeqsolve(terms, diffrax.Euler(), t0=0.0, t1=EXPIRY, dt0=dt, y0=spot,
                                   saveat=saveat, adjoint=adjoint).ys[-1]

    return jax.vmap(one)(keys)


def call(spot, vol, adjoint=diffrax.DirectAdjoint(), saveat=diffrax.SaveAt(t1=True), eps=None):
    ST = terminal_spots(spot, vol, adjoint, saveat)
    payoff = jnp.maximum(ST - STRIKE, 0.0) if eps is None else eps * jax.nn.softplus((ST - STRIKE) / eps)
    return jnp.exp(-RATE * EXPIRY) * jnp.mean(payoff)


d1 = (jnp.log(S / STRIKE) + (RATE + v ** 2 / 2) * EXPIRY) / (v * jnp.sqrt(EXPIRY))
d2 = d1 - v * jnp.sqrt(EXPIRY)
vega = S * norm.pdf(d1) * jnp.sqrt(EXPIRY)
print(f"exact: gamma {float(norm.pdf(d1) / (S * v * jnp.sqrt(EXPIRY))):.4f}  "
      f"vanna {float(-norm.pdf(d1) * d2 / v):.4f}  volga {float(vega * d1 * d2 / v):.4f}")


def attempt(g):
    try:
        return f"{float(g(S, v)):.4f}"
    except Exception as e:                   # the bench keeps running
        return f"raises {type(e).__name__}"


def second_order(f):
    return {name: attempt(g) for name, g in (
        ("gamma", jax.grad(jax.grad(f, 0), 0)),
        ("vanna", jax.grad(jax.grad(f, 0), 1)),
        ("volga", jax.grad(jax.grad(f, 1), 1)))}


# %% 1. Which autodiff routes run? (volga; reverse over reverse vs diffrax's documented jax.hessian route)
for sname, saveat in (("SaveAt(t1)", diffrax.SaveAt(t1=True)), ("SaveAt(ts)", diffrax.SaveAt(ts=TS))):
    for aname, adjoint in (("default", diffrax.RecursiveCheckpointAdjoint()), ("Direct", diffrax.DirectAdjoint())):
        f = lambda s, vol: call(s, vol, adjoint, saveat)
        print(f"{sname} {aname:8s} rev(rev) {attempt(jax.grad(jax.grad(f, 1), 1)):>16s}   "
              f"fwd(rev) {attempt(jax.jacfwd(jax.grad(f, 1), 1)):>16s}")

# %% 2. When they run, they are wrong: all three second-order Greeks with DirectAdjoint
print("DirectAdjoint:", second_order(lambda s, vol: call(s, vol)))

# %% 3. A finite-difference convergence study (common random numbers) lands on the same zero gamma
price = jax.jit(lambda s: call(s, v))
print("bumped gamma:", "  ".join(f"h={h:g}: {float((price(S + h) - 2 * price(S) + price(S - h)) / h ** 2):.5f}"
                                 for h in SPOT_BUMPS))

# %% 4. Smooth the kink: they come back (volga converges as EPS shrinks)
for eps in EPS:
    print(f"smoothed, eps={eps}:", second_order(lambda s, vol: call(s, vol, eps=eps)))

# %% WAY OUT (not applied here)
# - (a) Second order as forward over reverse (jax.hessian), with DirectAdjoint
#   or a terminal SaveAt where the paths are not needed; or an exact GBM
#   sampler with lax.scan (also removes the Euler bias).
# - (b) A smoothed payoff with a documented width / bias trade-off, the
#   likelihood-ratio or a mixed pathwise-LR estimator, or conditional
#   expectation over the last step; or refuse second-order MC Greeks.
# Tracked in AUTODIFF_GREEKS_INVESTIGATION.md and docs/roadmap.md section 5.8.
