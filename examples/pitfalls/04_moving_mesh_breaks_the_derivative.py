"""Pitfall 04 — a grid that moves with the inputs breaks the derivative.

STATUS
    Fixed for the equity PDE (2026-12): the grid builders detach every input
    that places the grid, and ``pde_price(..., grid=)`` / ``price(...,
    dynamic_config=)`` hold it fixed for bumps. Open for the CRR tree. This
    script keeps the reproduction: section 1 rebuilds the old grid (vol live
    in its width) by hand; sections 2 and 3 show ``pde_price`` today.

SYMPTOM (as found)
    Volga of a European call through ``pde_price`` was wrong away from the
    money (spot 70: about -22.6 against a closed form of 114.5), and a finer
    grid did not help. At the money it was right. A finite difference shrunk
    until it converges gave the same -22.6, and bumped PDE gamma converged to
    zero. The CRR tree is worse: autodiff gamma is exactly zero and delta is
    off by O(1/sqrt(n)).

DIAGNOSIS
    Autodiff is computing the exact derivative of the function as written; the
    function is not smooth. ``pde_price`` built its grid inside the priced
    function, centred on spot with a width proportional to vol. As vol moves
    the nodes slide past the strike, the sampled payoff kink jumps from cell
    to cell, and the price carries a wiggle with a period of one node
    crossing. A bumped re-price rebuilds the grid too, so a converged finite
    difference sees the wiggle exactly as autodiff does; a 1-vol-point bump
    only averages over it. The wiggle's amplitude shrinks like dx^2 and its
    period like dx, so its second derivative stays O(1) under refinement.
    The grid also re-centres on a bumped spot (``stop_gradient`` shields only
    autodiff), so bumped gamma collapses for bumps below one cell.

    Hold the grid constant (build it once, outside the differentiated
    function, and reuse it for autodiff and bumps) and everything is textbook:
    finite differences converge to the autodiff value, which converges to the
    closed form as the grid is refined. The tree has no grid to hold: its
    nodes S*u^j*d^(n-j) are the method.

    The tell: shrink the bump until the finite difference stops changing. If
    the plateau agrees with autodiff and both stay wrong as the grid is
    refined, the discrete function's derivative does not converge.

KNOBS
    SPOT (move to 100 and the PDE volga is fine), GRIDS, the bump lists,
    TREE_STEPS.

See docs/architecture/numerical-pitfalls.md, entry 7, and
docs/theory/greeks.md section 6.4.
"""

# %%
import jax
import jax.numpy as jnp
from jax.scipy.stats import norm

from valax.instruments.options import EuropeanOption
from valax.models import BlackScholesModel
from valax.pricing.lattice.binomial import BinomialConfig, binomial_price
from valax.pricing.pde.boundary import bs_european_boundary
from valax.pricing.pde.coefficients import bs_operator
from valax.pricing.pde.config import PDEConfig
from valax.pricing.pde.grids import Grid1D, read_off_1d, uniform_log_spot_grid
from valax.pricing.pde.schemes import solve_backward_1d
from valax.pricing.pde.solvers import pde_price
from valax.pricing.pde.terminal import vanilla_terminal

SPOT, VOL, RATE, EXPIRY, STRIKE = 70.0, 0.2, 0.03, 1.0, 100.0
GRIDS = ((300, 200), (600, 400))
VOL_BUMPS = (3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5)
SPOT_BUMPS = (3.0, 1.0, 0.3, 0.1, 1e-2)
TREE_STEPS = 400

S, v, r, q, T = (jnp.asarray(x) for x in (SPOT, VOL, RATE, 0.0, EXPIRY))
option = EuropeanOption(strike=jnp.asarray(STRIKE), expiry=T, is_call=True)

d1 = (jnp.log(S / STRIKE) + (r + v ** 2 / 2) * T) / (v * jnp.sqrt(T))
d2 = d1 - v * jnp.sqrt(T)
exact = {"volga": float(S * norm.pdf(d1) * jnp.sqrt(T) * d1 * d2 / v),
         "gamma": float(norm.pdf(d1) / (S * v * jnp.sqrt(T))),
         "delta": float(norm.cdf(d1))}


def _solve_on(grid, spot, vol, n_time):
    model = BlackScholesModel(vol=vol, rate=r, dividend=q)
    values = solve_backward_1d(bs_operator(model, grid),
                               bs_european_boundary(grid, option.strike, r, q, True),
                               vanilla_terminal(grid, option.strike, True),
                               expiry=T, n_time=n_time, theta=0.5)
    return read_off_1d(grid, values, jnp.log(spot))


def old_moving_grid(n_spot, n_time):
    """The pricer as found: grid centred on the detached spot, width live in vol."""
    def price(spot, vol):
        centre = jnp.log(jax.lax.stop_gradient(spot))
        half = 4.0 * vol * jnp.sqrt(T)                       # vol live: the defect
        dx = 2 * half / (n_spot + 1)
        grid = Grid1D(nodes=centre - half + dx * jnp.arange(1, n_spot + 1), n=n_spot)
        return _solve_on(grid, spot, vol, n_time)

    return price


def moving_grid(n_spot, n_time):
    """``pde_price`` today without ``grid=``: rebuilt per call, placement detached."""
    return lambda spot, vol: pde_price(option, spot, vol, r, q, PDEConfig(n_spot=n_spot, n_time=n_time))


def constant_grid(n_spot, n_time):
    """``pde_price`` today on a grid built once at the base inputs and held fixed."""
    config = PDEConfig(n_spot=n_spot, n_time=n_time)
    grid = uniform_log_spot_grid(S, v, T, n=n_spot, half_width=config.spot_range)
    return lambda spot, vol: pde_price(option, spot, vol, r, q, config, grid=grid)


def study(name, f):
    """Autodiff against a finite-difference convergence study, for volga and gamma."""
    f = jax.jit(f)
    volga_ad = float(jax.grad(jax.grad(f, 1), 1)(S, v))
    gamma_ad = float(jax.grad(jax.grad(f, 0), 0)(S, v))
    volga_fd = [float((f(S, v + h) - 2 * f(S, v) + f(S, v - h)) / h ** 2) for h in VOL_BUMPS]
    gamma_fd = [float((f(S + h, v) - 2 * f(S, v) + f(S - h, v)) / h ** 2) for h in SPOT_BUMPS]
    print(f"\n{name}")
    print(f"  volga  autodiff {volga_ad:9.3f} | FD " + "  ".join(f"h={h:g}: {x:.3f}" for h, x in zip(VOL_BUMPS, volga_fd)))
    print(f"  gamma  autodiff {gamma_ad:9.6f} | FD " + "  ".join(f"h={h:g}: {x:.6f}" for h, x in zip(SPOT_BUMPS, gamma_fd)))


print(f"closed form: volga {exact['volga']:.3f}, gamma {exact['gamma']:.6f}")

# %% 1. The symptom, as found: converged FD = autodiff, and refinement does not help
for n_spot, n_time in GRIDS:
    study(f"old moving grid (vol live in the width) {n_spot} x {n_time}",
          old_moving_grid(n_spot, n_time))

# %% 2. pde_price today, grid rebuilt per call: autodiff right, bumps still move the grid
for n_spot, n_time in GRIDS:
    study(f"pde_price, grid per call {n_spot} x {n_time}", moving_grid(n_spot, n_time))

# %% 3. pde_price today on a grid held constant: autodiff and bumps agree
for n_spot, n_time in GRIDS:
    study(f"pde_price, constant grid {n_spot} x {n_time}", constant_grid(n_spot, n_time))

# %% 3. The tree: no grid to hold; the converged FD is the slope of one linear piece
tree = jax.jit(lambda spot: binomial_price(option, spot, v, r, q, BinomialConfig(n_steps=TREE_STEPS)))
try:
    print(f"\ntree {TREE_STEPS} steps: delta exact {exact['delta']:.6f}, autodiff {float(jax.grad(tree)(S)):.6f}")
    print("  FD " + "  ".join(f"h={h:g}: {float((tree(S + h) - tree(S - h)) / (2 * h)):.6f}" for h in SPOT_BUMPS))
    print(f"  gamma by autodiff: {float(jax.grad(jax.grad(tree))(S))}")
except Exception as e:                       # keep the bench running whatever happens
    print("tree experiment failed:", type(e).__name__, e)

# %% WAY OUT
# - PDE (applied): stop_gradient on every input that places the grid, inside
#   the grid builder, fixes autodiff (section 2). Bumps still rebuild the grid,
#   so pass one built at the base point -- pde_price(..., grid=), or
#   price(..., dynamic_config=build_dynamic_config(...)) -- for bumped Greeks
#   and ladders (section 3). The sensitivity layer does this itself.
# - Tree: a lattice on a constant reference spot with an interpolated read-off,
#   a smoothed terminal payoff, or bump Greeks with a bump wider than the node
#   spacing S*vol*sqrt(T/n), stated as an average rather than a derivative.
# Tracked in AUTODIFF_GREEKS_INVESTIGATION.md and docs/roadmap.md section 5.8.
