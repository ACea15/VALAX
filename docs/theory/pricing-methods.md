[← Models & Theory index](index.md)

# 5. Underlying Numerical Engines

VALAX computes the same risk-neutral expectation by four routes: closed forms,
finite differences, Monte Carlo and lattices. This page derives each route and
states its accuracy and stability properties. How to *use* each engine (its
configuration, recipes and when to choose it) is on the solver guides under
[Numerical Methods](../guide/numerical-methods/index.md), and which instruments
each engine prices is the solver columns of the
[coverage matrix](../applications/instrument-pricing.md#coverage-matrix). How
gradients flow through each engine is on
[Gradients § 4](gradients.md#4-through-time-stepping-and-fixed-points).

### 5.1 Analytical (Closed-Form)

**When available:** For specific model-payoff combinations where the expectation $\mathbb{E}^{\mathbb{Q}}[e^{-rT}g(S_T)]$ can be evaluated in closed form: a European payoff under a model whose terminal distribution is known (lognormal: Black-Scholes, Black-76; normal: Bachelier), an asymptotic implied-vol expansion fed into one of those (SABR via Hagan), or a payoff that is linear in discount factors (bonds and swaps, by static replication with zero-coupon bonds). The models themselves are derived in [Stochastic Models](stochastic-models.md); the engines and their conventions are in the [Analytical Pricing guide](../guide/analytical.md).

**Advantages:** Exact (to machine precision), instantaneous computation, trivially differentiable.

**Limitations:** Only available for simple payoffs under specific models. No closed form for Asian, barrier, Bermudan, or any path-dependent payoff under stochastic vol.

### 5.2 PDE (Finite Differences)

**Derivation:** Apply Itô's lemma to the option value $V(t, S)$ and construct a hedged portfolio (long option, short $\Delta$ units of stock). The no-arbitrage condition forces the portfolio to earn the risk-free rate, yielding the **Black-Scholes PDE**:

$$
\frac{\partial V}{\partial t} + (r-q)S\frac{\partial V}{\partial S} + \frac{1}{2}\sigma^2 S^2 \frac{\partial^2 V}{\partial S^2} = rV
$$

with terminal condition $V(T, S) = g(S)$.

**Log-spot transformation:** VALAX transforms to $x = \ln S$, giving:

$$
\frac{\partial V}{\partial t} + \left(r - q - \frac{\sigma^2}{2}\right)\frac{\partial V}{\partial x} + \frac{1}{2}\sigma^2\frac{\partial^2 V}{\partial x^2} = rV
$$

This removes the $S^2$ coefficient, making the grid uniform in moneyness rather than price — much better numerical behavior.

**Crank-Nicolson scheme** (implemented in `valax/pricing/pde/solvers.py`):

Time-stepping uses the average of explicit and implicit Euler:

$$
\frac{V^{n+1} - V^n}{\Delta t} = \frac{1}{2}\left(\mathcal{L}V^{n+1} + \mathcal{L}V^n\right)
$$

where $\mathcal{L}$ is the spatial differential operator. This gives:

- **Second-order accuracy** in both time ($O(\Delta t^2)$) and space ($O(\Delta x^2)$)
- **Unconditional stability** — no CFL restriction on $\Delta t / \Delta x^2$

Each time step requires solving a **tridiagonal linear system**, handled efficiently by `lineax` in VALAX.

**Rannacher start-up:** Crank-Nicolson can produce spurious oscillations near a payoff discontinuity (digital) or kink (vanilla at the strike), which contaminate the second-order Greeks $\Gamma$ and vega. The remedy is **Rannacher start-up**: replace the first 2–4 CN steps with fully-implicit (backward-Euler, $\theta = 1$) steps. Backward Euler is strongly damping — it annihilates the high-frequency modes that CN merely propagates — after which CN resumes to recover second-order accuracy. This is essential for digitals (whose terminal data is a step) and barriers, and cheap insurance for vanillas.

The figure makes the oscillation visible. It solves the Black-Scholes PDE for a one-year at-the-money call on 300 log-spot nodes with only 10 time steps, which is coarse in time relative to the space step, and reads gamma off the grid. Pure Crank–Nicolson rings around the strike, where the payoff's kink lives, with spikes about ten times the true peak gamma (the axis is clipped; hover for values); two Rannacher steps remove the ringing, and gamma follows the analytic curve to about 1% of its peak. The price itself barely changes; the damage is in the second derivative.

```python exec="on" html="on" source="tabbed-right" title="rannacher_plot.py"
import numpy as np
import plotly.graph_objects as go
from _figures import ACCENT, BLUE, cached, render


@cached
def cn_gamma():
    import jax
    import jax.numpy as jnp

    from valax.instruments.options import EuropeanOption
    from valax.models import BlackScholesModel
    from valax.pricing.analytic.black_scholes import black_scholes_price
    from valax.pricing.pde.boundary import bs_european_boundary
    from valax.pricing.pde.coefficients import bs_operator
    from valax.pricing.pde.grids import uniform_log_spot_grid
    from valax.pricing.pde.schemes import solve_backward_1d
    from valax.pricing.pde.terminal import vanilla_terminal

    S, vol, r, q = jnp.array(100.0), jnp.array(0.2), jnp.array(0.05), jnp.array(0.0)
    option = EuropeanOption(strike=jnp.array(100.0), expiry=jnp.array(1.0), is_call=True)
    model = BlackScholesModel(vol=vol, rate=r, dividend=q)

    # The layers pde_price is built from, kept so the whole grid solution is visible.
    grid = uniform_log_spot_grid(S, vol, option.expiry, n=300, half_width=5.0)
    operator = bs_operator(model, grid)
    boundary = bs_european_boundary(grid, option.strike, r, q, True)
    terminal = vanilla_terminal(grid, option.strike, True)

    def grid_gamma(rannacher_steps):
        V = solve_backward_1d(operator, boundary, terminal, expiry=option.expiry, n_time=10,
                              theta=0.5, rannacher_steps=rannacher_steps)
        x, h = grid.nodes, grid.nodes[1] - grid.nodes[0]
        V_x = (V[2:] - V[:-2]) / (2 * h)
        V_xx = (V[2:] - 2 * V[1:-1] + V[:-2]) / h ** 2
        return jnp.exp(x[1:-1]), (V_xx - V_x) / jnp.exp(2 * x[1:-1])   # Γ = (V_xx − V_x) / S²

    spots, gamma_cn = grid_gamma(0)
    _, gamma_rannacher = grid_gamma(2)
    price = lambda s: black_scholes_price(option, s, vol, r, q)
    gamma_exact = jax.vmap(jax.grad(jax.grad(price)))(spots)
    return dict(S=spots, cn=gamma_cn, rannacher=gamma_rannacher, exact=gamma_exact)


d = cn_gamma()
window = (d["S"] > 60) & (d["S"] < 160)
err = {k: np.abs(d[k] - d["exact"])[window].max() for k in ("cn", "rannacher")}
# Self-check: Rannacher removes most of the Crank–Nicolson ringing in gamma.
assert err["cn"] > 5 * err["rannacher"], err

S = d["S"][window]
fig = go.Figure([
    go.Scatter(x=S, y=d["cn"][window], name="Crank–Nicolson", line=dict(color=ACCENT, width=1.5)),
    go.Scatter(x=S, y=d["rannacher"][window], name="CN + 2 Rannacher steps", line=dict(color=BLUE, width=2.5)),
    go.Scatter(x=S, y=d["exact"][window], name="analytic Γ", line=dict(color="white", dash="dash", width=1)),
])
fig.add_vline(x=100, line=dict(color="rgba(255,255,255,0.25)", dash="dot"),
              annotation_text="strike", annotation_position="top")
fig.update_xaxes(title_text="spot")
fig.update_yaxes(title_text="gamma (axis clipped)", range=[-0.03, 0.06])
fig.update_layout(legend=dict(x=0.62, y=0.98))
print(render(fig, height=430))
```

#### Early exercise as a free-boundary problem

American and Bermudan options turn the PDE into a **free-boundary problem**: at each point the holder takes the larger of continuing and exercising, so the value satisfies the linear complementarity conditions

$$
V \ge g, \qquad \frac{\partial V}{\partial t} + \mathcal{L}V - rV \le 0, \qquad (V - g)\left(\frac{\partial V}{\partial t} + \mathcal{L}V - rV\right) = 0,
$$

where $g$ is the exercise (intrinsic) payoff. VALAX handles the two exercise styles with two projections, both chosen to keep the solve differentiable so Greeks flow from `jax.grad` (per `AGENTS.md`, never finite differences):

- **Penalty method (continuous American).** Add a forcing term $\rho\,\max(g - V, 0)$ to the discretised step that penalises any violation of $V \ge g$; solving the penalised system with a small **fixed** number of iterations per step pushes the solution onto the free boundary. A fixed iteration count of smooth operations differentiates cleanly.
- **Explicit projection (discrete-date Bermudan / callable / puttable).** Apply $V \leftarrow \max(V_{\text{cont}}, g)$ (holder-optimal) or $V \leftarrow \min(V_{\text{cont}}, \text{call price})$ (issuer-optimal) **only** at the exercise dates, which are snapped to specific time-steps via $\text{round}(t/\Delta t)$. This is exactly the projection the Hull-White trinomial tree already uses for callable/puttable bonds (§2.8).

The alternative, **PSOR** (projected successive over-relaxation), is rejected in VALAX: its data-dependent iteration count and non-smooth updates are awkward to differentiate under JAX.

#### Multi-dimensional PDEs and ADI

Models with two state variables — Heston $(\ln S, v)$, stochastic-local vol, or two correlated assets $(\ln S_1, \ln S_2)$ — give a 2-D backward PDE. For Heston, Itô on $V(t, \ln S, v)$ under the risk-neutral dynamics of §2.4 yields

$$
\frac{\partial V}{\partial t} + \tfrac{1}{2} v\,\frac{\partial^2 V}{\partial x^2} + \rho\xi v\,\frac{\partial^2 V}{\partial x\,\partial v} + \tfrac{1}{2}\xi^2 v\,\frac{\partial^2 V}{\partial v^2} + \left(r - q - \tfrac{1}{2}v\right)\frac{\partial V}{\partial x} + \kappa(\theta - v)\frac{\partial V}{\partial v} - rV = 0 ,
$$

with $x = \ln S$. The key difficulty is the **mixed derivative** $\partial_{x v}$ coming from the spot-vol correlation $\rho$ — it couples the two spatial directions, so a fully-implicit step would require inverting a large block-banded operator.

VALAX instead uses **Alternating-Direction Implicit (ADI)** operator splitting. Write the spatial operator as $\mathcal{L} = \mathcal{A}_0 + \mathcal{A}_1 + \mathcal{A}_2$, where $\mathcal{A}_1$ acts only along $x$, $\mathcal{A}_2$ only along $v$, and $\mathcal{A}_0$ is the mixed-derivative term. Each time step is then a sequence of **1-D tridiagonal solves per axis** with the cross term $\mathcal{A}_0$ treated **explicitly**. Three schemes trade cost for accuracy:

| Scheme | Cross-term order | Best for |
|--------|------------------|----------|
| **Douglas** | first | robust default, weak correlation |
| **Craig–Sneyd** | second | accuracy default (adds a correction stage) |
| **Hundsdorfer–Verwer** | second | strongly correlated / convection-dominated (large $\lvert\rho\rvert$) |

The Douglas scheme, for a step from $V^{n}$ to $V^{n+1}$ over $\Delta t$ with parameter $\theta$, reads schematically

$$
\begin{aligned}
Y_0 &= V^n + \Delta t\,\mathcal{L}V^n, \\
(I - \theta\Delta t\,\mathcal{A}_j)\,Y_j &= Y_{j-1} - \theta\Delta t\,\mathcal{A}_j V^n, \quad j = 1, 2, \\
V^{n+1} &= Y_2 ,
\end{aligned}
$$

so the only implicit solves are the two per-axis tridiagonal systems $(I - \theta\Delta t\,\mathcal{A}_j)$ — precisely the machinery already built for the 1-D solver. Craig–Sneyd and HV append one or two further explicit stages that reintroduce the mixed term to second order. ADI is unconditionally stable and is the industry standard for Heston and basket finite differences; VALAX chooses it over a sparse block solve specifically because it reuses the existing `lineax` tridiagonal solver per dimension.

#### Local-volatility PDE

Under Dupire local volatility (§4.4) the same 1-D Black-Scholes PDE holds but with a **state- and time-dependent** diffusion coefficient:

$$
\frac{\partial V}{\partial t} + \left(r - q - \tfrac{1}{2}\sigma_{\text{loc}}^2(x, t)\right)\frac{\partial V}{\partial x} + \tfrac{1}{2}\sigma_{\text{loc}}^2(x, t)\,\frac{\partial^2 V}{\partial x^2} - rV = 0 .
$$

The operator coefficients are no longer constant along the grid: at each node $(x_i, t_n)$ VALAX evaluates $\sigma_{\text{loc}} = \sigma_{\text{Dupire}}(k_i, t_n)$ via `dupire_local_vol` (with $k_i = x_i - \ln F(t_n)$), vectorised with `jax.vmap`. This is why the operator layer accepts callable coefficients rather than constant bands.

#### Boundary conditions

The finite domain requires boundary conditions on the truncated edges. VALAX uses three families: **Dirichlet** (a fixed value — barrier levels, and deep-ITM/OTM Black-Scholes asymptotics), **Neumann** (a fixed first derivative — value linear in $S$ at the far field), and a **linearity / PDE-at-boundary** condition ($\partial_{xx}V = 0$, the robust choice for the variance axis in Heston where no simple asymptotic is available). Continuously-monitored barriers are imposed as an **absorbing Dirichlet boundary** at the barrier level rather than only through the terminal payoff.

**Dimension.** A grid with $n$ nodes per axis has $n^d$ nodes, so the cost grows exponentially with the number of state variables $d$. Finite differences are the most accurate method for $d \le 2$ and become impractical beyond $d = 3$, where Monte Carlo's dimension-free error rate (§5.3) wins.

Usage, configuration and recipes are in the [PDE guide](../guide/pde.md); the solver architecture in the [PDE design doc](../architecture/pde-design.md).

### 5.3 Monte Carlo Simulation

**Mathematical basis:** Directly estimate the risk-neutral expectation:

$$
V_0 = e^{-rT}\,\mathbb{E}^{\mathbb{Q}}[g(S_T)] \approx \frac{e^{-rT}}{N}\sum_{i=1}^{N} g(S_T^{(i)})
$$

where $S_T^{(i)}$ are sample paths generated from the SDE under $\mathbb{Q}$.

**Convergence rate:** The standard error of the MC estimate is:

$$
\text{SE} = \frac{\sigma_g}{\sqrt{N}}
$$

where $\sigma_g$ is the standard deviation of the payoff. This is **independent of dimension** — the key advantage of MC over PDE/lattice methods. To halve the error, quadruple the number of paths.

**Error = noise + bias.** The $1/\sqrt{N}$ rate governs only the *noise*. A time-discretised path also carries a *bias* that no number of paths removes, so the total error falls as $1/\sqrt{N}$ until it meets the bias floor and then stops. The figure prices an at-the-money one-year call under Black-Scholes with VALAX's Euler path generator, 32 independent seeds per path count: with 20 time steps the RMS error tracks $\sigma_g/\sqrt{N}$ all the way down, while with a single step it flattens at the discretisation bias. Past that point, extra paths buy nothing; only more time steps (or an exact scheme) do.

```python exec="on" html="on" source="tabbed-right" title="mc_convergence_plot.py"
import numpy as np
import plotly.graph_objects as go
from _figures import ACCENT, BLUE, cached, n, render


@cached
def mc_convergence(max_log2, n_seeds):
    import jax
    import jax.numpy as jnp

    from valax.instruments.options import EuropeanOption
    from valax.models import BlackScholesModel
    from valax.pricing.analytic.black_scholes import black_scholes_price
    from valax.pricing.mc.engine import MCConfig, mc_price

    S, vol, r, q = jnp.array(100.0), jnp.array(0.2), jnp.array(0.05), jnp.array(0.0)
    option = EuropeanOption(strike=jnp.array(100.0), expiry=jnp.array(1.0), is_call=True)
    model = BlackScholesModel(vol=vol, rate=r, dividend=q)
    exact = black_scholes_price(option, S, vol, r, q)
    keys = jax.random.split(jax.random.PRNGKey(0), n_seeds)

    Ns = [2 ** k for k in range(7, max_log2 + 1)]
    errors = {}
    for steps in (1, 20):
        errors[steps] = jnp.stack([
            jax.vmap(lambda key: mc_price(option, S, model, MCConfig(n_paths=N, n_steps=steps), key))(keys)
            for N in Ns
        ]) - exact                                   # shape (n_N, n_seeds)
    return dict(N=jnp.array(Ns), err1=errors[1], err20=errors[20])


d = mc_convergence(n(15, 12), n(32, 16))
N = d["N"]
rmse = {s: np.sqrt((d[f"err{s}"] ** 2).mean(axis=1)) for s in (1, 20)}
sigma_g = d["err20"][-1].std() * np.sqrt(N[-1])        # payoff std, from the largest N
noise = sigma_g / np.sqrt(N)
bias1 = d["err1"][-1].mean()
# Self-checks: 20 steps is noise-limited; the 1-step bias is significant across seeds.
err1 = d["err1"][-1]
assert rmse[20][-1] < 2 * noise[-1]
assert abs(err1.mean()) > 3 * err1.std() / np.sqrt(len(err1))

fig = go.Figure([
    go.Scatter(x=N, y=noise, name="σ_g / √N (noise only)", line=dict(color="white", dash="dash", width=1)),
    go.Scatter(x=N, y=rmse[20], name="20 time steps", mode="lines+markers", line=dict(color=BLUE, width=2.5)),
    go.Scatter(x=N, y=rmse[1], name="1 time step", mode="lines+markers", line=dict(color=ACCENT, width=2.5)),
    go.Scatter(x=N, y=np.full(len(N), abs(bias1)), name=f"1-step bias ≈ {abs(bias1):.2f}",
               line=dict(color=ACCENT, dash="dot", width=1)),
])
fig.update_xaxes(type="log", title_text="number of paths N")
fig.update_yaxes(type="log", title_text="RMS pricing error (32 seeds)")
fig.update_layout(legend=dict(x=0.62, y=0.98))
print(render(fig, height=430))
```

**SDE discretization:**

For $dS = \mu(S)\,dt + \sigma(S)\,dW$:

| Scheme | Strong order | Weak order | Notes |
|--------|-------------|------------|-------|
| Euler-Maruyama | 0.5 | 1.0 | Simplest, may need small $\Delta t$ |
| Milstein | 1.0 | 1.0 | Adds $\frac{1}{2}\sigma\sigma'(\Delta W^2 - \Delta t)$ correction |

*Strong* order measures pathwise error (what matters for path-dependent payoffs and pathwise Greeks); *weak* order measures the error of expectations (what matters for a European price). Euler is exact for SDEs whose coefficients make the log-process Gaussian (GBM in log-space). Where a process has an exactly-sampleable transition, simulating it exactly removes the discretisation bias altogether: the Gaussian short-rate models are simulated from their conditional moments ([Hull-White MC](hull-white-mc.md)), and the Heston variance by Andersen's (2008) Quadratic-Exponential scheme, where naïve Euler-with-reflection is biased at the zero boundary (§2.4). Which scheme each path generator uses is in the [Monte Carlo guide](../guide/monte-carlo.md#3-path-generators-low-level).

**Variance reduction.** The error $\sigma_g/\sqrt{N}$ can be cut by reducing $\sigma_g$ instead of increasing $N$:

- **Antithetic variates** average $g(W)$ and $g(-W)$. The pair has variance $\tfrac12(\sigma_g^2 + \mathrm{Cov}[g(W), g(-W)])$, which is small when $g$ is close to monotone in $W$.
- **Control variates** estimate $\mathbb{E}[g - \beta(h - \mathbb{E}h)]$ for a correlated $h$ with known mean (a Black-Scholes price under a stochastic-vol model). The optimal $\beta = \mathrm{Cov}(g, h)/\mathrm{Var}(h)$ reduces the variance by the factor $1 - \rho_{gh}^2$.
- **Importance sampling** draws from a measure that puts more mass where the payoff is large and reweights by the Radon–Nikodym derivative ([Girsanov, § 1.3](foundations.md#13-girsanovs-theorem-and-measure-change)).
- **Stratified and quasi-random sampling** replace i.i.d. draws by evenly spread ones, improving the rate towards $O(1/N)$ for smooth integrands.

None is built yet; status is on the [Monte Carlo guide](../guide/monte-carlo.md#8-variance-reduction-planned) and the [roadmap](../roadmap.md#57-monte-carlo-variance-reduction).

Usage, path generators and payoffs are in the [Monte Carlo guide](../guide/monte-carlo.md). Monte Carlo Greeks are pathwise ([Greeks § 6.3](greeks.md#63-pathwise-method-for-mc-greeks)); what breaks for discontinuous payoffs and the fixes are on [Gradients § 2](gradients.md#2-where-plain-autodiff-breaks).

### 5.4 Lattice (Binomial Trees)

**CRR (Cox-Ross-Rubinstein) parameterization** (implemented in `valax/pricing/lattice/binomial.py`):

At each time step $\Delta t$, the stock moves up by factor $u$ or down by factor $d$:

$$
u = e^{\sigma\sqrt{\Delta t}}, \qquad d = \frac{1}{u} = e^{-\sigma\sqrt{\Delta t}}
$$

The risk-neutral probability of an up move:

$$
p = \frac{e^{(r-q)\Delta t} - d}{u - d}
$$

**Derivation:** $u$ and $d$ are chosen so that the binomial distribution matches the first two moments of GBM over each step:

- Mean: $\mathbb{E}^{\mathbb{Q}}[S_{t+\Delta t}/S_t] = pu + (1-p)d = e^{(r-q)\Delta t}$ ✓
- Variance: $\text{Var}[\ln(S_{t+\Delta t}/S_t)] = \sigma^2 \Delta t + O(\Delta t^2)$ ✓

**Backward induction:** Starting from the terminal payoff at expiry, work backward:

$$
V_{i,j} = e^{-r\Delta t}\left[p \cdot V_{i+1,j+1} + (1-p) \cdot V_{i+1,j}\right]
$$

For **American options**, at each node compare the continuation value with the immediate exercise value:

$$
V_{i,j} = \max\!\left(g(S_{i,j}),\; e^{-r\Delta t}[p \cdot V_{i+1,j+1} + (1-p) \cdot V_{i+1,j}]\right)
$$

**Convergence:** The CRR tree converges to the Black-Scholes price as $n \to \infty$, with rate $O(1/n)$. However, convergence oscillates between even and odd $n$ (because the strike alignment with the grid alternates). Odd/even averaging or the Leisen-Reimer parameterization smooths this.

The figure prices an at-the-money one-year call with `binomial_price` for every $n$ from 10 to 100. Odd and even trees land on opposite sides of the Black-Scholes price (left), and the envelope of the absolute error shrinks like $1/n$ (right, log-log). Averaging the two neighbouring trees cancels most of the oscillation, which is why "odd/even averaging" is the cheap fix.

```python exec="on" html="on" source="tabbed-right" title="crr_convergence_plot.py"
import numpy as np
from plotly.subplots import make_subplots
from _figures import ACCENT, BLUE, TEAL, cached, n, render


@cached
def crr_convergence(n_max):
    import jax.numpy as jnp

    from valax.instruments.options import EuropeanOption
    from valax.pricing.analytic.black_scholes import black_scholes_price
    from valax.pricing.lattice.binomial import BinomialConfig, binomial_price

    S, vol, r, q = jnp.array(100.0), jnp.array(0.2), jnp.array(0.05), jnp.array(0.0)
    option = EuropeanOption(strike=jnp.array(100.0), expiry=jnp.array(1.0), is_call=True)
    steps = list(range(10, n_max + 1))
    tree = jnp.array([binomial_price(option, S, vol, r, q, BinomialConfig(n_steps=k)) for k in steps])
    return dict(n=jnp.array(steps), error=tree - black_scholes_price(option, S, vol, r, q))


d = crr_convergence(n(100, 40))
steps, err = d["n"], d["error"]
odd, even = steps % 2 == 1, steps % 2 == 0
averaged = 0.5 * (err[1:] + err[:-1])                    # neighbouring trees averaged
# Self-checks: odd and even trees straddle the exact price; the error shrinks with n.
assert np.all(np.sign(err[odd]) != np.sign(err[even][: odd.sum()]))
assert np.abs(err[-2:]).max() < np.abs(err[:2]).max() / 3

fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.1,
                    subplot_titles=["signed error", "absolute error (log-log)"])
fig.add_scatter(x=steps[odd], y=err[odd], mode="markers", name="odd n", marker=dict(color=ACCENT), row=1, col=1)
fig.add_scatter(x=steps[even], y=err[even], mode="markers", name="even n", marker=dict(color=BLUE), row=1, col=1)
fig.add_scatter(x=steps[1:], y=averaged, name="odd/even average", line=dict(color=TEAL, width=2), row=1, col=1)
fig.add_scatter(x=steps, y=np.abs(err), mode="markers", name="|error|", marker=dict(color="white", size=4),
                showlegend=False, row=1, col=2)
c = np.abs(err[0]) * steps[0]
fig.add_scatter(x=steps, y=c / steps, name="C / n", line=dict(color="white", dash="dash", width=1), row=1, col=2)
fig.update_xaxes(title_text="tree steps n", row=1, col=1)
fig.update_xaxes(title_text="tree steps n", type="log", row=1, col=2)
fig.update_yaxes(title_text="tree − Black-Scholes", row=1, col=1)
fig.update_yaxes(type="log", row=1, col=2)
fig.update_layout(legend=dict(orientation="h", y=1.15))
print(render(fig, height=430))
```

**Connection to PDE:** The binomial tree is mathematically equivalent to an **explicit finite difference scheme** for the Black-Scholes PDE on a $(t, \ln S)$ grid. The CRR parameters correspond to specific grid spacings. This explains why trees and PDE methods give the same answer.

**Dimension.** A recombining tree on $d$ factors has $O(n^d)$ nodes per step, like a grid, so trees share the PDE's limit to low dimension.

Usage, the trees VALAX ships and when to choose one are in the [Binomial Trees guide](../guide/lattice.md).

**Short-rate trinomial trees:** the Hull-White trinomial tree (`valax/pricing/lattice/hull_white_tree.py`) and its general form for a time-dependent $\sigma(t)$, including how it differs from the classical Hull & White (1994) construction, are derived in [Time-Dependent Volatility §4.4](time-dependent-volatility.md#44-the-general-hull-white-trinomial-tree).
