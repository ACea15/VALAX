# Numerical Methods

VALAX prices through four numerical methods. Each has its own guide covering the
engine mechanics, the recipes it supports and the vanilla contract for that engine.

| Method | Guide | Covers |
|---|---|---|
| Analytical | [Analytical Pricing](../analytical.md) | Closed-form engines: Black-Scholes-Merton, Black-76, Bachelier, SABR, Garman-Kohlhagen. |
| Monte Carlo | [Monte Carlo](../monte-carlo.md) | Path generators, payoff functions and the `(instrument, model)` dispatcher. |
| PDE | [PDE Solvers](../pde.md) | Finite-difference solvers: Crank-Nicolson in 1-D, ADI in 2-D. |
| Lattice | [Binomial Trees](../lattice.md) | CRR binomial tree and Hull-White trinomial tree. |

## Choosing an engine

All four compute the same risk-neutral expectation, so the choice is about cost,
accuracy and the payoff's features rather than the answer:

| | Analytical | PDE | Lattice | Monte Carlo |
|---|---|---|---|---|
| **State dimension** | n/a | 1–2 (3 at most) | 1 in VALAX | any |
| **Error** | exact | $O(\Delta t^2 + \Delta x^2)$ (Crank–Nicolson) | $O(1/n)$, oscillating | $O(1/\sqrt{N})$, dimension-free |
| **Early exercise** | — | penalty / projection | natural (backward induction) | regression (LSM) |
| **Barriers, digitals** | digitals only | absorbing boundary + Rannacher | — | smoothed payoffs |
| **Path dependence** | variance swap only (constant-vol fair strike) | only with extra state | — | natural |
| **Typical role** | vanillas, and the oracle for the others | low-dimensional exotics, accurate Greeks | light American vanillas, cross-check | high-dimensional and path-dependent |

Each guide's own "when to use" section has the details
([PDE](../pde.md#6-when-to-use-pde), [Lattice](../lattice.md#when-to-use-a-tree)).
The derivations behind the table (convergence orders, stability, why each method
is limited in dimension) are on
[Underlying Numerical Engines](../../theory/pricing-methods.md).

**Which instruments each method covers** is stated once, in the solver columns of the
[coverage matrix](../../applications/instrument-pricing.md#coverage-matrix). The
guides above deliberately do not repeat that status. For how the kernels are routed
through `price()` see the [unified pricing tutorial](../tutorial-unified-pricing.md).

Each instrument's payoff maths lives on its asset-class guide; see
[Asset Classes](../asset-classes/index.md).
