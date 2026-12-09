"""Autodiff model Greeks of a Hull-White swaption through every engine.

The short-rate sibling of ``test_engine_derivatives.py``. A 2Y×5Y payer
swaption under Hull-White (a = 5%, σ = 1%, flat 3.5% curve) is priced as a
function of ``x = (σ, a)`` by three engines, and four model Greeks — vega
``∂V/∂σ``, volga ``∂²V/∂σ²``, ``∂V/∂a`` and the cross ``∂²V/∂σ∂a`` — are
studied at three strikes (ATM − 1%, ATM, ATM + 1%) against autodiff of the
Jamshidian closed form.

What it shows: the state grid of the short-rate PDEs is sized by σ and a
(``centred_state_grid``), and the trinomial tree's node spacing is
``σ√(3Δt)``. The PDE detaches its grid width from autodiff and can hold the
grid fixed (``dynamic_config``); the tree does neither.

The measured matrix is checked in as ``tests/golden/
short_rate_derivatives.csv`` and ``docs/theory/greeks.md`` § 6.5 plots it.
Regenerate after an intended change::

    REGEN_GOLDEN=1 pytest tests/test_greeks/test_short_rate_derivatives.py --runslow

Every cell that is not fully right (autodiff not ``ok``, or the converged
bump not matching) must name its owner in ``OWNERS``.

Engines and tolerances (``ref_rtol``, agreement with the closed form that
counts as ``ok``):

* closed form (``hw_swaption_price``) — ``ref_rtol=1e-8``, ``bump_rtol=1e-4``.
* PDE (``pde_price_dispatch``, Crank-Nicolson, smoothed payoff) — 200×100 →
  400×200; ``ref_rtol=1e-2``. Twice: the grid each price builds, and the
  grid built at the base point held fixed (``pde_dynamic_config``).
* trinomial tree (``swaption_tree_price``, smoothed payoff) — 100 → 200
  steps; ``ref_rtol=1e-2``.
"""

from __future__ import annotations

import csv
import functools
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest

from tests.test_greeks.test_engine_derivatives import _close, _num, _regen, _rel
from valax.curves.discount import DiscountCurve
from valax.greeks import derivative_study, format_study
from valax.instruments.rates import Swaption
from valax.models.hull_white import HullWhiteModel
from valax.pricing.analytic.hull_white_swaptions import hw_swaption_price
from valax.pricing.lattice.hull_white_tree import hw_tree_j_max, swaption_tree_price
from valax.pricing.pde import PDEConfig, pde_dynamic_config, pde_price_dispatch

jax.config.update("jax_enable_x64", True)

REF = 739252  # 2025-01-01
RATE, SIGMA, A = 0.035, 0.01, 0.05
EXPIRY = REF + 730
FIXED = jnp.array([EXPIRY + 365 * k for k in range(1, 6)], dtype=jnp.int32)


def _curve() -> DiscountCurve:
    days = jnp.arange(0, 31 * 365, 365, dtype=jnp.int32)
    return DiscountCurve(pillar_dates=REF + days,
                         discount_factors=jnp.exp(-RATE * days / 365.0),
                         reference_date=jnp.int32(REF), day_count="act_365")


CURVE = _curve()


def _atm() -> float:
    taus = jnp.diff(jnp.concatenate([jnp.array([EXPIRY]), FIXED])) / 365.0
    annuity = jnp.sum(taus * CURVE(FIXED))
    return float((CURVE(jnp.int32(EXPIRY)) - CURVE(FIXED[-1])) / annuity)


ATM = _atm()
#: Strike offsets from ATM (the ``strike`` column), in rate units.
OFFSETS = (-0.01, 0.0, 0.01)


def _swaption(offset: float) -> Swaption:
    return Swaption(expiry_date=jnp.int32(EXPIRY), fixed_dates=FIXED,
                    strike=jnp.asarray(ATM + offset), notional=jnp.asarray(1.0),
                    is_payer=True, day_count="act_365")


def _model(x) -> HullWhiteModel:
    return HullWhiteModel(mean_reversion=x[1], volatility=x[0], initial_curve=CURVE)


X0 = jnp.array([SIGMA, A])
PDE_LEVELS = (PDEConfig(n_spot=200, n_time=100), PDEConfig(n_spot=400, n_time=200))
TREE_STEPS = (100, 200)


def _closed_form(offset):
    sw = _swaption(offset)
    return [lambda x: hw_swaption_price(sw, _model(x))]


def _pde(offset):
    sw = _swaption(offset)
    return [lambda x, c=c: pde_price_dispatch(sw, _model(x), c).price for c in PDE_LEVELS]


def _pde_frozen(offset):
    sw = _swaption(offset)
    grids = [pde_dynamic_config(sw, _model(X0), c) for c in PDE_LEVELS]
    return [lambda x, c=c, g=g: pde_price_dispatch(sw, _model(x), c, g).price
            for c, g in zip(PDE_LEVELS, grids)]


def _tree(offset):
    sw = _swaption(offset)
    out = []
    for n in TREE_STEPS:
        j_max = hw_tree_j_max(A, 2.0 / n)   # static half-width at the base point
        out.append(lambda x, n=n, j=j_max: swaption_tree_price(
            sw, _model(x), n_steps=n, j_max=j))
    return out


ENGINES = {
    "closed form": (_closed_form, dict(ref_rtol=1e-8, bump_rtol=1e-4)),
    "PDE": (_pde, dict(ref_rtol=1e-2)),
    "PDE, frozen grid": (_pde_frozen, dict(ref_rtol=1e-2)),
    "tree": (_tree, dict(ref_rtol=1e-2)),
}

#: Greek -> index into (σ, a).
GREEKS = {"vega": (0,), "volga": (0, 0), "d/da": (1,), "cross": (0, 1)}


@functools.lru_cache(maxsize=None)
def exact(offset: float) -> dict[str, float]:
    """Model Greeks of the Jamshidian closed form, by autodiff (exact)."""
    f = _closed_form(offset)[0]
    g = jax.grad(f)(X0)
    h = jax.hessian(f)(X0)
    return {"vega": float(g[0]), "volga": float(h[0, 0]), "d/da": float(g[1]),
            "cross": float(h[0, 1])}


@functools.lru_cache(maxsize=None)
def _levels(engine: str, offset: float):
    return ENGINES[engine][0](offset)


def greek_scale(greek: str) -> float:
    """The Greek's magnitude over the strikes (volga is ≈ 0 at the money)."""
    return max(abs(exact(o)[greek]) for o in OFFSETS)


def study(engine: str, greek: str, offset: float):
    """The ``derivative_study`` of one cell.

    The absolute tolerance is a tenth of the engine's relative tolerance,
    times the Greek's scale over the strikes: volga crosses zero near the
    money (−0.18 there, ±97 a point away), where a purely relative test
    would judge an error of 3e-4 of the Greek's scale as 20%.
    """
    kwargs = ENGINES[engine][1]
    return derivative_study(list(_levels(engine, offset)), X0, GREEKS[greek],
                            reference=exact(offset)[greek],
                            atol=0.1 * kwargs["ref_rtol"] * greek_scale(greek),
                            **kwargs)


#: Owner of every cell that is not fully right. The tree's levels are spaced
#: ``σ√(3Δt)``, so they move with σ: first-order σ Greeks and every ``a``
#: Greek are right, but volga in the money is 3.7% low and does not converge
#: (autodiff = converged bump; error 4.31 → 3.60 from 100 to 200 steps).
HW_TREE = "§ 5.8 Hull-White tree: level spacing moves with σ"
OWNERS: dict[tuple[str, str, float], str] = {("tree", "volga", -0.01): HW_TREE}

CELLS = [(e, g, o) for e in ENGINES for g in GREEKS for o in OFFSETS]
FAST = ("closed form",)

ARTIFACT = Path(__file__).resolve().parents[1] / "golden" / "short_rate_derivatives.csv"
FIELDS = ("engine", "greek", "strike", "verdict", "bump_ok", "average", "reference",
          "autodiff", "plateau", "autodiff_rel_error", "bump_rel_error", "owner",
          "reason")


def _key(row: dict) -> tuple[str, str, float]:
    return row["engine"], row["greek"], float(row["strike"])


def load_artifact(path: Path = ARTIFACT) -> dict[tuple[str, str, float], dict]:
    """The checked-in matrix, keyed by ``(engine, greek, strike offset)``."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {_key(row): row for row in csv.DictReader(fh)}


def _row(engine: str, greek: str, offset: float, result) -> dict[str, str]:
    level = result.levels[-1]
    return {
        "engine": engine, "greek": greek, "strike": repr(offset),
        "verdict": result.verdict,
        "bump_ok": "" if result.bump_ok is None else str(result.bump_ok),
        "average": str(result.average),
        "reference": _num(result.reference),
        "autodiff": _num(level.ad),
        "plateau": _num(level.plateau),
        "autodiff_rel_error": _num(_rel(level.ad, result.reference)),
        "bump_rel_error": _num(_rel(level.plateau, result.reference)),
        "owner": OWNERS.get((engine, greek, offset), ""),
        "reason": result.reason,
    }


def _write_row(row: dict[str, str]) -> None:
    rows = load_artifact()
    rows[_key(row)] = row
    ARTIFACT.parent.mkdir(parents=True, exist_ok=True)
    with ARTIFACT.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        for cell in CELLS:
            if cell in rows:
                writer.writerow(rows[cell])


def _param(cell):
    engine, greek, offset = cell
    marks = [] if engine in FAST else [pytest.mark.slow]
    return pytest.param(*cell, marks=marks, id=f"{engine}-{greek}-{offset:+g}")


@pytest.mark.parametrize("engine, greek, offset", [_param(c) for c in CELLS])
def test_short_rate_derivative(engine, greek, offset):
    result = study(engine, greek, offset)
    row = _row(engine, greek, offset, result)
    defect = result.verdict != "ok" or result.bump_ok is not True
    cell = f"{engine} {greek} at ATM{offset:+g}"
    assert defect == bool(row["owner"]), (
        f"{cell}: " + ("a defect with no owner — add it to OWNERS"
                       if defect else "fixed — remove it from OWNERS")
        + f".\n{format_study(result)}")
    if _regen():
        _write_row(row)
        return
    stored = load_artifact().get((engine, greek, offset))
    assert stored is not None, f"{cell} missing from {ARTIFACT.name}; regenerate."
    changed = [f for f in ("verdict", "bump_ok", "average", "owner") if stored[f] != row[f]]
    changed += [f for f in ("autodiff", "plateau") if not _close(stored[f], row[f])]
    assert not changed, (
        f"{cell} changed ({', '.join(changed)}): stored "
        f"{ {f: stored[f] for f in changed} }, measured { {f: row[f] for f in changed} }. "
        f"If intended, regenerate with REGEN_GOLDEN=1.\n{format_study(result)}")


def test_artifact_has_every_cell():
    rows = load_artifact()
    assert set(rows) == set(CELLS), (
        f"missing {sorted(set(CELLS) - set(rows))}, extra {sorted(set(rows) - set(CELLS))}")
    for cell, row in rows.items():
        assert row["owner"] == OWNERS.get(cell, ""), cell
