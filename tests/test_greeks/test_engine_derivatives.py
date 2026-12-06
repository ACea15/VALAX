"""Autodiff Greeks through every engine, classified by ``derivative_study``.

A one-year European call (strike 100, vol 20%, rate 3%) is priced as a
function of ``x = (spot, vol, expiry)`` by four engines, and six Greeks —
delta, gamma, vega, vanna, volga, and theta as ``-∂V/∂T`` — are studied at
spots 70, 100 and 130 against the closed-form Black-Scholes Greeks.

The measured matrix is a checked-in artifact, ``tests/golden/
engine_derivatives.csv``, which ``docs/theory/greeks.md`` § 6.5 plots
without re-running anything. Each test re-measures one cell and compares it
with its row: verdict, ``bump_ok`` and ``average`` exactly, the autodiff
value and the plateau to ``rtol=1e-6``. A fix to an engine therefore fails
here until the artifact is regenerated, which updates the figure with it::

    REGEN_GOLDEN=1 pytest tests/test_greeks/test_engine_derivatives.py --runslow

(regeneration rewrites only the cells that ran). Every cell that is not
fully right — autodiff not ``ok``, or the converged bump not matching —
must name the roadmap item that owns it in ``OWNERS``, and a fixed cell must
drop its owner.

Per-engine settings and tolerances (``ref_rtol`` is the agreement with the
closed form that counts as ``ok``):

* closed form — one level; ``ref_rtol=1e-8`` (``bump_rtol=1e-4``: the
  bump's own truncation and round-off).
* PDE (``pde_price``, Crank-Nicolson) — 300×200 → 600×400; ``ref_rtol=1e-2``.
  Twice: with the grid each price builds for itself, and on the grid built
  at the base point and held fixed for every bump (``grid=``, what
  ``build_dynamic_config`` gives through ``price()``).
* CRR tree (``binomial_price``) — 400 → 800 steps; ``ref_rtol=1e-2``.
* Monte Carlo (``mc_price``, GBM through diffrax, fixed key) — 10k → 40k
  paths, 25 steps, decade bump steps; ``ref_rtol=5e-2`` (sampling error and
  Euler bias at 25 steps; the harness has no noise model).
"""

from __future__ import annotations

import csv
import functools
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import pytest
from jax.scipy.stats import norm

from valax.greeks import derivative_study, format_study
from valax.instruments.options import EuropeanOption
from valax.models import BlackScholesModel
from valax.pricing.analytic.black_scholes import black_scholes_price
from valax.pricing.lattice.binomial import BinomialConfig, binomial_price
from valax.pricing.mc.engine import MCConfig, mc_price
from valax.pricing.pde.config import PDEConfig
from valax.pricing.pde.grids import uniform_log_spot_grid
from valax.pricing.pde.solvers import pde_price

jax.config.update("jax_enable_x64", True)

STRIKE, VOL, EXPIRY, RATE = 100.0, 0.2, 1.0, 0.03
R, Q = jnp.asarray(RATE), jnp.asarray(0.0)
SPOTS = (70.0, 100.0, 130.0)

ARTIFACT = Path(__file__).resolve().parents[1] / "golden" / "engine_derivatives.csv"
FIELDS = ("engine", "greek", "spot", "verdict", "bump_ok", "average", "reference",
          "autodiff", "plateau", "autodiff_rel_error", "bump_rel_error", "owner",
          "reason")


def _option(expiry):
    return EuropeanOption(strike=jnp.asarray(STRIKE), expiry=expiry, is_call=True)


def _closed_form(x):
    return black_scholes_price(_option(x[2]), x[0], x[1], R, Q)


def _pde(config):
    return lambda x: pde_price(_option(x[2]), x[0], x[1], R, Q, config)


@functools.lru_cache(maxsize=None)
def _pde_frozen(spot: float) -> list:
    """The PDE at both resolutions, each on the grid ``pde_price`` builds at
    the base point (spot, VOL, EXPIRY), held fixed for every bump.

    Cached per spot so every Greek of a spot reuses the same compilations.
    """
    levels = []
    for config in (PDEConfig(n_spot=300, n_time=200), PDEConfig(n_spot=600, n_time=400)):
        grid = uniform_log_spot_grid(jnp.asarray(spot), jnp.asarray(VOL), jnp.asarray(EXPIRY),
                                     n=config.n_spot, half_width=config.spot_range)
        levels.append(lambda x, c=config, g=grid:
                      pde_price(_option(x[2]), x[0], x[1], R, Q, c, grid=g))
    return levels


def _tree(n_steps):
    return lambda x: binomial_price(_option(x[2]), x[0], x[1], R, Q,
                                    BinomialConfig(n_steps=n_steps))


def _mc(n_paths):
    return lambda x: mc_price(_option(x[2]), x[0],
                              BlackScholesModel(vol=x[1], rate=R, dividend=Q),
                              MCConfig(n_paths=n_paths, n_steps=25),
                              jax.random.PRNGKey(0))


#: Engine -> (levels coarse to fine, or a function of the spot returning them,
#: derivative_study keyword arguments). Built once so every study of an
#: engine reuses its compilations.
ENGINES = {
    "closed form": ([_closed_form], dict(ref_rtol=1e-8, bump_rtol=1e-4)),
    "PDE": ([_pde(PDEConfig(n_spot=300, n_time=200)),
             _pde(PDEConfig(n_spot=600, n_time=400))], dict(ref_rtol=1e-2)),
    "PDE, frozen grid": (_pde_frozen, dict(ref_rtol=1e-2)),
    "tree": ([_tree(400), _tree(800)], dict(ref_rtol=1e-2)),
    "MC": ([_mc(10_000), _mc(40_000)],
           dict(ref_rtol=5e-2, rel_steps=(1e-1, 1e-2, 1e-3, 1e-4, 1e-5))),
}

#: Greek -> (index into (spot, vol, expiry), scale).
GREEKS = {
    "delta": ((0,), 1.0),
    "gamma": ((0, 0), 1.0),
    "vega": ((1,), 1.0),
    "vanna": ((0, 1), 1.0),
    "volga": ((1, 1), 1.0),
    "theta": ((2,), -1.0),
}


def exact(spot: float) -> dict[str, float]:
    """Closed-form Black-Scholes Greeks (no dividend), written out."""
    s, v, t, r, k = spot, VOL, EXPIRY, RATE, STRIKE
    d1 = (jnp.log(s / k) + (r + v ** 2 / 2) * t) / (v * jnp.sqrt(t))
    d2 = d1 - v * jnp.sqrt(t)
    pdf = norm.pdf(d1)
    vega = s * pdf * jnp.sqrt(t)
    out = {
        "delta": norm.cdf(d1),
        "gamma": pdf / (s * v * jnp.sqrt(t)),
        "vega": vega,
        "vanna": -pdf * d2 / v,
        "volga": vega * d1 * d2 / v,
        "theta": -(s * pdf * v / (2 * jnp.sqrt(t))
                   + r * k * jnp.exp(-r * t) * norm.cdf(d2)),
    }
    return {name: float(value) for name, value in out.items()}


def study(engine: str, greek: str, spot: float):
    """The ``derivative_study`` of one cell."""
    levels, kwargs = ENGINES[engine]
    if callable(levels):
        levels = levels(spot)
    index, scale = GREEKS[greek]
    return derivative_study(levels, jnp.array([spot, VOL, EXPIRY]), index,
                            reference=exact(spot)[greek], scale=scale,
                            atol=1e-6, **kwargs)


# Owners: the roadmap item (docs/roadmap.md § 5.8) that fixes a defect, or
# why a cell is expected to stay as it is.
PDE_BUMP = ("by design: each bumped price builds its own grid — hold it fixed "
            "with build_dynamic_config (the sensitivity layer does)")
TREE = "§ 5.8 Tree Greeks"
MC_2ND = "§ 5.8 Monte Carlo second-order Greeks"
MC_THETA = "§ 5.8 Theta by autodiff on every engine"

#: Owner of every cell that is not fully right. PDE (grid per price):
#: autodiff is right everywhere (the grid builders detach what places the
#: grid) but a bumped price re-centres / re-sizes its grid, so the converged
#: bump is wrong for gamma, vanna and volga; the frozen-grid row shows both
#: routes right. Tree: nodes move with spot and vol, and at spot 100 a node
#: sits on the strike. MC: pathwise gamma of the kink is zero, reverse over
#: reverse cannot run through diffrax's while_loop, and the paths integrate
#: over [0, T] with a traced T.
OWNERS: dict[tuple[str, str, float], str] = {
    **{("PDE", "gamma", s): PDE_BUMP for s in SPOTS},
    ("PDE", "vanna", 70.0): PDE_BUMP,
    ("PDE", "vanna", 130.0): PDE_BUMP,
    ("PDE", "volga", 70.0): PDE_BUMP,
    ("PDE", "volga", 130.0): PDE_BUMP,
    **{("tree", g, 70.0): TREE for g in GREEKS},
    ("tree", "delta", 100.0): TREE,
    ("tree", "gamma", 100.0): TREE,
    ("tree", "gamma", 130.0): TREE,
    ("tree", "vanna", 130.0): TREE,
    ("tree", "volga", 130.0): TREE,
    **{("MC", g, s): MC_2ND for g in ("gamma", "vanna", "volga") for s in SPOTS},
    **{("MC", "theta", s): MC_THETA for s in SPOTS},
}

CELLS = [(e, g, s) for e in ENGINES for g in GREEKS for s in SPOTS]
#: Fast enough for every run (< ~15 s together); the rest is slow.
FAST = ("closed form", "tree")


# ── The artifact ─────────────────────────────────────────────────────


def _key(row: dict) -> tuple[str, str, float]:
    return row["engine"], row["greek"], float(row["spot"])


def load_artifact(path: Path = ARTIFACT) -> dict[tuple[str, str, float], dict]:
    """The checked-in matrix, keyed by ``(engine, greek, spot)``."""
    if not path.exists():
        return {}
    with path.open(newline="", encoding="utf-8") as fh:
        return {_key(row): row for row in csv.DictReader(fh)}


def _num(value: float | None) -> str:
    return "" if value is None or not math.isfinite(value) else repr(float(value))


def _rel(value: float | None, reference: float) -> float | None:
    if value is None or not math.isfinite(value):
        return None
    return abs(value - reference) / max(abs(reference), 1e-12)


def _row(engine: str, greek: str, spot: float, result) -> dict[str, str]:
    level = result.levels[-1]
    return {
        "engine": engine, "greek": greek, "spot": repr(spot),
        "verdict": result.verdict,
        "bump_ok": "" if result.bump_ok is None else str(result.bump_ok),
        "average": str(result.average),
        "reference": _num(result.reference),
        "autodiff": _num(level.ad),
        "plateau": _num(level.plateau),
        "autodiff_rel_error": _num(_rel(level.ad, result.reference)),
        "bump_rel_error": _num(_rel(level.plateau, result.reference)),
        "owner": OWNERS.get((engine, greek, spot), ""),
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


def _regen() -> bool:
    return os.environ.get("REGEN_GOLDEN", "").lower() in ("1", "true", "yes")


def _close(stored: str, measured: str) -> bool:
    if stored == "" or measured == "":
        return stored == measured
    a, b = float(stored), float(measured)
    return abs(a - b) <= 1e-6 * max(abs(a), abs(b)) + 1e-12


# ── Tests ────────────────────────────────────────────────────────────


def _param(cell):
    engine, greek, spot = cell
    slow = engine not in FAST and not (engine == "PDE" and spot == 70.0)
    marks = [pytest.mark.slow] if slow else []
    return pytest.param(*cell, marks=marks, id=f"{engine}-{greek}-{spot:g}")


@pytest.mark.parametrize("engine, greek, spot", [_param(c) for c in CELLS])
def test_engine_derivative(engine, greek, spot):
    result = study(engine, greek, spot)
    row = _row(engine, greek, spot, result)
    defect = result.verdict != "ok" or result.bump_ok is not True
    cell = f"{engine} {greek} at {spot:g}"
    assert defect == bool(row["owner"]), (
        f"{cell}: " + ("a defect with no roadmap owner — add it to OWNERS"
                       if defect else "fixed — remove it from OWNERS")
        + f".\n{format_study(result)}")
    if _regen():
        _write_row(row)
        return
    stored = load_artifact().get((engine, greek, spot))
    assert stored is not None, f"{cell} missing from {ARTIFACT.name}; regenerate."
    exact_fields = ("verdict", "bump_ok", "average", "owner")
    changed = [f for f in exact_fields if stored[f] != row[f]]
    changed += [f for f in ("autodiff", "plateau") if not _close(stored[f], row[f])]
    assert not changed, (
        f"{cell} changed ({', '.join(changed)}): stored "
        f"{ {f: stored[f] for f in changed} }, measured { {f: row[f] for f in changed} }. "
        f"If intended, regenerate with REGEN_GOLDEN=1 (docs § 6.5 reads the artifact)."
        f"\n{format_study(result)}")


def test_artifact_has_every_cell():
    """The figure reads the artifact: it must hold the whole matrix, nothing else."""
    rows = load_artifact()
    assert set(rows) == set(CELLS), (
        f"missing {sorted(set(CELLS) - set(rows))}, extra {sorted(set(rows) - set(CELLS))}")
    for cell, row in rows.items():
        assert row["owner"] == OWNERS.get(cell, ""), cell
