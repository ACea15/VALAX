"""Derivative convergence study: is an autodiff Greek the derivative it claims?

Autodiff computes the exact derivative of the function as written. Whether that
is the Greek you want depends on the function: a grid that moves with the
input, a tree's moving nodes or a payoff kink under a pathwise second
derivative make the discrete price's derivative wrong — and a finite
difference shrunk until it converges sees the same wrong derivative. The test
that tells these apart (``docs/architecture/numerical-pitfalls.md`` entry 7):

1. shrink the finite-difference step until the estimate **plateaus** (before
   round-off takes over at tiny steps);
2. autodiff ≠ plateau → a derivative **bug** (a guard, a custom rule, a
   misplaced ``stop_gradient``);
3. autodiff = plateau, and it approaches the reference as the resolution is
   refined → **discretisation** error;
4. autodiff = plateau, and refinement does not move it towards the reference
   (or there is no plateau) → the discrete function is **non-smooth**: fix
   the function, not the derivative. A kink exactly at the point (a tree
   node on the strike) also lands here: autodiff returns one one-sided
   slope (or ``jnp.maximum``'s half-and-half at an exact tie) while the
   central bump averages them, so a first-order "bug" whose forward and
   backward sweeps plateau at different values is reclassified;
5. a bump that matches the reference only *outside* any plateau is an
   **average** over the defect, not a derivative.

:func:`derivative_study` runs that test. It is an eager diagnostic — it calls
your functions and inspects floats — not a traced computation, so jit the
functions you pass (it does so itself if you do not). It differentiates the
functions as given: holding the numerics fixed (a grid built once, a fixed MC
key) is the caller's job, so that every step of the sweep prices the same
discrete problem.
"""

from __future__ import annotations

import functools
from typing import Callable, Sequence

import equinox as eqx
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Float
from jax import Array

from valax.greeks.modes import SensitivityMode, gradient, hessian, resolve_mode


#: Default relative steps: half-decades from 1e-1 down to 1e-6.
DEFAULT_REL_STEPS = tuple(float(10.0 ** (-k / 2)) for k in range(2, 13))

#: Verdicts, in the order the rules are tried.
VERDICTS = ("ok", "raises", "non-smooth", "bug", "consistent", "discretisation")


class LevelStudy(eqx.Module):
    """Autodiff and the finite-difference sweep at one resolution.

    Attributes:
        ad: The autodiff derivative, or ``None`` if autodiff raised.
        ad_error: The exception autodiff raised (``"Type: message"``), or
            ``None``.
        fd: The finite-difference estimate at each relative step (``nan``
            where pricing failed).
        plateau: The plateau value (median of the longest run of agreeing
            steps), or ``None`` if the sweep has no plateau.
        plateau_steps: ``(first, last)`` indices into the steps of the
            plateau run, or ``None``.
    """

    ad: float | None = eqx.field(static=True)
    ad_error: str | None = eqx.field(static=True)
    fd: tuple[float, ...] = eqx.field(static=True)
    plateau: float | None = eqx.field(static=True)
    plateau_steps: tuple[int, int] | None = eqx.field(static=True)


class DerivativeStudy(eqx.Module):
    """The evidence and verdict of :func:`derivative_study`.

    Attributes:
        index: The differentiated input(s): ``(i,)`` or ``(i, j)``.
        reference: The exact derivative, or ``None``.
        rel_steps: The relative finite-difference steps, largest first.
        levels: One :class:`LevelStudy` per resolution, coarse to fine.
        verdict: One of :data:`VERDICTS` — ``"ok"`` (autodiff matches the
            reference), ``"raises"`` (autodiff could not run), ``"non-smooth"``
            (no plateau, or autodiff = plateau ≠ reference without improving
            under refinement), ``"bug"`` (autodiff ≠ plateau),
            ``"consistent"`` (no reference; autodiff = plateau),
            ``"discretisation"`` (autodiff = plateau ≠ reference, improving
            under refinement).
        reason: One line explaining the verdict with its numbers.
        average: Whether some finite difference matches the reference only
            outside the plateau — a bump that looks right by averaging over
            the defect.
        bump_ok: Whether the converged bump (the finest level's plateau)
            matches the reference — the finite-difference route's own
            verdict, independent of autodiff's; ``None`` without a
            reference or a plateau.
    """

    index: tuple[int, ...] = eqx.field(static=True)
    reference: float | None = eqx.field(static=True)
    rel_steps: tuple[float, ...] = eqx.field(static=True)
    levels: tuple[LevelStudy, ...] = eqx.field(static=True)
    verdict: str = eqx.field(static=True)
    reason: str = eqx.field(static=True)
    average: bool = eqx.field(static=True)
    bump_ok: bool | None = eqx.field(static=True)


def _derivative(
    mode: SensitivityMode,
    g: Callable[[Float[Array, " k"]], Float[Array, ""]],
    x: Float[Array, " k"],
    second: bool,
) -> float:
    """First or second derivative of ``g`` at ``x`` (entry ``[0, -1]``)."""
    if second:
        return float(hessian(mode, g, x)[0, -1])
    return float(gradient(mode, g, x)[0])


def _plateau(
    values: Sequence[float], rtol: float, atol: float
) -> tuple[float | None, tuple[int, int] | None]:
    """Longest run of >= 3 consecutive finite values agreeing step to step."""
    agree = [
        bool(np.isfinite(a) and np.isfinite(b)
             and abs(b - a) <= rtol * max(abs(a), abs(b)) + atol)
        for a, b in zip(values[:-1], values[1:])
    ]
    best: tuple[int, int] | None = None
    start = None
    for k, ok in enumerate(agree + [False]):
        if ok and start is None:
            start = k
        elif not ok and start is not None:
            if k - start >= 2 and (best is None or k - start > best[1] - best[0]):
                best = (start, k)          # values[start : k + 1]
            start = None
    if best is None:
        return None, None
    return float(np.median(values[best[0]:best[1] + 1])), best


def _close(a: float, b: float, rtol: float, atol: float) -> bool:
    return abs(a - b) <= rtol * max(abs(a), abs(b)) + atol


def derivative_study(
    levels: Callable | Sequence[Callable],
    x0: Float[Array, " n"],
    index: Sequence[int],
    *,
    reference: float | None = None,
    scale: float = 1.0,
    rel_steps: Sequence[float] = DEFAULT_REL_STEPS,
    abs_floor: float = 1e-3,
    ad_mode: SensitivityMode | None = None,
    plateau_rtol: float = 1e-3,
    agree_rtol: float = 1e-3,
    ref_rtol: float = 1e-2,
    bump_rtol: float | None = None,
    atol: float = 1e-8,
    refine_factor: float = 0.7,
) -> DerivativeStudy:
    r"""Autodiff vs a finite-difference convergence study, across resolutions.

    At every resolution the derivative ``∂f/∂x_i`` (``index=(i,)``) or
    ``∂²f/∂x_i∂x_j`` (``index=(i, j)``) is taken by autodiff and by central
    finite differences at each relative step :math:`r`, with step
    :math:`h_k = r \max(|x_k|, \text{abs\_floor})` on each bumped input — so
    spot and vol get comparable steps. The stencils are those of
    :class:`~valax.greeks.modes.FiniteDifference` (``rel_step=r``,
    ``abs_step=r·abs_floor``) and :func:`~valax.greeks.modes.hessian`,
    evaluated through one compiled ``vmap`` per function so the sweep
    compiles once. The sweep's plateau is the longest run of at least three
    consecutive steps agreeing within ``plateau_rtol``; the verdict applies
    the rules of the module docstring at the finest resolution, with
    refinement judged by the autodiff error against ``reference`` from the
    coarsest to the finest level.

    Each function receives the inputs as a **tuple of scalars** (index it as
    ``x[i]``), in which only the studied entries carry a derivative — so a
    pricer that cannot differentiate an input it is not asked about (e.g.
    diffrax and the expiry it integrates up to) still runs.

    Args:
        levels: A pure scalar function of the input tuple, or a sequence of
            them, coarse to fine (e.g. the same pricer on finer grids, more
            tree steps or more paths). Each is jitted once.
        x0: The point, a 1-D array of the inputs.
        index: ``(i,)`` for a first derivative, ``(i, j)`` for a second.
        reference: The exact derivative, if known (after ``scale``).
        scale: Multiplies every derivative before comparison (e.g. ``-1``
            to study theta as ``-∂V/∂T``).
        rel_steps: Relative steps, strictly decreasing, at least three.
        abs_floor: Floor on the magnitude a step is relative to, for inputs
            at or near zero.
        ad_mode: Mode for the autodiff side (``None``: ``Reverse()``; second
            order is then reverse over reverse, as in ``greeks()``).
        plateau_rtol: Step-to-step agreement that counts as a plateau.
        agree_rtol: Autodiff-to-plateau agreement (else ``"bug"``).
        ref_rtol: Agreement with ``reference`` that counts as ``"ok"``.
        bump_rtol: Agreement of the converged bump with ``reference`` for
            ``bump_ok`` (``None``: ``ref_rtol``). A bump carries truncation
            and round-off error that exact autodiff does not, so a tight
            ``ref_rtol`` usually wants a looser ``bump_rtol``.
        atol: Absolute tolerance added to every comparison (for
            derivatives at or near zero).
        refine_factor: The finest level's error must be at most this
            fraction of the coarsest level's for ``"discretisation"``.

    Returns:
        A :class:`DerivativeStudy`.

    Raises:
        ValueError: On an empty ``levels``, an ``index`` that is not one or
            two valid input positions, fewer than three or non-decreasing
            ``rel_steps``, or a non-positive tolerance.
    """
    fns = (levels,) if callable(levels) else tuple(levels)
    x0 = jnp.asarray(x0)
    if not jnp.issubdtype(x0.dtype, jnp.inexact):
        x0 = x0.astype(jnp.result_type(float))
    index = tuple(int(i) for i in index)
    steps = tuple(float(r) for r in rel_steps)
    _validate(fns, x0, index, steps,
              dict(abs_floor=abs_floor, plateau_rtol=plateau_rtol,
                   agree_rtol=agree_rtol, ref_rtol=ref_rtol, atol=atol,
                   refine_factor=refine_factor,
                   bump_rtol=ref_rtol if bump_rtol is None else bump_rtol))
    ad_mode = resolve_mode(ad_mode)
    idx = np.array(sorted(set(index)))
    second = len(index) == 2

    base = tuple(x0[i] for i in range(x0.size))
    x_sub = x0[idx]
    scheme = "second" if second else "central"

    studies = []
    for f in fns:
        def g(v: Float[Array, " k"], _f=jax.jit(f)) -> Float[Array, ""]:
            return _f(_assemble(base, idx, v))

        try:
            ad = scale * _derivative(ad_mode, g, x_sub, second)
            ad_error = None
        except Exception as err:  # noqa: BLE001 — recorded as evidence
            ad, ad_error = None, f"{type(err).__name__}: {err}"
        fd = _sweep(f, base, idx, steps, abs_floor, scale, scheme)
        plateau, run = _plateau(fd, plateau_rtol, atol)
        studies.append(LevelStudy(ad=ad, ad_error=ad_error, fd=tuple(fd),
                                  plateau=plateau, plateau_steps=run))

    verdict, reason = _verdict(studies, reference, agree_rtol, ref_rtol, atol,
                               refine_factor)
    finest = studies[-1]
    if verdict == "bug" and not second:
        kink = _one_sided_plateaus(fns[-1], base, idx, steps, abs_floor,
                                   scale, plateau_rtol, atol)
        if kink is not None and not _close(*kink, agree_rtol, atol):
            verdict, reason = "non-smooth", (
                f"kink at the point: one-sided derivatives {kink[0]:.6g} "
                f"(forward) and {kink[1]:.6g} (backward) differ; autodiff "
                f"{finest.ad:.6g} picks one side, the central bump "
                f"{finest.plateau:.6g} averages them"
            )
    bump_ok = None
    if reference is not None and finest.plateau is not None:
        bump_ok = _close(finest.plateau, reference,
                         ref_rtol if bump_rtol is None else bump_rtol, atol)
    average = False
    if reference is not None and verdict != "ok":
        inside = (set(range(finest.plateau_steps[0], finest.plateau_steps[1] + 1))
                  if finest.plateau_steps else set())
        average = any(
            k not in inside and np.isfinite(v) and _close(v, reference, ref_rtol, atol)
            for k, v in enumerate(finest.fd)
        )
    return DerivativeStudy(index=index, reference=reference, rel_steps=steps,
                           levels=tuple(studies), verdict=verdict, reason=reason,
                           average=average, bump_ok=bump_ok)


def _assemble(base: tuple, idx: np.ndarray, v: Float[Array, " k"]) -> tuple:
    """The input tuple with the studied entries replaced by ``v``.

    Only the studied entries are traced; the others stay concrete, so a
    pricer that cannot differentiate an input it is not asked about (diffrax
    and an expiry it integrates up to) is not handed a tangent for it.
    """
    args = list(base)
    for k, i in enumerate(idx):
        args[int(i)] = v[k]
    return tuple(args)


#: First-order stencil offsets, in units of the input's step — those of
#: ``FiniteDifference``.
_FIRST_ORDER = {
    "central": np.array([[1.0], [-1.0]]),
    "forward": np.array([[1.0]]),
    "backward": np.array([[-1.0]]),
}


def _offsets(scheme: str, k: int) -> np.ndarray:
    """Stencil offsets; second order as in ``valax.greeks.modes.hessian``."""
    if scheme != "second":
        return _FIRST_ORDER[scheme]
    if k == 1:
        return np.array([[1.0], [-1.0]])
    return np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])


def _combine(scheme: str, values: np.ndarray, base: float, h: np.ndarray) -> float:
    if scheme == "central":
        return (values[0] - values[1]) / (2.0 * h[0])
    if scheme == "forward":
        return (values[0] - base) / h[0]
    if scheme == "backward":
        return (base - values[0]) / h[0]
    if h.size == 1:
        return (values[0] - 2.0 * base + values[1]) / h[0] ** 2
    return (values[0] - values[1] - values[2] + values[3]) / (4.0 * h[0] * h[1])


@functools.lru_cache(maxsize=128)
def _evaluator(f: Callable, idx: tuple[int, ...]) -> Callable:
    """``(points, base) -> prices``, compiled once per function and inputs.

    The base point is an argument, not a constant, so one compilation
    serves every point, step and study of the same function.
    """
    def one(v: Float[Array, " k"], base: Float[Array, " n"]) -> Float[Array, ""]:
        return f(_assemble(tuple(base[i] for i in range(base.size)),
                           np.array(idx), v))

    return jax.jit(jax.vmap(one, in_axes=(0, None)))


def _sweep(
    f: Callable, base: tuple, idx: np.ndarray, steps: tuple[float, ...],
    abs_floor: float, scale: float, scheme: str,
) -> list[float]:
    """Finite differences at every relative step, one compiled evaluator.

    Every step's stencil has the same shape, so ``jit(vmap(f))`` compiles
    once per function and is reused across the sweep (a mode object per
    step would retrace the pricer at every step).
    """
    evaluate = _evaluator(f, tuple(int(i) for i in idx))
    base_array = jnp.stack(base)
    x = np.array([float(base[int(i)]) for i in idx])
    offsets = _offsets(scheme, x.size)
    try:
        f0 = (float(evaluate(jnp.asarray(x[None, :]), base_array)[0])
              if scheme != "central" else 0.0)
    except Exception:  # noqa: BLE001 — a failed price is a gap
        return [float("nan")] * len(steps)
    out = []
    for r in steps:
        h = r * np.maximum(np.abs(x), abs_floor)
        try:
            values = np.asarray(evaluate(jnp.asarray(x + offsets * h), base_array))
            out.append(scale * float(_combine(scheme, values, f0, h)))
        except Exception:  # noqa: BLE001 — a failed price is a gap
            out.append(float("nan"))
    return out


def _one_sided_plateaus(
    f: Callable, base: tuple, idx: np.ndarray, steps: tuple[float, ...],
    abs_floor: float, scale: float, rtol: float, atol: float,
) -> tuple[float, float] | None:
    """Plateaus of the forward and backward sweeps (first order), if both exist."""
    plateaus = []
    for scheme in ("forward", "backward"):
        plateau, _ = _plateau(_sweep(f, base, idx, steps, abs_floor, scale, scheme),
                              rtol, atol)
        if plateau is None:
            return None
        plateaus.append(plateau)
    return plateaus[0], plateaus[1]


def _validate(fns, x0, index, steps, tolerances) -> None:
    if not fns:
        raise ValueError("derivative_study needs at least one function.")
    if x0.ndim != 1:
        raise ValueError(f"x0 must be a 1-D array, got shape {x0.shape}.")
    if len(index) not in (1, 2) or any(not 0 <= i < x0.size for i in index):
        raise ValueError(
            f"index must be one or two positions in [0, {x0.size}), got {index}."
        )
    if len(steps) < 3 or any(r <= 0 for r in steps) or any(
        b >= a for a, b in zip(steps[:-1], steps[1:])
    ):
        raise ValueError(
            "rel_steps must be at least three positive, strictly decreasing "
            f"steps, got {steps}."
        )
    for name, value in tolerances.items():
        if not value > 0:
            raise ValueError(f"{name} must be > 0, got {value!r}.")


def _verdict(studies, reference, agree_rtol, ref_rtol, atol, refine_factor):
    """Apply the classification rules at the finest level."""
    finest = studies[-1]
    ad, plateau = finest.ad, finest.plateau
    if reference is not None and ad is not None and _close(ad, reference, ref_rtol, atol):
        return "ok", f"autodiff {ad:.6g} matches the reference {reference:.6g}"
    if ad is None:
        return "raises", f"autodiff raised: {finest.ad_error}"
    if plateau is None:
        return "non-smooth", (
            f"the finite difference has no plateau as the step shrinks "
            f"(autodiff {ad:.6g})"
        )
    if not _close(ad, plateau, agree_rtol, atol):
        return "bug", f"autodiff {ad:.6g} differs from the converged bump {plateau:.6g}"
    if reference is None:
        return "consistent", f"autodiff {ad:.6g} matches the converged bump {plateau:.6g}"
    errors = [abs(s.ad - reference) for s in studies if s.ad is not None]
    if len(errors) > 1 and errors[-1] <= refine_factor * errors[0]:
        return "discretisation", (
            f"autodiff = converged bump = {ad:.6g} ≠ reference {reference:.6g}; "
            f"error {errors[0]:.3g} → {errors[-1]:.3g} under refinement"
        )
    trend = (f"error {errors[0]:.3g} → {errors[-1]:.3g} under refinement"
             if len(errors) > 1 else "one resolution only")
    return "non-smooth", (
        f"autodiff = converged bump = {ad:.6g} ≠ reference {reference:.6g}; {trend}"
    )


def format_study(study: DerivativeStudy) -> str:
    """A plain-text table of a study's evidence, for logs and test failures.

    Args:
        study: A :class:`DerivativeStudy`.

    Returns:
        The table: verdict and reason, then per level the autodiff value,
        the plateau, and every step's finite difference (plateau run marked
        ``*``).
    """
    lines = [f"verdict: {study.verdict} — {study.reason}"
             + (" [a bump matches the reference outside the plateau]"
                if study.average else "")
             + ("" if study.bump_ok is None else
                f" [converged bump {'matches' if study.bump_ok else 'misses'} "
                "the reference]")]
    if study.reference is not None:
        lines.append(f"reference: {study.reference:.10g}")
    for n, level in enumerate(study.levels):
        ad = f"{level.ad:.10g}" if level.ad is not None else level.ad_error
        plateau = f"{level.plateau:.10g}" if level.plateau is not None else "none"
        lines.append(f"level {n}: autodiff {ad}; plateau {plateau}")
        run = level.plateau_steps
        for k, (r, v) in enumerate(zip(study.rel_steps, level.fd)):
            mark = "*" if run and run[0] <= k <= run[1] else " "
            lines.append(f"  {mark} r={r:.1e}  fd={v:.10g}")
    return "\n".join(lines)
