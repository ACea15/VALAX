"""``derivative_study``: each verdict on a function built to earn it.

The classification is that of Numerical Pitfalls entry 7: shrink the bump
until it plateaus, compare autodiff with the plateau, and refine the
resolution. Each synthetic function below has a known answer.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from valax.greeks import Forward, derivative_study, format_study

jax.config.update("jax_enable_x64", True)

X0 = jnp.array([1.0, 0.5])


def _smooth(x):
    return jnp.sin(x[0]) * x[1] ** 2


def test_smooth_function_is_ok_first_and_second_order():
    first = derivative_study(_smooth, X0, (0,), reference=float(jnp.cos(1.0) * 0.25))
    assert first.verdict == "ok", format_study(first)
    cross = derivative_study(_smooth, X0, (0, 1), reference=float(jnp.cos(1.0)))
    assert cross.verdict == "ok", format_study(cross)
    plateau = cross.levels[0].plateau
    assert plateau is not None and abs(plateau - float(jnp.cos(1.0))) < 1e-6


def test_no_reference_gives_consistent():
    study = derivative_study(_smooth, X0, (1, 1))
    assert study.verdict == "consistent", format_study(study)


@jax.custom_jvp
def _wrong_rule(x):
    return jnp.sin(x)


@_wrong_rule.defjvp
def _wrong_rule_jvp(primals, tangents):
    (x,), (t,) = primals, tangents
    return jnp.sin(x), 2.0 * jnp.cos(x) * t        # twice the true derivative


def test_wrong_custom_rule_is_a_bug():
    study = derivative_study(lambda x: _wrong_rule(x[0]), X0, (0,),
                             reference=float(jnp.cos(1.0)))
    assert study.verdict == "bug", format_study(study)
    assert abs(study.levels[0].plateau - float(jnp.cos(1.0))) < 1e-6


def test_error_shrinking_under_refinement_is_discretisation():
    levels = [lambda x, n=n: jnp.sin(x[0]) + x[0] ** 2 / n ** 2 for n in (4, 8)]
    study = derivative_study(levels, X0, (0,), reference=float(jnp.cos(1.0)))
    assert study.verdict == "discretisation", format_study(study)


def _moving_mesh(n):
    """A wiggle of amplitude 1/n² and period 1/n: its curvature stays O(1)."""
    return lambda x: jnp.sin(x[0]) + jnp.cos(2 * jnp.pi * n * x[0]) / n ** 2


def test_wiggle_that_refinement_does_not_fix_is_non_smooth_and_flags_average():
    study = derivative_study([_moving_mesh(10), _moving_mesh(20)], X0, (0, 0),
                             reference=float(-jnp.sin(1.0)))
    assert study.verdict == "non-smooth", format_study(study)
    # Autodiff and the converged bump agree on the wrong value ...
    level = study.levels[-1]
    assert abs(level.ad - level.plateau) < 1e-3 * abs(level.ad)
    # ... while a bump of one wiggle period (r = 0.1) hits the reference.
    assert study.average


def test_kink_at_the_point_is_non_smooth_not_a_bug():
    """A node just past the strike: autodiff takes one side, the bump averages."""
    node = lambda x: jnp.maximum(x[0] - (1.0 - 1e-13), 0.0)
    study = derivative_study(node, X0, (0,))
    assert study.verdict == "non-smooth", format_study(study)
    assert "kink at the point" in study.reason
    assert study.levels[0].ad == pytest.approx(1.0)
    assert study.levels[0].plateau == pytest.approx(0.5)


def test_bump_ok_reports_the_finite_difference_route():
    smooth = derivative_study(_smooth, X0, (0,), reference=float(jnp.cos(1.0) * 0.25))
    assert smooth.bump_ok is True
    mesh = derivative_study([_moving_mesh(10), _moving_mesh(20)], X0, (0, 0),
                            reference=float(-jnp.sin(1.0)))
    assert mesh.bump_ok is False
    assert derivative_study(_smooth, X0, (0,)).bump_ok is None


def test_no_plateau_is_non_smooth():
    jitter = lambda x: jnp.sin(x[0]) + 1e-2 * jnp.sin(1e4 * x[0] ** 2)
    study = derivative_study(jitter, X0, (0,))
    assert study.levels[0].plateau is None, format_study(study)
    assert study.verdict == "non-smooth"


@jax.custom_vjp
def _reverse_only(x):
    return jnp.sin(x)


_reverse_only.defvjp(lambda x: (jnp.sin(x), x), lambda x, g: (jnp.cos(x) * g,))


def test_autodiff_that_cannot_run_is_recorded():
    study = derivative_study(lambda x: _reverse_only(x[0]), X0, (0,),
                             reference=float(jnp.cos(1.0)), ad_mode=Forward())
    assert study.verdict == "raises", format_study(study)
    assert "custom_vjp" in study.levels[0].ad_error
    assert np.isfinite(study.levels[0].plateau)       # the bumps still ran


def test_scale_studies_theta_as_minus_dvdt():
    study = derivative_study(lambda x: x[0] ** 2, X0, (0,), scale=-1.0,
                             reference=-2.0)
    assert study.verdict == "ok"
    assert study.levels[0].ad == pytest.approx(-2.0)


def test_format_study_shows_the_evidence():
    text = format_study(derivative_study(_smooth, X0, (0,)))
    assert text.startswith("verdict: consistent") and "r=1.0e-01" in text and "*" in text


@pytest.mark.parametrize("kwargs, match", [
    (dict(index=()), "index"),
    (dict(index=(0, 1, 1)), "index"),
    (dict(index=(2,)), "index"),
    (dict(rel_steps=(1e-2, 1e-3)), "rel_steps"),
    (dict(rel_steps=(1e-3, 1e-2, 1e-4)), "rel_steps"),
    (dict(plateau_rtol=0.0), "plateau_rtol"),
])
def test_validation(kwargs, match):
    args = dict(index=(0,))
    args.update(kwargs)
    index = args.pop("index")
    with pytest.raises(ValueError, match=match):
        derivative_study(_smooth, X0, index, **args)


def test_needs_a_function():
    with pytest.raises(ValueError, match="at least one"):
        derivative_study([], X0, (0,))
