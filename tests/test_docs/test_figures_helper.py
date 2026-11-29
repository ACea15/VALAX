"""The docs figure helper (``docs/_figures``): cache keying and round-trip."""

import sys
from pathlib import Path

import jax.numpy as jnp
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "docs"))
import _figures  # noqa: E402


def _square(x):
    return {"y": jnp.asarray(x) ** 2, "label": "sq"}


def _cube(x):
    return {"y": jnp.asarray(x) ** 3, "label": "cube"}


def test_key_depends_on_code_and_arguments():
    k = _figures.cache_key(_square, (2.0,), {})
    assert k == _figures.cache_key(_square, (2.0,), {})
    assert k != _figures.cache_key(_square, (3.0,), {})
    assert k != _figures.cache_key(_cube, (2.0,), {})


def test_round_trip_returns_numpy_and_reuses_disk(tmp_path, monkeypatch):
    monkeypatch.setenv("VALAX_DOCS_CACHE", str(tmp_path))
    calls = []

    @_figures.cached
    def compute(x):
        calls.append(x)
        return {"y": jnp.arange(3.0) * x, "pair": (jnp.ones(2), 1)}

    first = compute(2.0)
    second = compute(2.0)
    assert calls == [2.0]
    assert isinstance(first["y"], np.ndarray)
    np.testing.assert_array_equal(first["y"], second["y"])
    assert len(list(tmp_path.glob("compute-*.pkl"))) == 1


def test_cache_can_be_disabled(monkeypatch):
    monkeypatch.setenv("VALAX_DOCS_CACHE", "0")
    calls = []

    @_figures.cached
    def compute():
        calls.append(1)
        return jnp.zeros(1)

    compute()
    compute()
    assert calls == [1, 1]


def test_render_returns_fragment_without_plotlyjs():
    import plotly.graph_objects as go

    html = _figures.render(go.Figure(go.Scatter(x=[0, 1], y=[0, 1])))
    assert "plotly-graph-div" in html
    assert "cdn.plot.ly" not in html


@pytest.mark.parametrize("fast, expected", [(False, 10), (True, 2)])
def test_n_switch(monkeypatch, fast, expected):
    monkeypatch.setattr(_figures, "FAST", fast)
    assert _figures.n(10, 2) == expected
