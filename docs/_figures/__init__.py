"""Shared helpers for the build-time figures in the VALAX docs.

Figures are ``python exec="on" html="on"`` blocks run by ``markdown-exec`` on
every ``mkdocs build``. A block keeps the VALAX calls inline (its *Source* tab
is the lesson) and uses this package only for three things:

* :func:`cached` — memoise the expensive part of a block on disk, so
  ``mkdocs serve`` reloads do not recompute every calibration. The key is the
  compute function's bytecode and arguments, a fingerprint of the ``valax/``
  sources and :data:`FAST`; changing the block or the library recomputes,
  changing only the styling reuses the data. Everything the function reads must
  be inside it or passed as an argument — module-level variables of the block
  are not part of the key.
* :func:`render` — apply the ``"valax"`` Plotly template and return the figure
  as an HTML fragment for the block to ``print``. ``plotly.js`` itself is injected once per page by
  ``hooks.py``.
* :data:`FAST` / :func:`n` — ``VALAX_DOCS_FAST=1`` shrinks path counts and grids
  for a quick local preview, as ``VALAX_EXAMPLES_FAST`` does for the examples.

Environment:
    VALAX_DOCS_FAST: ``"1"`` for small problem sizes.
    VALAX_DOCS_CACHE: cache directory, or ``"0"`` to disable caching.
        Default: ``.cache/docs-figures`` at the repository root.
"""

from __future__ import annotations

import functools
import hashlib
import os
import pickle
import types
from pathlib import Path
from typing import Any, Callable

import numpy as np
import plotly.graph_objects as go
import plotly.io as pio

REPO_ROOT = Path(__file__).resolve().parents[2]
FAST = os.environ.get("VALAX_DOCS_FAST", "0") == "1"

#: Series colours, in order. Amber is the site accent; the rest are chosen to
#: stay distinct on the dark (slate) background.
COLORS = ("#ffb300", "#7fb0ff", "#4dd0c4", "#ff7a6b", "#b39ddb", "#9ccc65")
ACCENT, BLUE, TEAL, CORAL, VIOLET, GREEN = COLORS
GRID = "rgba(255, 255, 255, 0.08)"

pio.templates["valax"] = go.layout.Template(
    layout=go.Layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(255,255,255,0.02)",
        font=dict(family="Roboto, -apple-system, sans-serif", size=13,
                  color="#d5d8e0"),
        colorway=list(COLORS),
        margin=dict(l=60, r=20, t=40, b=50),
        hoverlabel=dict(font=dict(family="Roboto Mono, monospace")),
        legend=dict(bgcolor="rgba(0,0,0,0)"),
        xaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        yaxis=dict(gridcolor=GRID, zerolinecolor=GRID),
        scene=dict(
            xaxis=dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)"),
            yaxis=dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)"),
            zaxis=dict(gridcolor=GRID, backgroundcolor="rgba(0,0,0,0)"),
        ),
    ),
)
pio.templates["valax"].layout.update(pio.templates["plotly_dark"].layout,
                                     overwrite=False)


def n(full: int, fast: int) -> int:
    """Problem size: ``full`` normally, ``fast`` under ``VALAX_DOCS_FAST=1``."""
    return fast if FAST else full


def render(fig: go.Figure, *, height: int = 460) -> str:
    """Style ``fig`` with the ``"valax"`` template and return it as HTML.

    The block must ``print`` the result: ``markdown-exec`` captures output by
    replacing ``print`` in the block's own namespace, so a ``print`` inside
    this module would bypass the page.

    Args:
        fig: The figure.
        height: Height in pixels; the width follows the content column.

    Returns:
        An HTML fragment (``plotly.js`` is injected per page by ``hooks.py``).
    """
    fig.update_layout(template="valax", height=height, autosize=True)
    return fig.to_html(
        full_html=False,
        include_plotlyjs=False,
        default_width="100%",
        config={"displaylogo": False, "responsive": True},
    )


# ── Disk cache ─────────────────────────────────────────────────────────────


def _code_digest(code: types.CodeType, h: Any) -> None:
    h.update(code.co_code)
    h.update(repr(code.co_names).encode())
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            _code_digest(const, h)
        else:
            h.update(repr(const).encode())


def _valax_fingerprint() -> str:
    """Hash of every ``valax/**/*.py`` path, size and mtime (cheap to stat)."""
    h = hashlib.sha256()
    for path in sorted((REPO_ROOT / "valax").rglob("*.py")):
        st = path.stat()
        h.update(f"{path.relative_to(REPO_ROOT)}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def _cache_dir() -> Path | None:
    setting = os.environ.get("VALAX_DOCS_CACHE", "")
    if setting == "0":
        return None
    return Path(setting) if setting else REPO_ROOT / ".cache" / "docs-figures"


def _to_numpy(tree: Any) -> Any:
    """Convert array leaves (JAX or NumPy) to NumPy so the result pickles."""
    if isinstance(tree, dict):
        return {k: _to_numpy(v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        return type(tree)(_to_numpy(v) for v in tree)
    if hasattr(tree, "shape") and hasattr(tree, "dtype"):
        return np.asarray(tree)
    return tree


#: ``valax/`` as it was when this process first imported the figure helpers
#: (which is when it imported ``valax``). Python never re-imports a module, so
#: a long-running ``mkdocs serve`` keeps computing with this code even after
#: the files change — while the cache key fingerprints the files on disk.
_IMPORTED_FINGERPRINT = _valax_fingerprint()


class StaleValaxError(RuntimeError):
    """``valax/`` changed on disk since this docs process imported it."""


def _check_not_stale() -> None:
    """Refuse to compute with a ``valax`` older than the files on disk.

    Computing would mix old code with a cache key for the new files: the
    figure would be wrong, and the cache would hand the wrong result to every
    later build too.

    Raises:
        StaleValaxError: If any ``valax/**/*.py`` changed since import.
    """
    if _valax_fingerprint() != _IMPORTED_FINGERPRINT:
        raise StaleValaxError(
            "valax/ changed on disk since this docs process imported it; the "
            "figure would be computed with the old code. Restart `mkdocs serve` "
            "(live reload does not re-import Python modules)."
        )


def cache_key(fn: Callable[..., Any], args: tuple, kwargs: dict) -> str:
    """The disk-cache key of ``fn(*args, **kwargs)``."""
    h = hashlib.sha256()
    h.update(fn.__name__.encode())
    _code_digest(fn.__code__, h)
    h.update(repr((args, sorted(kwargs.items()))).encode())
    h.update(_valax_fingerprint().encode())
    h.update(b"fast" if FAST else b"full")
    return h.hexdigest()[:32]


def cached(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Memoise a figure's compute function on disk.

    The function must return a (nested) dict / list / tuple of arrays and
    Python scalars; array leaves come back as NumPy arrays.

    Args:
        fn: The compute function.

    Returns:
        The memoised function.
    """

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        _check_not_stale()
        directory = _cache_dir()
        if directory is None:
            return _to_numpy(fn(*args, **kwargs))
        path = directory / f"{fn.__name__}-{cache_key(fn, args, kwargs)}.pkl"
        if path.exists():
            with path.open("rb") as f:
                return pickle.load(f)
        result = _to_numpy(fn(*args, **kwargs))
        directory.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        with tmp.open("wb") as f:
            pickle.dump(result, f)
        tmp.replace(path)
        return result

    return wrapper


__all__ = [
    "ACCENT", "BLUE", "COLORS", "CORAL", "FAST", "GREEN", "TEAL", "VIOLET",
    "cache_key", "cached", "n", "render",
]
