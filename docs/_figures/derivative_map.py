"""Heatmap of a checked-in derivative-study matrix (Greeks § 6.5).

Reads a CSV written by a derivative-matrix test
(``tests/test_greeks/test_engine_derivatives.py``,
``tests/test_greeks/test_short_rate_derivatives.py``): one row per
engine × Greek × point, with autodiff's verdict and whether the converged
finite difference matches. Nothing is computed.
"""

from __future__ import annotations

import csv

from plotly.subplots import make_subplots

from _figures import REPO_ROOT, render

# Discrete colour per outcome: green right, amber converging, coral wrong, violet raises.
AUTODIFF = {"ok": (0, "ok"), "discretisation": (1, "disc."), "non-smooth": (2, "non-smooth"),
            "bug": (2, "bug"), "raises": (3, "raises"), "consistent": (1, "—")}
BUMP = {"True": (0, "ok"), "False": (2, "wrong"), "": (2, "no plateau")}
SCALE = [(0.0, "#2e7d4f"), (0.25, "#2e7d4f"), (0.25, "#ffb300"), (0.5, "#ffb300"),
         (0.5, "#ff7a6b"), (0.75, "#ff7a6b"), (0.75, "#9575cd"), (1.0, "#9575cd")]


def _fmt(value: str) -> str:
    return f"{float(value):.6g}" if value else "—"


def derivative_map(artifact: str, point: str, label, *, height: int = 620) -> str:
    """Render the two-panel verdict map of a derivative matrix.

    Args:
        artifact: CSV path relative to the repository root.
        point: The CSV column holding the evaluation point (``"spot"``,
            ``"strike"``).
        label: Maps a point value (a float) to its axis label.
        height: Figure height in pixels.

    Returns:
        The figure's HTML.
    """
    with open(REPO_ROOT / artifact, newline="") as fh:
        rows = list(csv.DictReader(fh))
    engines = list(dict.fromkeys(r["engine"] for r in rows))
    greeks = list(dict.fromkeys(r["greek"] for r in rows))
    points = list(dict.fromkeys(r[point] for r in rows))
    assert len(rows) == len(engines) * len(greeks) * len(points)
    cell = {(r["engine"], r["greek"], r[point]): r for r in rows}

    x = [[g for g in greeks for _ in points],
         [label(float(p)) for _ in greeks for p in points]]
    fig = make_subplots(rows=2, cols=1, vertical_spacing=0.2,
                        subplot_titles=["autodiff", "converged finite difference"])
    for row, (field, legend) in enumerate((("verdict", AUTODIFF), ("bump_ok", BUMP)), start=1):
        z, text, hover = [], [], []
        for e in engines:
            cells = [cell[e, g, p] for g in greeks for p in points]
            z.append([legend[c[field]][0] for c in cells])
            text.append([legend[c[field]][1] for c in cells])
            hover.append([
                f"{e} · {c['greek']} · {label(float(c[point]))}<br>"
                f"autodiff {_fmt(c['autodiff'])} · bump {_fmt(c['plateau'])} · "
                f"exact {_fmt(c['reference'])}<br>{c['reason']}"
                + (f"<br>owner: {c['owner']}" if c["owner"] else "")
                for c in cells])
        fig.add_heatmap(z=z, x=x, y=engines, text=text, texttemplate="%{text}",
                        customdata=hover, hovertemplate="%{customdata}<extra></extra>",
                        colorscale=SCALE, zmin=-0.5, zmax=3.5, showscale=False,
                        xgap=2, ygap=2, row=row, col=1)
        fig.update_yaxes(autorange="reversed", row=row, col=1)
    fig.update_layout(margin=dict(t=40, b=40))
    return render(fig, height=height)
