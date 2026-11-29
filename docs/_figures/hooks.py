"""MkDocs hooks for the build-time figures (see ``docs/_figures/__init__.py``).

* Puts ``docs/`` on ``sys.path`` so figure blocks can ``import _figures``.
* Injects ``plotly.js`` into ``<head>`` once, only on pages that contain a
  Plotly figure, so each figure's HTML fragment stays small.
"""

from __future__ import annotations

import sys
from pathlib import Path

import plotly.offline

_DOCS_DIR = str(Path(__file__).resolve().parents[1])
_PLOTLY_TAG = (
    f'<script src="https://cdn.plot.ly/plotly-{plotly.offline.get_plotlyjs_version()}'
    '.min.js" charset="utf-8"></script>'
)


def on_config(config, **kwargs):
    if _DOCS_DIR not in sys.path:
        sys.path.insert(0, _DOCS_DIR)
    return config


def on_post_page(output, page, config, **kwargs):
    if "plotly-graph-div" in output and "cdn.plot.ly/plotly-" not in output:
        output = output.replace("</head>", f"{_PLOTLY_TAG}\n</head>", 1)
    return output
