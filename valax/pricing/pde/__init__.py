"""Finite difference PDE solvers."""

from valax.pricing.pde.solvers import pde_price
from valax.pricing.pde.config import (
    PDEConfig,
    PDEConfig2D,
    PDEDynamicConfig,
    Scheme,
    Exercise,
)
from valax.pricing.pde.dispatch import (
    PDEResult,
    pde_dynamic_config,
    pde_price_dispatch,
    register,
    register_grid,
    registered_recipes,
)

# Imports for side effects: populate the dispatcher registry.
from valax.pricing.pde import recipes  # noqa: F401,E402
from valax.pricing.pde import hull_white  # noqa: F401,E402
from valax.pricing.pde import g2pp  # noqa: F401,E402
from valax.pricing.pde import cheyette  # noqa: F401,E402
