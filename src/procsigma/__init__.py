"""Procsigma: an open, differentiable process simulator.

Every number carries its uncertainty and where it came from.
"""

import jax

# Thermodynamics needs double precision; JAX defaults to float32.
jax.config.update("jax_enable_x64", True)

from procsigma.value import Source, Value

__all__ = ["Source", "Value"]
__version__ = "0.0.1"
