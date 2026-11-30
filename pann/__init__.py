"""PANN: a small, readable reproduction of Linden et al. (2023), isotropic case."""
import jax

jax.config.update("jax_enable_x64", True)   # double precision: the physics checks are exact to ~1e-16

from . import materials, models, train      # noqa: E402,F401

__all__ = ["materials", "models", "train"]
