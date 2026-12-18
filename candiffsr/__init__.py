"""CanDiffSR: Canonical Observation-Anchored One-Step Diffusion for Remote Sensing Image Super-Resolution."""

from typing import TYPE_CHECKING

from .config import CanDiffSRConfig

if TYPE_CHECKING:
    from .model import CanDiffSR

__all__ = ["CanDiffSR", "CanDiffSRConfig"]


def __getattr__(name: str):
    if name == "CanDiffSR":
        from .model import CanDiffSR

        return CanDiffSR
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
