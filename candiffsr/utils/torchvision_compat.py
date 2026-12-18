"""Compatibility for BasicSR's import of torchvision's former tensor transforms."""

import sys
from importlib import import_module


def ensure_basic_sr_transforms() -> bool:
    """Return whether the legacy module name is backed by the public functional API."""
    legacy_name = "torchvision.transforms.functional_tensor"
    try:
        transforms = import_module(legacy_name)
    except ModuleNotFoundError as exc:
        if exc.name != legacy_name:
            raise
        transforms = import_module("torchvision.transforms.functional")
        sys.modules[legacy_name] = transforms
    return transforms.__name__ != legacy_name
