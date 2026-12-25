"""Bridge to optional `gaussian-hair` strand binding, clearance, and Blender curve helpers."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys


def _ensure_hair():
    if importlib.util.find_spec("gaussian_hair") is not None:
        return
    for env_var in ("GAUSSIAN_HAIR_PACKAGE", "CURVILINEAR_GROOM_PACKAGE"):
        directory = os.getenv(env_var)
        if directory:
            pkg_root = Path(directory)
            parent = str(pkg_root.parent)
            if parent not in sys.path:
                sys.path.insert(0, parent)
            if importlib.util.find_spec("gaussian_hair") is not None:
                return
    raise ImportError(
        "Install `gaussian-hair` (e.g. `pip install -e ../gaussian-hair`) "
        "or set GAUSSIAN_HAIR_PACKAGE to use strand binding/clearance helpers."
    )


def forward_hair_env(env: dict[str, str]) -> None:
    """Propagate `gaussian_hair` location into isolated Blender child environments."""
    spec = importlib.util.find_spec("gaussian_hair")
    if spec and spec.origin:
        env["GAUSSIAN_HAIR_PACKAGE"] = str(Path(spec.origin).parent)


def _load(submod: str):
    _ensure_hair()
    return importlib.import_module(f"gaussian_hair.{submod}")


def __getattr__(name: str):
    if name in ("Surface", "frame", "transport"):
        return getattr(_load("strand_binding"), name)
    if name in ("Probe", "check"):
        return getattr(_load("strand_clearance"), name)
    if name in ("add_curves", "dark_wave_material"):
        return getattr(_load("hair_blender"), name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
