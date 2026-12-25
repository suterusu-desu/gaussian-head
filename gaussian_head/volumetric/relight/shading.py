"""Compatibility delegate to `gaussian_capture.relight.shading`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.relight.shading")
_sys.modules[__name__] = _core
