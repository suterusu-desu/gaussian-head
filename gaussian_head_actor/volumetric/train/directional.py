"""Compatibility delegate to `gaussian_capture.directional`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.directional")
_sys.modules[__name__] = _core
