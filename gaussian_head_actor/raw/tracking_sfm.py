"""Compatibility delegate to `gaussian_capture.sfm`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.sfm")
_sys.modules[__name__] = _core
