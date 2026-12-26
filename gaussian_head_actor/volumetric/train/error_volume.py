"""Compatibility delegate to `gaussian_capture.error_volume`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.error_volume")
_sys.modules[__name__] = _core
