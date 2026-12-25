"""Compatibility delegate to `gaussian_capture.normal_axis`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.normal_axis")
_sys.modules[__name__] = _core
