"""Compatibility delegate to `gaussian_capture.losses`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.losses")
_sys.modules[__name__] = _core
