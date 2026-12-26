"""Compatibility delegate to `gaussian_capture.backing`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.backing")
_sys.modules[__name__] = _core
