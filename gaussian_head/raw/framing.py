"""Compatibility delegate to `gaussian_capture.framing`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.framing")
_sys.modules[__name__] = _core
