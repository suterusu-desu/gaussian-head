"""Compatibility delegate to `gaussian_capture.dense_bundle`."""

import importlib as _importlib
import sys as _sys

_core = _importlib.import_module("gaussian_capture.dense_bundle")
_sys.modules[__name__] = _core
