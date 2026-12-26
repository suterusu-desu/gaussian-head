"""Compatibility shim aliasing legacy `gaussian_head` imports to `gaussian_head_actor`."""

from __future__ import annotations

import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys
import types


class _AliasModule(types.ModuleType):
    """Lightweight alias module forwarding attribute lookup/mutation without mutating target.__spec__."""

    def __init__(self, name: str, target: types.ModuleType):
        super().__init__(name)
        object.__setattr__(self, "_alias_target", target)
        if hasattr(target, "__path__"):
            object.__setattr__(self, "__path__", target.__path__)
        if hasattr(target, "__all__"):
            object.__setattr__(self, "__all__", target.__all__)
        object.__setattr__(self, "__doc__", target.__doc__)
        object.__setattr__(self, "__file__", getattr(target, "__file__", None))

    def __getattr__(self, name: str):
        return getattr(object.__getattribute__(self, "_alias_target"), name)

    def __setattr__(self, name: str, value):
        if name.startswith("__") and name.endswith("__"):
            super().__setattr__(name, value)
        else:
            setattr(object.__getattribute__(self, "_alias_target"), name, value)

    def __delattr__(self, name: str):
        if name.startswith("__") and name.endswith("__"):
            super().__delattr__(name)
        else:
            delattr(object.__getattribute__(self, "_alias_target"), name)

    def __dir__(self):
        return sorted(
            set(super().__dir__())
            | set(dir(object.__getattribute__(self, "_alias_target")))
        )


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    PREFIX = "gaussian_head."

    def find_spec(self, fullname, path, target=None):
        if not fullname.startswith(self.PREFIX):
            return None
        target_name = "gaussian_head_actor." + fullname[len(self.PREFIX) :]
        spec = importlib.util.find_spec(target_name)
        if spec is None:
            return None
        return importlib.machinery.ModuleSpec(
            fullname,
            self,
            is_package=spec.submodule_search_locations is not None,
        )

    def create_module(self, spec):
        target_name = "gaussian_head_actor." + spec.name[len(self.PREFIX) :]
        target_mod = importlib.import_module(target_name)
        return _AliasModule(spec.name, target_mod)

    def exec_module(self, module):
        return None


if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
    sys.meta_path.insert(0, _AliasFinder())

import gaussian_head_actor as _target

__all__: list[str] = list(getattr(_target, "__all__", ()))


def __getattr__(name: str):
    if hasattr(_target, name):
        return getattr(_target, name)
    target_mod = importlib.import_module(f"gaussian_head_actor.{name}")
    alias = _AliasModule(f"gaussian_head.{name}", target_mod)
    sys.modules[f"gaussian_head.{name}"] = alias
    return alias
