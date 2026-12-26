"""Single-shot buffer liveness pass for CUDA Graph playback capture.

Records every functional index_copy and all subsequent reads from radiance output
storages; dead sources are reused in-place inside the captured CUDA graph with
bit-exact floating-point identity against eager execution.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch.utils._python_dispatch import TorchDispatchMode

_OP = torch.ops.aten.index_copy.default
_UPDATE = torch.ops.aten.index_copy_.default


def _leaves(tree):
    if isinstance(tree, torch.Tensor):
        yield tree
    elif isinstance(tree, (tuple, list)):
        for part in tree:
            yield from _leaves(part)
    elif isinstance(tree, dict):
        for part in tree.values():
            yield from _leaves(part)


def _storage(t: torch.Tensor) -> int:
    return t.untyped_storage().data_ptr()


@dataclass
class Edit:
    source: int
    order: int
    index: torch.Tensor
    shape: tuple[int, ...]
    keep: bool = False


class Audit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.array: dict[int, torch.Tensor] = {}
        self.last: dict[int, int] = {}
        self.sequence: list[Edit] = []
        self.order = 0
        self.armed = False

    def own(self, items) -> None:
        if self.armed:
            raise RuntimeError("Unexpected second radiance evaluation")
        self.armed = True
        for t in items:
            key = _storage(t)
            if key in self.array or t.requires_grad or not t.is_cuda:
                raise ValueError("Only local output tensors")
            self.array[key] = t

    def use(self, args) -> None:
        for a in _leaves(args):
            if a.is_cuda:
                p = _storage(a)
                if p in self.array:
                    self.last[p] = self.order

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        if not self.armed:
            return fn(*args, **(kwargs or {}))
        self.order += 1
        self.use(args)
        if kwargs:
            self.use(kwargs)
        out = fn(*args, **(kwargs or {}))
        if fn is _OP and len(args) == 4 and not kwargs:
            t, dim, k, x = args
            p = _storage(t)
            if dim == 0 and p in self.array and _storage(x) != p and _storage(k) != p:
                q = _storage(out)
                assert q not in self.array and t.shape == out.shape
                self.array[q] = out
                self.sequence.append(Edit(p, self.order, k, tuple(t.shape)))
        return out

    def finish(self, output):
        self.order += 1
        self.use(output)
        decisions = []
        copied = 0
        seen: dict[tuple[int, int], bool] = {}
        for a in self.sequence:
            t = self.array[a.source]
            k = a.index
            key = (k.data_ptr(), k.numel())
            if key not in seen:
                if k.numel():
                    lo, hi = torch.aminmax(k)
                    seen[key] = int(lo) >= 0 and int(hi) < t.shape[0] and len(k.unique()) == len(k)
                else:
                    seen[key] = False
            ok = (
                self.last[a.source] == a.order
                and tuple(t.shape) == a.shape
                and seen[key]
                and t.is_contiguous()
                and t.storage_offset() == 0
                and k.ndim == 1
                and k.is_contiguous()
            )
            decisions.append((ok, key, a.shape))
            if ok:
                copied += t.numel() * t.element_size()
        self.array.clear()
        self.sequence.clear()
        return decisions, copied


class Reuse(TorchDispatchMode):
    def __init__(self, decisions):
        super().__init__()
        self.held: dict[int, torch.Tensor] = {}
        self.armed = False
        self.pos = 0
        self.used = 0
        self.decisions = decisions

    def own(self, items) -> None:
        self.armed = True
        for t in items:
            self.held[_storage(t)] = t

    def __torch_dispatch__(self, fn, types, args=(), kwargs=None):
        if self.armed and fn is _OP and len(args) == 4 and not kwargs:
            t, dim, index, x = args
            ptr = _storage(t)
            if dim == 0 and ptr in self.held and _storage(x) != ptr and _storage(index) != ptr:
                allow, key, shape = self.decisions[self.pos]
                self.pos += 1
                if shape != tuple(t.shape):
                    raise RuntimeError("Unexpected edit order")
                if (
                    allow
                    and (index.data_ptr(), index.numel()) == key
                    and t.is_contiguous()
                    and t.storage_offset() == 0
                    and index.ndim == 1
                    and index.is_contiguous()
                ):
                    self.used += 1
                    return _UPDATE(*args)
                out = fn(*args)
                self.held[_storage(out)] = out
                return out
        return fn(*args, **(kwargs or {}))


@contextmanager
def _scope(stage, mode):
    if torch.is_grad_enabled() or not hasattr(stage.A, "deploy"):
        raise RuntimeError("Live playback only")
    radiance = stage.A.radiance

    def publish(*args, **kwargs):
        output = radiance(*args, **kwargs)
        mode.own(output)
        return output

    stage.A.radiance = publish
    try:
        with mode:
            yield
    finally:
        stage.A.radiance = radiance


def capture_plan(stage, evaluate) -> Reuse:
    check = Audit()
    with _scope(stage, check):
        out = evaluate()
    steps, n = check.finish(out)
    if not steps:
        raise RuntimeError("No editable outputs")
    return Reuse(steps)


def capture(stage, evaluate, plan: Reuse):
    with _scope(stage, plan):
        out = evaluate()
    if plan.pos != len(plan.decisions):
        raise RuntimeError("Changed number of field updates")
    plan.held.clear()
    return out
