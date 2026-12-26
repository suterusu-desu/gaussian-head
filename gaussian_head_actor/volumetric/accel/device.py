"""Load a local, device-only CUDA translation unit into PyTorch's active CUDA context.

Compiles via NVRTC in-process with no subprocess, temporary build tree, cached binary,
or foreign allocator. Module lifetime is the CUDA process and CUDA graphs retain kernel nodes.
"""

from __future__ import annotations

import ctypes as C
from functools import lru_cache
import os
from pathlib import Path
import sys

import torch

_HERE = Path(__file__).resolve().parent
_P = C.c_void_p
_REF = C.byref
_SZ = C.c_size_t
_STR = C.c_char_p
_U = C.c_uint


def _bind_fn(lib, name: str, args: list):
    fn = getattr(lib, name)
    fn.argtypes = args
    fn.restype = C.c_int
    return fn


def _check_ok(status: int, what: str) -> None:
    if status:
        raise RuntimeError(f"{what} returned CUDA status {status}")


def _load_nvrtc():
    torch_lib = Path(torch.__file__).resolve().parent / "lib"
    if sys.platform == "win32":
        candidates: list[Path] = []
        if torch_lib.is_dir():
            candidates.extend(sorted(torch_lib.glob("nvrtc64_*.dll"), reverse=True))
        cuda_path = os.environ.get("CUDA_PATH")
        if cuda_path:
            cbin = Path(cuda_path) / "bin"
            if cbin.is_dir():
                candidates.extend(sorted(cbin.glob("nvrtc64_*.dll"), reverse=True))
        for cand in candidates:
            if cand.is_file():
                return C.WinDLL(str(cand))
        raise FileNotFoundError(
            f"Could not locate nvrtc64_*.dll under {torch_lib} or CUDA_PATH/bin."
        )
    candidates = []
    if torch_lib.is_dir():
        candidates.extend(sorted(torch_lib.glob("libnvrtc.so*"), reverse=True))
    for cand in candidates:
        if cand.is_file():
            return C.CDLL(str(cand))
    for name in ("libnvrtc.so", "libnvrtc.so.13", "libnvrtc.so.12"):
        try:
            return C.CDLL(name)
        except OSError:
            continue
    raise FileNotFoundError("Could not locate libnvrtc shared library.")


def _load_cuda_driver():
    if sys.platform == "win32":
        return C.WinDLL("nvcuda.dll")
    for name in ("libcuda.so.1", "libcuda.so"):
        try:
            return C.CDLL(name)
        except OSError:
            continue
    raise FileNotFoundError("Could not locate CUDA driver library (libcuda.so.1).")


@lru_cache
def compile_cubin(arch: str, unit: str = "material") -> bytes:
    if not arch.startswith("sm_") or not arch[3:].isdigit():
        raise ValueError(f"Unsupported architecture {arch}")
    if unit not in ("material", "transport"):
        raise ValueError(f"Unknown translation unit {unit!r}")
    filename = unit + ".cu"
    code = (_HERE / filename).read_bytes()
    d = _load_nvrtc()
    create = _bind_fn(d, "nvrtcCreateProgram", [C.POINTER(_P), _STR, _STR, C.c_int, _P, _P])
    release = _bind_fn(d, "nvrtcDestroyProgram", [C.POINTER(_P)])
    compile_program = _bind_fn(d, "nvrtcCompileProgram", [_P, C.c_int, C.POINTER(_STR)])
    prog = _P()
    opts = [b"--std=c++17", b"--gpu-architecture=" + arch.encode(), b"--fmad=true"]
    options = (_STR * len(opts))(*opts)

    def get(what: str) -> bytes:
        n = _SZ()
        _check_ok(_bind_fn(d, "nvrtcGet" + what + "Size", [_P, C.POINTER(_SZ)])(prog, _REF(n)), what + " size")
        buff = C.create_string_buffer(n.value)
        _check_ok(_bind_fn(d, "nvrtcGet" + what, [_P, _P])(prog, buff), what)
        return buff.raw

    _check_ok(create(_REF(prog), code, filename.encode(), 0, None, None), "nvrtcCreateProgram")
    try:
        result = compile_program(prog, len(options), options)
        log = get("ProgramLog").rstrip(b"\0")
        if log:
            print(log.decode("utf-8", "replace"))
        _check_ok(result, "nvrtcCompileProgram")
        return get("CUBIN")
    finally:
        _check_ok(release(_REF(prog)), "nvrtcDestroyProgram")


class Program:
    def __init__(self, device: torch.device, unit: str = "material"):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("Program requires a CUDA device")
        idx = torch.cuda.current_device() if self.device.index is None else self.device.index
        if idx != torch.cuda.current_device():
            raise ValueError("Mismatched CUDA device")
        self.device = torch.device("cuda", idx)
        d = _load_cuda_driver()
        prop = torch.cuda.get_device_properties(self.device)
        data = compile_cubin(f"sm_{prop.major}{prop.minor}", unit)
        mod = self.mod = _P()
        _check_ok(_bind_fn(d, "cuModuleLoadData", [C.POINTER(_P), _P])(_REF(mod), C.c_char_p(data)), "cuModuleLoadData")
        self.lookup = _bind_fn(d, "cuModuleGetFunction", [C.POINTER(_P), _P, _STR])
        self.launch = _bind_fn(d, "cuLaunchKernel", [_P, _U, _U, _U, _U, _U, _U, _U, _P, _P, _P])
        self.names: dict[str, tuple[_P, int]] = {}

    def bind(self, name: str, *args: torch.dtype):
        fn = _P()
        _check_ok(self.lookup(_REF(fn), self.mod, name.encode()), "cuModuleGetFunction " + name)
        self.names[name] = (fn, len(args))

        def call(n: int, *tensors: torch.Tensor) -> None:
            if len(tensors) != len(args):
                raise ValueError(name + " parameter count")
            items = [C.c_int(n)]
            for key, x in zip(args, tensors):
                if x.dtype != key or x.device != self.device or x.numel() == 0 or not x.is_contiguous():
                    raise ValueError(f"{name} invalid tensor {x.dtype} {x.shape} {x.stride()}")
                items.append(_P(x.data_ptr()))
            values = (_P * len(items))(*(C.addressof(q) for q in items))
            stream = torch.cuda.current_stream(self.device).cuda_stream
            _check_ok(self.launch(fn, (n + 127) // 128, 1, 1, 128, 1, 1, 0, stream, values, None), name)

        return call
