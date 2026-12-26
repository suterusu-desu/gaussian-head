# Build gsplat on Windows with MSVC

This is the native extension step for the [Windows reconstruction walkthrough](WALKTHROUGH.md#2-set-up-the-two-python-environments). Use it if you need to build `gsplat_cuda.pyd` for the reference stack. If the walkthrough's CUDA check already renders and differentiates correctly, skip this build.

## Tested configuration

- Windows x64, RTX 5080, CUDA Toolkit 13.3 and a compatible NVIDIA driver
- Visual Studio 2022 Build Tools with Desktop development with C++, MSVC 14.44 and Windows SDK 10.0.26100.0
- The walkthrough's Python 3.12 render environment with `torch==2.10.0+cu130`, `gsplat==1.5.3` and Ninja

The [gsplat package](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) can build on first use. On this stack, the stock build encountered compiler flags intended for GCC, a Windows macro collision in a Torch header and two declarations with different MSVC linker names. The recipe below compiles a private copy of the CUDA sources and a header override. It leaves both installed packages unchanged. The temporary files contain third-party code and belong outside Git.

## 1. Check the build shell

Run these commands in **Developer PowerShell for VS 2022** targeting x64. Restore the walkthrough's `$work` and `$py` variables if you opened a new shell. Use a short working path without spaces. The CUDA path and temporary folders need either space-free names or working Windows short names. Check `$env:CUDA_PATH` if you have multiple toolkits installed.

```powershell
$env:Path = "$work\render\Scripts;$env:Path"
Get-Command cl, nvcc, ninja
& $py -c "import torch; print(torch.cuda.get_device_name(), torch.cuda.get_device_capability())"
```

All three tools should resolve. The RTX 5080 reports `(12, 0)`. The next block gets the target from the active GPU. Build on the machine that will run the model.

## 2. Compile in a fresh directory

The build uses four compiler jobs. Reduce `MAX_JOBS` below if memory is tight. Choose a new directory name for each attempt so you retain the previous build and diagnostics.

```powershell
$native = "$work\native"
$env:TORCH_CUDA_ARCH_LIST = & $py -c "import torch; print('%d.%d' % torch.cuda.get_device_capability())"
if ($LASTEXITCODE -ne 0) { throw "Cannot identify the target GPU" }
@'
from importlib.metadata import distribution, version
from pathlib import Path
import ctypes, os, shutil, sys

if version("torch") != "2.10.0+cu130" or version("gsplat") != "1.5.3":
    raise RuntimeError("Expected torch 2.10.0+cu130 and gsplat 1.5.3")
if not shutil.which("cl") or not shutil.which("ninja"):
    raise RuntimeError("Use an x64 developer shell and put the render Scripts directory on PATH")

def short(p):
    buf = ctypes.create_unicode_buffer(4096)
    n = ctypes.windll.kernel32.GetShortPathNameW(str(p), buf, len(buf))
    if not 0 < n < len(buf) or " " in buf.value:
        raise RuntimeError(f"Need a space-free path or 8.3 alias for {p}")
    return buf.value

cuda = short(os.environ["CUDA_PATH"])
os.environ["CUDA_HOME"] = os.environ["CUDA_PATH"] = cuda
os.environ["NVCC_PREPEND_FLAGS"] = f"--use-local-env -Xcompiler=/Zc:preprocessor -I{cuda}\\include\\cccl"
os.environ["CL"] = "/Zc:preprocessor /bigobj /utf-8"
os.environ["DISTUTILS_USE_SDK"] = "1"
os.environ["MAX_JOBS"] = "4"
os.environ["INCLUDE"] += ";" + cuda + r"\include\cccl"
for name in ("TEMP", "TMP"):
    os.environ[name] = short(os.environ[name])

from torch.utils.cpp_extension import load
build = Path(sys.argv[1]).resolve()
build.mkdir(exist_ok=False)
build = Path(short(build))
src = build / "cuda"
shutil.copytree(distribution("gsplat").locate_file("gsplat/cuda"), src)
header = Path("c10/cuda/CUDACachingAllocator.h")
target = build / "include" / header
target.parent.mkdir(parents=True)
text = distribution("torch").locate_file("torch/include" / header).read_text(encoding="utf-8")
for old, new in [("bool small, size_t sz", "bool use_small_pool, size_t sz"),
                 ("is_small_pool(small)", "is_small_pool(use_small_pool)")]:
    if text.count(old) != 1:
        raise RuntimeError(f"Unexpected allocator declaration for {old}")
    text = text.replace(old, new)
target.write_text(text, encoding="utf-8")

cpp = src / "csrc"
text = (cpp / "Rasterization.h").read_text(encoding="utf-8")
for op in ("2dgs_bwd", "from_world_3dgs_fwd"):
    a = text.index("void launch_rasterize_to_pixels_" + op + "_kernel")
    b = text.index(");", a)
    updated = text[a:b].replace("\n    at::Tensor ", "\n    const at::Tensor ")
    if updated == text[a:b]:
        raise RuntimeError(f"Unexpected raster declaration for {op}")
    text = text[:a] + updated + text[b:]
(cpp / "RasterizationWin.h").write_text(text, encoding="utf-8")
unit = cpp / "Rasterization.cpp"
text = unit.read_text(encoding="utf-8")
if text.count('"Rasterization.h"') != 1:
    raise RuntimeError("Unexpected raster includes")
unit.write_text(text.replace('"Rasterization.h"', '"RasterizationWin.h"'), encoding="utf-8")

sources = [*cpp.glob("*.cu"), *cpp.glob("*.cpp"), src / "ext.cpp"]
include = [build / "include", src / "include", cpp / "third_party/glm"]
ext = load(name="gsplat_cuda", sources=list(map(str, sources)),
           extra_include_paths=list(map(str, include)), build_directory=str(build),
           extra_cflags=["/O2", "/bigobj", "/Zc:preprocessor"],
           extra_cuda_cflags=["-O3", "-use_fast_math"], verbose=True)
print(ext.__file__)
'@ | & $py - $native
if ($LASTEXITCODE -ne 0) { throw "gsplat build failed" }
$env:GSPLAT_CUDA_DIR = $native
```

The last line of the Python build should name `gsplat_cuda.pyd`. Return to the [CUDA check](WALKTHROUGH.md#verify-the-cuda-backend). A successful import alone does not exercise the native kernels.

## 3. Keep the extension with the build

Run [manifest creation](WALKTHROUGH.md#3-create-the-private-input-manifest) with `$env:GSPLAT_CUDA_DIR` set. It records the extension directory as `gsplat_cuda_dir`. For an existing manifest, set that field before the first reconstruction stage. If running the standalone CUDA check in a later shell, set `$env:GSPLAT_CUDA_DIR` there again.

If the build fails, check the **first** compiler or linker error above the final Ninja message. For missing tools, use the x64 developer shell and verify the C++ workload. For quoting errors, check for unmatched quotes in `PATH` and spaces in the working and toolkit paths. If you change Python, PyTorch, CUDA or target GPU architecture, rebuild and repeat the CUDA check.
