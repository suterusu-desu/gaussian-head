# SPDX-License-Identifier: MIT
"""Remote half of the optional delighting backend. Runs on a rented Linux GPU only.

It clones NVIDIA's DiffusionRenderer at a pinned commit (Apache-2.0), downloads its
inverse renderer and tokenizer at pinned revisions (NVIDIA Open Model License), and
writes base colour for the frames in ``/content/delight/request.tar``. No NVIDIA code
or weight is part of this repository, and nothing leaves the machine but the result.

Upstream ships this pipeline with its content guardrail off, and that is unchanged
here. The guardrail screens text prompts and generated video. This pass takes no
prompt and only decomposes the caller's own pictures.

The attention block of the upstream model imports Transformer Engine for three small
operations. ``SHIM`` states them in plain PyTorch, which avoids a long native build.
"""

import json
import os
import shutil
import subprocess
import sys
import tarfile
import time
from pathlib import Path

ROOT = Path("/content/delight")
CODE = "https://github.com/nv-tlabs/cosmos-transfer1-diffusion-renderer.git"
COMMIT = "0f3e2dc435032ecbad654c2fc2153df85384b138"
WEIGHTS = {
    "Diffusion_Renderer_Inverse_Cosmos_7B": "41f63abccfb764b2516ff85b98af529c2662e2df",
    "Cosmos-Tokenize1-CV8x8x8-720p": "b6af495317c76f287a4131e9299936b1533f5f9f",
}
PACKAGES = (
    "attrs better-profanity boto3 diffusers einops hydra-core imageio[ffmpeg,pyav] "
    "iopath ipdb loguru mediapy nltk omegaconf peft pynvml retinaface-py sentencepiece "
    "termcolor transformers"
)

SHIM = '''
import torch
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, size, eps=1e-6, **_):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(size))

    def forward(self, x):
        y = x.float()
        y = y * torch.rsqrt(y.square().mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


def apply_rotary_pos_emb(x, freqs, tensor_format="sbhd", fused=True, **_):
    """freqs [s, 1, 1, d] holds the angles twice, once for each half of x."""
    if tensor_format != "sbhd":
        raise ValueError("Expected sbhd")
    angle = freqs.float()
    a, b = x.float().chunk(2, -1)
    turned = torch.cat((-b, a), -1)
    return (x.float() * angle.cos() + turned * angle.sin()).to(x.dtype)


class DotProductAttention(nn.Module):
    def __init__(self, heads, channels, qkv_format="sbhd", **_):
        super().__init__()
        self.format = qkv_format

    def forward(self, q, k, v, **_):
        order = (1, 2, 0, 3) if self.format == "sbhd" else (0, 2, 1, 3)
        q, k, v = (t.permute(*order) for t in (q, k, v))
        y = nn.functional.scaled_dot_product_attention(q, k, v)
        y = y.permute(2, 0, 1, 3) if self.format == "sbhd" else y.transpose(1, 2)
        return y.flatten(2)
'''


# The pipeline also imports a prompt writer built on the same library. It is never
# run here. These names let the import pass and fail loudly if anything uses them.
UNUSED = {
    "attention.py": "_SplitAlongDim check_set_window_size",
    "constants.py": "AttnBiasTypes",
    "float8_tensor.py": "Float8Tensor",
    "module/base.py": "TransformerEngineBaseModule",
    "module/layer.py": "TransformerLayer",
    "module/linear.py": "Linear",
    "module/rmsnorm.py": "RMSNorm _RMSNorm",
}
ABSENT = """

class {0}:
    def __init__(self, *_, **__):
        raise RuntimeError("{0} is a placeholder and must not be used")
"""


def say(*text):
    print(time.strftime("%H:%M:%S"), *text, flush=True)


def shell(*command, **options):
    """Run one command and stream its last lines, so a failure is readable."""
    log = ROOT / "last.log"
    with log.open("wb") as out:
        code = subprocess.call(command, stdout=out, stderr=subprocess.STDOUT, **options)
    if code:
        tail = log.read_text(errors="replace")[-3500:]
        raise RuntimeError(f"{command[:4]} failed with {code}\n{tail}")


def library(folder):
    """Write the stand-in for Transformer Engine, which has no wheel for this runtime."""
    package = Path(folder) / "transformer_engine/pytorch"
    package.mkdir(parents=True, exist_ok=True)
    (package.parent / "__init__.py").write_text("from . import pytorch\n")
    (package / "module").mkdir(exist_ok=True)
    (package / "module/__init__.py").touch()
    for file, names in UNUSED.items():
        text = SHIM if file == "attention.py" else ""
        text += "".join(ABSENT.format(name) for name in names.split())
        (package / file).write_text(text)
    (package / "jit.py").write_text(
        "def no_torch_dynamo(*_, **__):\n    return lambda function: function\n"
    )
    (package / "__init__.py").write_text(
        "from .attention import DotProductAttention, RMSNorm, apply_rotary_pos_emb\n"
        "from .module.layer import TransformerLayer\n"
        # Megatron guards its own use of the library with ImportError. An honest
        # one for every other name makes it take the branch for "not installed".
        "def __getattr__(name):\n"
        "    if name.startswith('__'):\n"
        "        raise AttributeError(name)\n"
        "    raise ImportError(f'transformer_engine has no {name} here')\n"
    )


def setup():
    from importlib.util import find_spec

    source, checkpoints = ROOT / "source", ROOT / "checkpoints"
    if not (ROOT / "packages.ok").exists():
        pip = [sys.executable, "-m", "pip", "install", "-q"]
        shell(*pip, *PACKAGES.split())
        shell(*pip, "--no-deps", "megatron-core==0.10.0")
        if find_spec("decord") is None:
            shell(*pip, "decord")
        (ROOT / "packages.ok").touch()
        say("packages installed")
    if not (source / ".git").exists():
        shell("git", "clone", "-q", CODE, str(source))
    shell("git", "-C", str(source), "checkout", "-q", COMMIT)
    from huggingface_hub import snapshot_download

    for name, revision in WEIGHTS.items():
        snapshot_download(
            f"nvidia/{name}",
            revision=revision,
            local_dir=str(checkpoints / name),
            allow_patterns=["*.pt", "*.json", "*.jit", "*.yaml", "README.md"],
        )
        say(name, "ready")
    library(ROOT / "shim")


def infer(clip, frames, height, width, seed):
    """One upstream call: a folder of stills, or one folder as a clip."""
    out = ROOT / "out" / clip
    shutil.rmtree(out, ignore_errors=True)
    path = f"{ROOT / 'source'}:{ROOT / 'shim'}"
    shell(
        sys.executable,
        "cosmos_predict1/diffusion/inference/inference_inverse_renderer.py",
        "--checkpoint_dir",
        str(ROOT / "checkpoints"),
        "--diffusion_transformer_dir",
        "Diffusion_Renderer_Inverse_Cosmos_7B",
        "--dataset_path",
        str(ROOT / "request" / clip),
        "--num_video_frames",
        str(frames),
        "--group_mode",
        "webdataset" if frames == 1 else "folder",
        "--inference_passes",
        "basecolor",
        "--height",
        str(height),
        "--width",
        str(width),
        "--seed",
        str(seed),
        "--save_video=False",
        "--video_save_folder",
        str(out),
        cwd=ROOT / "source",
        env=dict(os.environ, PYTHONPATH=path, CUDA_HOME="/usr/local/cuda"),
    )
    found = sorted((out / "gbuffer_frames").rglob("*.basecolor.jpg"))
    empty = [path.name for path in found if blank(path)]
    if len(empty) > len(found) / 4:
        raise RuntimeError(f"{len(empty)} of {len(found)} frames of {clip} are blank")
    return found


def blank(path):
    """A failed solve is black almost everywhere. A lit subject never is."""
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        return bool(np.percentile(np.asarray(image.convert("L")), 95) < 24)


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(ROOT / "request", ignore_errors=True)
    with tarfile.open(ROOT / "request.tar") as archive:
        archive.extractall(ROOT / "request", filter="data")
    request = json.loads((ROOT / "request/request.json").read_text())
    setup()
    result = {"request": request["key"], "code": COMMIT, "weights": WEIGHTS}
    result["clips"] = {}
    with tarfile.open(ROOT / "result.tar", "w") as archive:
        for clip, spec in request["clips"].items():
            start = time.time()
            size = request["size"]
            found = infer(clip, spec["frames"], *size, request["seed"])
            names = []
            for k, path in enumerate(found):
                names.append(f"{clip}/{k:04}.jpg")
                archive.add(path, names[-1])
            result["clips"][clip] = {
                "files": names,
                "sources": [str(p.relative_to(ROOT / "out" / clip)) for p in found],
                "seconds": round(time.time() - start),
            }
            say(clip, len(found), "frames", result["clips"][clip]["seconds"], "s")
        record = ROOT / "result.json"
        record.write_text(json.dumps(result, indent=1))
        archive.add(record, "result.json")
    say("done", (ROOT / "result.tar").stat().st_size)


if __name__ == "__main__":
    main()
