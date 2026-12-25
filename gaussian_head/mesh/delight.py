# SPDX-License-Identifier: MIT
"""Optional delighting prior from NVIDIA DiffusionRenderer, run on a rented GPU.

The turntable solve in ``materials`` measures pigment under one fixed light. It
cannot tell a broad cast from a broad stain. A diffusion model that estimates base
colour has seen many lights, so its *large-scale* estimate is useful evidence. Its
detail is invented and is never used: ``blend`` takes only what survives a low-pass,
bounded, where several views of the prior agree.

Everything is optional. Without a result file the solve is unchanged. Inference
never runs on this machine. `run` drives an optional external Colab CLI runner
(configured via `GAUSSIAN_HEAD_COLAB_CLI` or `tool=`, defaulting to ``colab-pub``)
with its own state file and session name, and deletes the runtime even when a step
fails. Pictures go only to that runtime's disk. See ``delight_worker`` for the code,
weights and licences used.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import subprocess
import tarfile
from pathlib import Path

import numpy as np

SIZE = (704, 1280)  # the only shape upstream uses; squares came back mostly black
CLIP = 57  # frames in one upstream video pass, 1 + 8 k
PART = 10 * 1024 * 1024  # the notebook file API fails on large single files
MAX_BYTES = 512 * 1024 * 1024
WORKER = Path(__file__).with_name("delight_worker.py")
REMOTE = "content/delight"


def _png(image):
    from PIL import Image

    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected 8-bit RGB frames")
    with io.BytesIO() as buffer:
        Image.fromarray(image).save(buffer, "png")
        return buffer.getvalue()


def _fit(shape, size):
    """Where a frame lands on the model's canvas: left, top, width, height."""
    scale = min(size[0] / shape[0], size[1] / shape[1])
    height, width = (round(n * scale) for n in shape[:2])
    return [(size[1] - width) // 2, (size[0] - height) // 2, width, height]


def _canvas(image, size, box):
    """Scale a frame into its box and continue its border colours outward."""
    from PIL import Image

    left, top, width, height = box
    inner = np.asarray(Image.fromarray(image).resize((width, height), Image.LANCZOS))
    rest = ((top, size[0] - top - height), (left, size[1] - left - width), (0, 0))
    return np.pad(inner, rest, mode="edge")


def pack(path, *, stills=(), turn=(), size=SIZE, seed=1000):
    """Write a request archive. Frames are display-referred 8-bit RGB arrays.

    stills are solved one by one. turn is one continuous camera move of at most
    57 frames. All frames share one shape. They are padded to the model's canvas and
    cropped back by `read`. None carries a name, a path or metadata from the source.
    """
    stills, turn = list(stills), list(turn)
    if not stills and not turn:
        raise ValueError("Nothing to delight")
    if len(turn) > CLIP:
        raise ValueError(f"A turn holds at most {CLIP} frames")
    if any(k <= 0 or k % 16 for k in size):
        raise ValueError("Expected a size in multiples of 16")
    frames = [np.asarray(f) for f in (*stills, *turn)]
    if any(f.shape != frames[0].shape for f in frames):
        raise ValueError("Frames differ in size")
    if frames[0].dtype != np.uint8 or frames[0].ndim != 3 or frames[0].shape[2] != 3:
        raise ValueError("Expected 8-bit RGB frames")
    box = _fit(frames[0].shape, size)
    stills, turn = (
        [_canvas(np.asarray(f), size, box) for f in c] for c in (stills, turn)
    )
    files, clips = [], {}
    if stills:
        clips["stills"] = {"frames": 1, "count": len(stills)}
        files += [(f"stills/{k:04}.png", _png(f)) for k, f in enumerate(stills)]
    if turn:
        clips["turn"] = {"frames": CLIP, "count": len(turn)}
        files += [(f"turn/clip/{k:04}.png", _png(f)) for k, f in enumerate(turn)]
    digest = hashlib.sha256()
    for name, data in files:
        digest.update(name.encode() + hashlib.sha256(data).digest())
    request = {"key": digest.hexdigest(), "size": list(size), "seed": int(seed)}
    request["box"] = box
    request["clips"] = clips
    files.append(("request.json", json.dumps(request).encode()))
    with tarfile.open(path, "w") as archive:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
    return request


def read(path, request):
    """Validated base colour per clip: [frames, h, w, 3], linear reflectance.

    The padding is cropped away, so a result covers exactly the frame sent.
    """
    from PIL import Image

    from .materials import linear

    if Path(path).stat().st_size > MAX_BYTES:
        raise ValueError("Result is larger than the limit")
    with tarfile.open(path) as archive:

        def member(name):
            found = archive.extractfile(name)
            if found is None:
                raise ValueError(f"{name} is not a file")
            return found.read()

        record = json.loads(member("result.json"))
        if record.get("request") != request["key"]:
            raise ValueError("Result belongs to another request")
        clips = {}
        x, y, w, h = request["box"]
        for clip, spec in request["clips"].items():
            names = record["clips"][clip]["files"]
            # A short turn is padded with its last frame. Drop the padding.
            if len(names) < spec["count"]:
                raise ValueError(f"{clip} is incomplete")
            frames = []
            for name in names[: spec["count"]]:
                with Image.open(io.BytesIO(member(name))) as image:
                    if image.size != tuple(request["size"][::-1]):
                        raise ValueError(f"{name} has another size")
                    frames.append(
                        np.asarray(image.convert("RGB"))[y : y + h, x : x + w]
                    )
            clips[clip] = linear(np.stack(frames).astype(np.float32) / 255)
    return clips, record


def run(archive, result, *, state, session, gpu="A100", timeout=1500, tool=None):
    if tool is None:
        tool = os.environ.get("GAUSSIAN_HEAD_COLAB_CLI", "colab-pub")
    """Solve one request on a rented runtime, which is always deleted afterwards."""
    archive, result = Path(archive), Path(result)
    executable = [tool] if isinstance(tool, str) else list(tool)

    def call(*args, check=True):
        command = [*executable, "--state", str(state), *map(str, args)]
        done = subprocess.run(command, check=False, capture_output=True, text=True)
        if check and done.returncode:
            tail = (done.stdout + done.stderr)[-3000:]
            raise RuntimeError(f"{tool} {args[0]} failed\n{tail}")
        return done.stdout

    def python(code):
        return call("exec", "-s", session, "--timeout", 300, "-c", code)

    parts = result.with_suffix(".parts")
    parts.mkdir(parents=True, exist_ok=True)
    call("new", "-s", session, "--gpu", gpu)
    try:
        python("import os; os.makedirs('/content/delight/parts', exist_ok=True)")
        data = archive.read_bytes()
        for k in range(0, len(data), PART):
            piece = parts / f"in{k // PART:04}"
            piece.write_bytes(data[k : k + PART])
            call("upload", "-s", session, piece, f"{REMOTE}/parts/{piece.name}")
        python(
            "from pathlib import Path; p = Path('/content/delight')\n"
            "with (p / 'request.tar').open('wb') as f:\n"
            "    for q in sorted((p / 'parts').glob('in*')): f.write(q.read_bytes())"
        )
        log = call("exec", "-s", session, "--timeout", timeout, "-f", WORKER)
        count = python(
            "from pathlib import Path; p = Path('/content/delight')\n"
            f"d = (p / 'result.tar').read_bytes(); n = {PART}\n"
            "for k in range(0, len(d), n):\n"
            "    (p / f'parts/out{k // n:04}').write_bytes(d[k:k + n])\n"
            "print('PARTS', -(-len(d) // n))"
        )
        count = int(count.split("PARTS")[1].split()[0])
        with result.open("wb") as out:
            for k in range(count):
                piece = parts / f"out{k:04}"
                call("download", "-s", session, f"{REMOTE}/parts/{piece.name}", piece)
                out.write(piece.read_bytes())
        return log
    finally:
        call("stop", "-s", session, check=False)
        for piece in parts.glob("*"):
            piece.unlink()
        parts.rmdir()


def consensus(values, weights, *, scale=0.15):
    """Robust per-vertex log base colour from several views of the prior.

    values [v, n, 3] log reflectance, weights [v, n]. Each view has its own free
    colour gain, because the model fixes neither exposure nor white. Returns the
    mean [n, 3], its support [n] and the spread between views [n].
    """
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    if values.shape[:2] != weights.shape or values.shape[2:] != (3,):
        raise ValueError("Views, weights and colours disagree in size")
    robust = weights.copy()
    gain = np.zeros((len(values), 1, 3))
    for _ in range(12):
        total = robust.sum(0)
        mean = (robust[:, :, None] * (values - gain)).sum(0)
        mean /= np.maximum(total, 1e-9)[:, None]
        for k, view in enumerate(values):
            seen = robust[k]
            shift = (seen[:, None] * (view - mean)).sum(0) / max(seen.sum(), 1e-9)
            gain[k, 0] = shift
        gain -= gain.mean(0)
        error = np.linalg.norm(values - gain - mean, axis=2)
        robust = weights / (1 + (error / scale) ** 2)
    total = robust.sum(0)
    spread = np.sqrt((robust * error**2).sum(0) / np.maximum(total, 1e-9))
    return mean, total, spread


def blend(measured, prior, support, smooth, region, *, amount=0.5, bound=0.15):
    """Move measured log pigment toward the prior's large-scale contrast only.

    smooth(x) low-passes a vertex field and defines "large scale". region [n] in
    [0, 1] selects the skin that may change. The mean over the region is kept, so
    the prior never sets overall exposure or complexion.
    """
    region = np.asarray(region, float)
    weight = np.asarray(support, float) * region
    difference = np.asarray(prior, float) - np.asarray(measured, float)
    centre = (weight[:, None] * difference).sum(0) / max(weight.sum(), 1e-9)
    reach = np.maximum(smooth(weight), 1e-3)
    low = smooth(weight[:, None] * (difference - centre)) / reach[:, None]
    low *= np.clip(reach / 0.1, 0, 1)[:, None]
    step = bound * np.tanh(low / bound) * amount * region[:, None]
    step -= region[:, None] * step.sum(0) / max(region.sum(), 1e-9)
    return np.asarray(measured, float) + step
