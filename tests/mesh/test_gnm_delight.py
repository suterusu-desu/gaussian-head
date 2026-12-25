# SPDX-License-Identifier: MIT
"""The optional delighting backend on synthetic frames. No network, GPU or model."""

import importlib.util
import io
import json
import os
import subprocess
import sys
import tarfile

import numpy as np
import pytest

from gaussian_head.mesh import delight, delight_worker
from gaussian_head.mesh.delight import blend, consensus, pack, read, run


def frames(count, value=120):
    return [np.full((32, 48, 3), value + k, np.uint8) for k in range(count)]


def answer(path, request, *, key=None, drop=0, size=None):
    """What the worker returns: padded clips of JPEG files and a record."""
    from PIL import Image

    height, width = size or request["size"]
    record = {"request": key or request["key"], "clips": {}}
    with tarfile.open(path, "w") as archive:

        def add(name, data):
            info = tarfile.TarInfo(name)
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))

        for clip, spec in request["clips"].items():
            total = spec["count"] if spec["frames"] == 1 else spec["frames"]
            names = [f"{clip}/{k:04}.jpg" for k in range(total - drop)]
            for name in names:
                buffer = io.BytesIO()
                Image.new("RGB", (width, height), (188, 188, 188)).save(buffer, "jpeg")
                add(name, buffer.getvalue())
            record["clips"][clip] = {"files": names}
        add("result.json", json.dumps(record).encode())


def test_request_is_bounded_and_carries_no_source_names(tmp_path):
    request = pack(tmp_path / "a.tar", stills=frames(2), turn=frames(5), size=(32, 48))
    with tarfile.open(tmp_path / "a.tar") as archive:
        names = archive.getnames()
    assert names[:2] == ["stills/0000.png", "stills/0001.png"]
    assert names[-1] == "request.json" and len(names) == 8
    assert request["clips"]["turn"] == {"frames": 57, "count": 5}
    again = pack(tmp_path / "b.tar", stills=frames(2), turn=frames(5), size=(32, 48))
    other = pack(tmp_path / "c.tar", stills=frames(2, 90), size=(32, 48))
    assert again["key"] == request["key"] != other["key"]
    for bad in (
        {},
        {"turn": frames(58)},
        {"stills": frames(1), "size": (30, 48)},
        {"stills": [np.zeros((8, 8, 3))]},
    ):
        with pytest.raises(ValueError):
            pack(tmp_path / "x.tar", **bad)


def test_result_is_checked_against_its_request(tmp_path):
    request = pack(tmp_path / "a.tar", stills=frames(2), turn=frames(5), size=(32, 48))
    answer(tmp_path / "r.tar", request)
    clips, _ = read(tmp_path / "r.tar", request)
    assert clips["stills"].shape == (2, 32, 48, 3)
    # Padding at the end of a short turn is not returned.
    assert clips["turn"].shape == (5, 32, 48, 3)
    np.testing.assert_allclose(clips["turn"], 0.503, atol=0.01)
    for changed in ({"key": "0"}, {"drop": 54}, {"size": (48, 32)}):
        answer(tmp_path / "r.tar", request, **changed)
        with pytest.raises(ValueError):
            read(tmp_path / "r.tar", request)


FAKE = """
import json, sys
from pathlib import Path
root = Path(sys.argv[1]); args = sys.argv[2:]; verb = args[2]
with (root / 'calls').open('a') as f: f.write(json.dumps(args) + '\\n')
if verb == 'exec' and '-f' in args and (root / 'fail').exists(): sys.exit('worker broke')
if verb == 'exec' and '-c' in args and 'PARTS' in args[-1]: print('PARTS 2')
if verb == 'upload': (root / Path(args[-1]).name).write_bytes(Path(args[-2]).read_bytes())
if verb == 'download': Path(args[-1]).write_bytes(args[-2][-1:].encode())
"""


@pytest.mark.parametrize("broken", [False, True])
def test_runtime_is_always_deleted(tmp_path, broken):
    (tmp_path / "tool.py").write_text(FAKE)
    (tmp_path / "request.tar").write_bytes(b"frames")
    if broken:
        (tmp_path / "fail").touch()
    tool = [sys.executable, str(tmp_path / "tool.py"), str(tmp_path)]

    def go():
        run(
            tmp_path / "request.tar",
            tmp_path / "result.tar",
            state=tmp_path / "state.json",
            session="mine",
            tool=tool,
        )

    if broken:
        with pytest.raises(RuntimeError, match="worker broke"):
            go()
    else:
        go()
        assert (tmp_path / "result.tar").read_bytes() == b"01"
    assert (tmp_path / "in0000").read_bytes() == b"frames"
    calls = [json.loads(line) for line in (tmp_path / "calls").read_text().splitlines()]
    assert calls[0][2] == "new" and calls[-1][2:] == ["stop", "-s", "mine"]
    # Only its own session is ever named, and never every session.
    assert all("--all" not in c and c[c.index("-s") + 1] == "mine" for c in calls)
    assert not (tmp_path / "result.parts").exists()


def test_views_agree_after_their_own_gains_and_one_bad_view():
    rng = np.random.default_rng(3)
    truth = rng.normal(0, 0.2, (400, 3))
    gains = rng.normal(0, 0.3, (6, 1, 3))
    views = truth + gains + rng.normal(0, 0.01, (6, 400, 3))
    views[5, :150] += 1.5
    weight = (rng.random((6, 400)) > 0.3).astype(float)
    weight[:2] = 1
    mean, support, spread = consensus(views, weight)
    error = mean - truth
    assert np.abs(error - error.mean(0)).max() < 0.06
    assert support.min() > 0 and np.median(spread) < 0.03


def line(field, passes=400):
    result = np.asarray(field, float)
    for _ in range(passes):
        side = (
            np.concatenate((result[:1], result[:-1])),
            np.concatenate((result[1:], result[-1:])),
        )
        result = 0.5 * result + 0.25 * (side[0] + side[1])
    return result


def test_only_large_scale_contrast_enters_and_it_is_bounded():
    x = np.arange(600)
    one = np.ones((1, 3))
    skin = (0.05 * np.sin(x / 2.0))[:, None] * one
    cast = 0.3 * np.tanh((x - 300) / 60)[:, None] * one
    texture = 0.2 * np.sin(x / 3.0)[:, None] * one
    region = np.ones(600)
    result = blend(skin + cast, skin + texture + 0.7, region, line, region, amount=1.0)
    change = result - (skin + cast)
    # The cast shrinks. Exposure, texture and the bound hold.
    assert np.ptp(line(result)[:, 0]) < 0.62 * np.ptp(line(skin + cast)[:, 0])
    assert abs(change.mean()) < 1e-9 and np.abs(change).max() < 0.16
    assert np.abs(np.diff(change[:, 0])).max() < 0.01
    none = blend(skin, skin + 1, region, line, np.zeros(600))
    np.testing.assert_array_equal(none, skin)


def test_worker_attention_matches_transformer_engine_layout(tmp_path):
    torch = pytest.importorskip("torch")
    (tmp_path / "shim.py").write_text(delight_worker.SHIM)
    spec = importlib.util.spec_from_file_location("shim", tmp_path / "shim.py")
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    q, k, v = torch.randn(3, 7, 2, 4, 8)
    out = shim.DotProductAttention(4, 8, qkv_format="sbhd")(q, k, v)
    score = torch.einsum("sbhd,tbhd->bhst", q, k) / 8**0.5
    want = torch.einsum("bhst,tbhd->sbhd", score.softmax(-1), v).flatten(2)
    torch.testing.assert_close(out, want)
    angle = torch.randn(7, 1, 1, 4).repeat(1, 1, 1, 2)
    turned = shim.apply_rotary_pos_emb(q, angle)
    torch.testing.assert_close(turned.norm(dim=-1), q.norm(dim=-1))
    norm = shim.RMSNorm(8)(q)
    rms = norm.square().mean(-1)
    torch.testing.assert_close(rms, torch.ones_like(rms), atol=1e-3, rtol=1e-3)


def test_square_frames_are_padded_to_the_canvas_and_cropped_back(tmp_path):
    from PIL import Image

    ramp = np.linspace(20, 230, 40).astype(np.uint8)
    frame = np.repeat(np.broadcast_to(ramp[:, None], (40, 40))[..., None], 3, axis=2)
    request = pack(tmp_path / "a.tar", stills=[frame], size=(32, 64))
    assert request["box"] == [16, 0, 32, 32]
    with tarfile.open(tmp_path / "a.tar") as archive:
        sent = np.asarray(Image.open(archive.extractfile("stills/0000.png")))
    assert sent.shape == (32, 64, 3)
    assert (sent[:, :16] == sent[:, 16:17]).all()
    assert (sent[:, 48:] == sent[:, 47:48]).all()
    answer(tmp_path / "r.tar", request)
    clips, _ = read(tmp_path / "r.tar", request)
    assert clips["stills"].shape == (1, 32, 32, 3)


def test_black_answers_count_as_blank_and_a_small_lit_subject_does_not(tmp_path):
    from PIL import Image

    image = np.zeros((64, 128, 3), np.uint8)
    Image.fromarray(image).save(tmp_path / "black.png")
    image[16:56, 48:80] = 90
    Image.fromarray(image).save(tmp_path / "head.png")
    assert delight_worker.blank(tmp_path / "black.png")
    assert not delight_worker.blank(tmp_path / "head.png")


def test_missing_library_names_fail_as_an_import_and_placeholders_when_used(tmp_path):
    pytest.importorskip("torch")
    delight_worker.library(tmp_path)
    code = """
import transformer_engine as te
from transformer_engine.pytorch.jit import no_torch_dynamo
from transformer_engine.pytorch.module.rmsnorm import RMSNorm, _RMSNorm
assert no_torch_dynamo()(len) is len
assert te.pytorch.RMSNorm is not RMSNorm
class Layer(te.pytorch.TransformerLayer): pass
for use, error in ((lambda: te.pytorch.Linear, ImportError), (Layer, RuntimeError)):
    try: use()
    except error: continue
    raise SystemExit(f"expected {error}")
"""
    path = {**os.environ, "PYTHONPATH": str(tmp_path)}
    subprocess.run([sys.executable, "-c", code], check=True, env=path)


def test_module_defaults_name_pinned_sources():
    assert len(delight_worker.COMMIT) == 40
    assert all(len(k) == 40 for k in delight_worker.WEIGHTS.values())
    assert delight.SIZE == (704, 1280)
