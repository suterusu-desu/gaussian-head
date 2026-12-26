"""Verify the clean eleven-video route and opt-in specialist studies."""

import json
from pathlib import Path

import pytest

from gaussian_head_actor.raw import specialize
from gaussian_head_actor.volumetric.context import AssetContext


def test_camera_fit_and_portrait_inputs_in_specialist_receipt(tmp_path):
    root = tmp_path / "a private run"
    root.mkdir()
    (root / "sources.json").write_text("[]")
    description = tmp_path / "capture.json"
    fields = ("driver", "training_frames", "scene_npz", "aligned_npz", "features_npz",
              "glr_landmarks_npz", "torso", "original_neutral")
    values = {key: key + ".bin" for key in fields}
    description.write_text(json.dumps(dict(
        values, asset_root=root.name, measure_dir="measure", held_fits=["f1", "f2"],
        held_mattes=["m1", "m2"], held_portraits=[None, "native2.npy"],
    )))
    files = specialize.capture_inputs(description)
    expected = list(values.values()) + ["sources.json", "measure/observations.npz", "measure/held1.npz",
                                       "measure/held2.npz", "f1", "f2", "m1", "m2", "native2.npy"]
    assert set(files) == {description, *(root / name for name in expected)}


def test_primary_and_supplementary_routes(tmp_path):
    def plan(names):
        return list(specialize.plan(tmp_path, names, "face.tflite"))

    primary = plan([])
    assert [k for k, *_ in primary] == ["oral", "ocular"]
    assert all("--sweeps" not in args for _, _, args, _ in primary)
    extra = plan(["laugh", "high", "temple", "corners", "joy"])
    assert [k for k, *_ in extra] == ["oral", "ocular", "corners", "joy"]
    assert primary[0][-1].parent.parent == tmp_path / "specialized"
    assert extra[0][-1].parent.parent == tmp_path / "specialized-sweeps"
    assert all("--sweeps" in args for _, _, args, _ in extra[:2])
    assert "--sweeps" not in plan(["laugh"])[1][2]
    assert "--sweeps" not in plan(["temple"])[0][2]
    assert extra[-1][2][-3] == "face.tflite"


def test_specialize_preserves_original_asset_root_and_guards_resume(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    src = root / "final"
    src.mkdir()
    path = src / "actor.json"
    body = {"checkpoint": "model.pt", "actions": "eyes.npz", "calibration": {"old": "prior.npz"}}
    path.write_text(json.dumps(body))
    videos = ["laugh", "high", "temple", "joy", "corners"]

    def inputs(folder, use):
        assert folder == root
        return {"studies": {"source": videos} if use else {}, "primary": {"source": {"mesh_tflite": "face.tflite"}}}

    calls = []
    prefix = ["a path with spaces", "--lease"]

    def fit(cmd, *, env, cwd, check):
        assert check and cwd == root
        stage = cmd[cmd.index("-m") + 1].split(".")[-1]
        parent = AssetContext.from_json(cmd[cmd.index("--actor") + 1])
        if stage == "joy":
            assert set(parent.calibration) == {"old", "oral_field", "ocular", "corner_motion"}
        if stage == "ocular" and "--sweeps" in cmd:
            assert json.loads(cmd[cmd.index("--extract-wrapper-json") + 1]) == prefix
        else:
            assert env["CUDA_VISIBLE_DEVICES"] == "-1"
            assert "--extract-wrapper-json" not in cmd
            if stage == "ocular":
                assert cmd[cmd.index("--device") + 1] == "cpu"
        output = Path(cmd[cmd.index("--out" if stage == "oral_field" else "--output") + 1])
        if stage in {"oral_field", "ocular"}:
            output.mkdir()
            output = output / ("ocular.npz" if stage == "ocular" else "tissue.npz")
        output.write_bytes(b"probe")
        calls.append(stage)

    monkeypatch.setattr(specialize, "inputs", inputs)
    monkeypatch.setattr(specialize.subprocess, "run", fit)
    after = specialize.run(root, sweeps=True, through="oral")
    assert calls == ["oral_field"] and after.name == "after-oral.json"
    dst = specialize.run(root, sweeps=True, start="ocular", extract_wrapper=prefix)
    assert calls == ["oral_field", "ocular", "corners", "joy"]
    out = AssetContext.from_json(dst)
    assert out.checkpoint == src / "model.pt" and out.actions == src / "eyes.npz"
    assert out.calibration["old"] == src / "prior.npz"
    assert out.calibration["joint_effort"] == dst.parent / "joy.npz"
    assert json.loads(path.read_text()) == body
    with pytest.raises(FileExistsError):
        specialize.run(root, sweeps=True)
    out.calibration["ocular"].write_bytes(b"modified")
    with pytest.raises(ValueError, match="changed"):
        specialize.run(root, sweeps=True, start="joy")
    with pytest.raises(ValueError, match="wrapper"):
        specialize.run(root, extract_wrapper="one string")
    primary = specialize.run(root, extract_wrapper=prefix)
    assert set(AssetContext.from_json(primary).calibration) == {"old", "oral_field", "ocular"}
    assert calls[-2:] == ["oral_field", "ocular"]
