"""No trained actor or camera input may enter the raw command."""

import json
from pathlib import Path

import pytest

from gaussian_head.raw.pipeline import input_files, initialize, run, steps


def inputs(tmp_path):
    data = dict(
        horizontal="a",
        vertical="b",
        dynamic_raw=list("cdefg"),
        held_raw=list("hijk"),
        gnm_model="head.npz",
        mesh_tflite="detect.tflite",
        landmarks="sparse.txt",
        vertex_groups_dir="groups",
    )
    for f in list("abcdefghijk") + ["head.npz", "detect.tflite", "sparse.txt"]:
        (tmp_path / f).write_bytes(f.encode())
    (tmp_path / "groups").mkdir()
    (tmp_path / "groups" / "lid.npz").write_bytes(b"fixture")
    p = tmp_path / "config.json"
    p.write_text(json.dumps(data))
    return p, data


def test_identity_and_motion_are_generated_inside_run(tmp_path):
    config, _ = inputs(tmp_path)
    data = input_files(config)
    folder = tmp_path / "new"
    initialize(folder, data)
    descriptor = json.loads((folder / "actor.json").read_text())
    for k in ("stage2", "subject", "rest_field", "landmarks", "rest_mesh", "openxr_map"):
        assert not Path(descriptor[k]).is_absolute()
        assert not (folder / descriptor[k]).exists()
    order = list(steps(data))
    assert order.index("cameras") < order.index("subject") < order.index("attach")
    assert order.index("landmarks") < order.index("prediction") < order.index("register")
    assert order.index("register") < order.index("response") < order.index("refine")
    assert order.index("torso") < order.index("appearance") < order.index("controls")
    for name in ("oral", "wet", "likeness"):
        assert order.index("controls") < order.index(name) < order.index("combine")
    assert order[-1] == "playback"
    assert order[-3:] == ["combine", "refine_eyes", "playback"]
    plan = steps(data)
    assert all(plan[k][-1] == "combined" for k in ("oral", "wet", "likeness", "combine"))
    assert plan["refine_eyes"][1:] == ["combined/actor.json", "capture.json", "--out", "final"]
    assert plan["playback"][1] == "final/actor.json"
    assert "checkpoint" not in descriptor
    with pytest.raises(FileExistsError):
        initialize(folder, data)


def test_changed_inputs_and_cached_subject_rejected(tmp_path):
    config, d = inputs(tmp_path)
    work = tmp_path / "run"
    initialize(work, input_files(config))
    (tmp_path / "b").write_bytes(b"changed")
    with pytest.raises(ValueError, match="Inputs changed"):
        run(config, work, start="parent")
    for key in (
        "subject",
        "actions",
        "driver",
        "rest_mesh",
        "scene_npz",
        "stage2",
        "checkpoint",
        "calibration",
    ):
        config.write_text(json.dumps(dict(d, **{key: "old"})))
        with pytest.raises(ValueError, match="Unexpected raw inputs"):
            input_files(config)
    config.write_text(json.dumps(dict(d, horizontal="b")))
    with pytest.raises(ValueError, match="distinct"):
        input_files(config)
