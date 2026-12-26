"""No trained actor or camera input may enter the raw command."""

import json
from pathlib import Path

import numpy as np
import pytest

from gaussian_head_actor.raw.pipeline import input_files, initialize, run, steps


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


def test_measured_fixations_are_a_mode_and_cannot_supply_cached_data(tmp_path):
    config, data = inputs(tmp_path)
    config.write_text(json.dumps(dict(data, measure_gaze_holds=True)))
    assert input_files(config)["measure_gaze_holds"] is True
    for value in (1, None, "poses.npz", [[0, 12, [10, 0]]]):
        config.write_text(json.dumps(dict(data, measure_gaze_holds=value)))
        with pytest.raises(ValueError, match="true or false"):
            input_files(config)


def test_optional_anatomical_units_preserve_the_original_sfm_file(tmp_path):
    config, data = inputs(tmp_path)
    config.write_text(json.dumps(dict(data, normalize_head_frame=True)))
    plan = steps(input_files(config))
    assert "--normalize-head-frame" in plan["subject"]
    assert "cameras/scene.npz" in plan["subject"]
    for stage in ("cloud", "attach"):
        assert "capture/scene.npz" in plan[stage]
    config.write_text(json.dumps(dict(data, normalize_head_frame="subject.npz")))
    with pytest.raises(ValueError, match="true or false"):
        input_files(config)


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
    assert order.index("solve") < order.index("lens") < order.index("observations")
    assert order.index("cloud") < order.index("lens") < order.index("prediction")
    assert order.index("attach") < order.index("prediction") < order.index("parent")
    assert order.index("prediction") < order.index("contact") < order.index("parent")
    assert "--predicted" in steps(data)["parent"]
    assert "--measured-closure" in steps(data)["parent"]
    assert "contact" in steps(data)["motion"]
    assert "--volume" in steps(data)["parent"]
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


def test_resume_rejects_legacy_tracker_even_with_identical_footage(tmp_path):
    config, _ = inputs(tmp_path)
    root = tmp_path / "run"
    initialize(root, input_files(config))
    (root / "capture").mkdir()
    for values in ({}, dict(preset="edge_xxs", refinement_steps=1),
                   dict(preset="vit_large", refinement_steps=0),
                   dict(preset="vit_large", refinement_steps=True)):
        np.savez(root / "capture/glr729_landmarks.npz", **values)
        with pytest.raises(ValueError, match="GLR ViT-Large"):
            run(config, root, start="prediction", through="prediction")
    raw = root / "raw.json"
    raw.write_text(json.dumps(dict(json.loads(raw.read_text()), horizontal="replacement.mp4")))
    with pytest.raises(ValueError, match="Raw manifest changed"):
        run(config, root, start="cameras", through="cameras")


def test_parent_pass_is_scoped_to_one_checkpoint(tmp_path, monkeypatch):
    import subprocess

    config, _ = inputs(tmp_path)
    root = tmp_path / "run"
    initialize(root, input_files(config))
    (root / "capture").mkdir()
    np.savez(root / "capture/glr729_landmarks.npz", preset="vit_large", refinement_steps=1)
    launched = []

    def record(cmd, **kwargs):
        launched.append(cmd)
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", record)
    for start, through, mode in (("cloud", "parent", "binding"), ("parent", None, "expression"),
                                 ("parent", "parent", "alter")):
        with pytest.raises(ValueError, match="parent"):
            run(config, root, start=start, through=through, parent_pass=mode)
    for mode in ("binding", "expression", None):
        run(config, root, start="parent", through="parent", parent_pass=mode)
    assert len(launched) == 3
    assert launched[0] == launched[2] + ["--binding-only"]
    assert launched[1] == launched[2] + ["--resume"]


def test_shared_appearance_reuses_each_preceding_actor_in_schedule_order(tmp_path):
    from gaussian_head_actor.raw.appearance import SCHEDULE
    from gaussian_head_actor.raw.pipeline import APPEARANCE_PASSES, appearance_command

    config, _ = inputs(tmp_path)
    full = steps(input_files(config))["appearance"]
    assert tuple(SCHEDULE) == APPEARANCE_PASSES
    previous = None
    for name in APPEARANCE_PASSES:
        cmd = appearance_command(full, name)
        assert cmd[-4:] == ["--start", name, "--through", name]
        if previous is None:
            assert cmd[:cmd.index("--out")] == full[:full.index("--out")]
        else:
            assert cmd[1:3] == [previous + "/actor.json", "capture.json"]
            assert "--parent" not in cmd and "--rest" not in cmd
        previous = cmd[cmd.index("--out") + 1]
    assert previous == "finish"
    with pytest.raises(ValueError, match="appearance"):
        run(config, tmp_path / "run", start="parent", through="appearance", appearance_pass="lens")


def test_raw_study_requires_distinct_footage_bound_to_subject(tmp_path):
    from gaussian_head_actor.raw.sweeps import sources

    config, _ = inputs(tmp_path)
    root = tmp_path / "run"
    initialize(root, input_files(config))
    (root / "field").mkdir()
    (root / "field/field.npz").write_bytes(b"rest")
    (root / "capture").mkdir()
    (root / "capture/subject.npz").write_bytes(b"subject")
    (root / "capture/tracks").mkdir()
    neutral = root / "capture/tracks/stereo4.npz"
    neutral.write_bytes(b"resting expression")
    take = tmp_path / "direct.mp4"
    take.write_bytes(b"e")
    with pytest.raises(ValueError, match="distinct"):
        sources(root, {"laugh": take})
    take.write_bytes(b"new study")
    with pytest.raises(ValueError, match="distinct"):
        sources(root, {"laugh": take, "high": take})
    with pytest.raises(ValueError, match="MP4"):
        sources(root, {"laugh": root / "field/field.npz"})
    _, first = sources(root, {"laugh": take})
    (root / "field/field.npz").write_bytes(b"other rest")
    _, second = sources(root, {"laugh": take})
    assert first["sha256"] == second["sha256"]
    assert first["rest_sha256"] != second["rest_sha256"]
    neutral.write_bytes(b"another resting expression")
    assert sources(root, {"laugh": take})[1] != second
