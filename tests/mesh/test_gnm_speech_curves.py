# SPDX-License-Identifier: MIT
import json

import numpy as np
import pytest

from gaussian_head.mesh.speech_curves import (
    ARKIT,
    CHANNELS,
    TONGUE,
    Curves,
    canonical,
    limit,
    read_curves,
    resample,
    to_gnm,
)


def pascal(name):
    return name[0].upper() + name[1:]


def curves(count=31, fps=30.0, **tracks):
    values = [np.broadcast_to(np.asarray(v, float), count) for v in tracks.values()]
    return Curves(np.arange(count) / fps, tuple(tracks), np.stack(values, 1))


def test_client_csv_with_index_column_and_prefixes(tmp_path):
    path = tmp_path / "animation_frames.csv"
    path.write_text(
        ",timeCode,blendShapes.JawOpen,blendShapes.TongueTipUp,blendShapes.HeadYaw\n"
        "0,0.0,0.1,0.0,0.0\n1,0.0333,0.4,0.5,0.0\n2,0.0667,1.2,0.2,0.0\n"
    )
    data = read_curves(path)
    assert data.names == ("jawOpen", "tongueTipUp", "headYaw")
    np.testing.assert_allclose(data.weights[:, 0], [0.1, 0.4, 1.2])
    assert abs(data.fps - 30) < 0.1


def test_omniverse_json_and_frame_list_agree(tmp_path):
    names = ["jawOpen", "eyeBlink_L"]
    rows = [[0.0, 0.0], [0.5, 1.0], [0.25, 0.0]]
    one, two = tmp_path / "a.json", tmp_path / "b.json"
    one.write_text(
        json.dumps(
            {"exportFps": 30, "numFrames": 3, "facsNames": names, "weightMat": rows}
        )
    )
    two.write_text(
        json.dumps(
            [
                {"timeCode": k / 30, "blendShapes": dict(zip(names, row, strict=True))}
                for k, row in enumerate(rows)
            ]
        )
    )
    a, b = read_curves(one), read_curves(two)
    assert a.names == b.names == ("jawOpen", "eyeBlinkLeft")
    np.testing.assert_allclose(a.weights, b.weights)
    np.testing.assert_allclose(a.times, b.times)


@pytest.mark.parametrize(
    "text",
    [
        "timeCode,JawOpen\n",
        "JawOpen\n0.1\n",
        "timeCode,JawOpen\n0,x\n",
        "timeCode,JawOpen\n0,0.1,3\n",
        "timeCode,NotAShape\n0,0.1\n",
        "timeCode,JawOpen,jawOpen\n0,0.1,0.2\n",
        "timeCode,JawOpen\n0,0.1\n0,0.2\n",
        "timeCode,JawOpen\n0,nan\n",
    ],
)
def test_malformed_tables_are_refused(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(ValueError):
        read_curves(path)


def test_names_are_recognised_in_every_common_spelling():
    for text in ("MouthSmileLeft", "mouthSmile_L", "mouth_smile_left"):
        assert canonical(text) == "mouthSmileLeft"
    assert canonical("blendShapes.JawOpen") == "jawOpen"


def test_the_map_covers_all_sources_and_only_uses_real_channels():
    assert len(ARKIT) == 52 and len(TONGUE) == 16
    assert len(set(CHANNELS)) == len(CHANNELS) == 64
    # Left stays left for every sided shape except looking across the nose.
    for name, row in ARKIT.items():
        if name.endswith("Left") and "Look" not in name and row[0][0][-2] == "_":
            assert row[0][0].endswith("_l")


def test_overshoot_is_clamped_and_wrong_units_are_refused():
    clean, report = limit(curves(jawOpen=1.2, eyeBlinkLeft=-0.01))
    assert clean.weights.max() == 1 and clean.weights.min() == 0
    assert set(report) == {"jawOpen", "eyeBlinkLeft"}
    with pytest.raises(ValueError):
        limit(curves(jawOpen=60.0))


def test_resampling_never_overshoots_and_keeps_a_one_frame_blink():
    blink = np.zeros(31)
    blink[17] = 1
    data = curves(jawOpen=np.linspace(0, 1, 31) ** 2, eyeBlinkLeft=blink)
    for fps in (24, 25, 30, 60):
        out = resample(data, fps)
        assert out.weights.min() >= 0 and out.weights.max() <= 1
        assert (np.diff(out.weights[:, 0]) >= -1e-12).all()
        assert out.weights[:, 1].max() == 1
        np.testing.assert_allclose(np.diff(out.times), 1 / fps)
    np.testing.assert_allclose(resample(data, 30).weights, data.weights, atol=1e-9)


def test_lips_can_only_close_what_the_jaw_opened():
    data = curves(jawOpen=np.linspace(0, 1, 31), mouthClose=0.5)
    out = to_gnm(data)
    jaw = out.weights[:, out.channels.index("jaw_drop")]
    lips = out.weights[:, out.channels.index("lips_toward")]
    assert (lips <= jaw + 1e-12).all()
    assert lips[-1] == pytest.approx(0.5)
    assert out.report["limited"]["lips_toward"] == pytest.approx(0.5)


def test_tongue_waits_for_the_jaw_and_unmatched_shapes_are_reported():
    shut = to_gnm(curves(tongueOut=1.0, tongueTipUp=1.0, tongueWide=0.7))
    row = shut.frame(0)
    assert "tongue_out" not in row and row["tongue_up"] == pytest.approx(0.2)
    assert shut.report["not_reproduced"] == {"tongueWide": 0.7}
    wide = to_gnm(curves(jawOpen=0.8, tongueOut=1.0, tongueTipUp=1.0)).frame(0)
    assert wide["tongue_out"] == 1 and wide["tongue_up"] == pytest.approx(0.6)


def test_gaze_uses_the_persons_own_sides():
    out = to_gnm(curves(eyeLookOutLeft=1.0, eyeLookInRight=1.0, eyeLookUpLeft=0.5))
    np.testing.assert_allclose(out.gaze[0], [[30, 12.5], [30, 0]])


def test_rest_curves_give_a_rest_face_and_order_follows_the_rig(tmp_path):
    names = tuple(reversed(CHANNELS)) + ("lip_tightener_l", "lip_tightener_r")
    still = to_gnm(curves(**dict.fromkeys(ARKIT, 0.0)))
    assert not still.matrix(names).any() and not still.gaze.any()
    assert still.frame(3) == {} and still.report["absent"] == []
    moving = to_gnm(curves(jawOpen=0.4)).matrix(names)
    assert moving[0, names.index("jaw_drop")] == pytest.approx(0.4)
    assert np.count_nonzero(moving[0]) == 1
    with pytest.raises(ValueError):
        still.matrix(names[1:])
    still.save(tmp_path / "clip.npz")
    with np.load(tmp_path / "clip.npz", allow_pickle=False) as saved:
        assert saved["weights"].shape == (31, 64)
