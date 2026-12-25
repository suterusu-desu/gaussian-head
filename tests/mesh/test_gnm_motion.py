"""Synthetic timeline, exposure and decoded frame checks."""

import numpy as np
import pytest
from PIL import Image

from gaussian_head.mesh import motion
from gaussian_head.mesh.rig import sequences, timeline


def test_readback_requires_the_actual_held_sequence(tmp_path):
    path = tmp_path / "motion.csv"
    timeline(path)
    rows = sequences()
    names = [t.name for steps in rows.values() for t in steps]
    verify = {
        "audit": {
            "frame_count": len(names),
            "timeline": names,
            "poses": dict.fromkeys(names),
        }
    }
    assert motion.verified_sequence(path, verify) == rows
    names[5] = "blink75"
    with pytest.raises(ValueError, match="reopened"):
        motion.verified_sequence(path, verify)
    names[5] = "blink"
    raw = path.read_text(encoding="utf8")
    path.write_text(raw.replace("0.7,0.7,0", "0.5,0.7,0", 1), encoding="utf8")
    with pytest.raises(ValueError, match="controls"):
        motion.verified_sequence(path, verify)


def test_motion_windows_are_fixed_and_always_inside_the_sensor():
    for name, views in motion.WINDOWS.items():
        assert set(views) == set(motion.VIEWS[name])
        for a, b, c, d in views.values():
            assert 0 <= a < c <= 2048 and 0 <= b < d <= 2048
            assert (c - a, d - b) == (768, 416)
    for clip, sequence in sequences().items():
        assert all(motion.title(t, clip) for t in sequence)


def test_review_film_duration_and_pose_order(monkeypatch, tmp_path):
    import av

    if "libvpx-vp9" not in av.codecs_available:
        pytest.skip("The optional VP9 encoder is missing from the linked FFmpeg")
    colors = {"blink": 220, "neutral": 50}

    def render(folder, clip, take):
        return Image.new("RGB", (2048, 1152), (colors[take.name], 40, 55))

    monkeypatch.setattr(motion, "render_frame", render)
    takes = sequences()["blink"]
    short = {"blink": [takes[0], takes[4], takes[5], takes[-1]]}
    report = motion.save_film(tmp_path, tmp_path, short)
    assert [x["pose"] for x in report["frames"]] == [
        "neutral",
        "blink",
        "blink",
        "neutral",
    ]
    with av.open(str(tmp_path / "motion.webm")) as movie:
        red = [
            frame.to_ndarray(format="rgb24")[100, 100, 0]
            for frame in movie.decode(video=0)
        ]
    np.testing.assert_allclose(red, [50, 220, 220, 50], atol=5)
