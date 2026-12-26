from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gaussian_head_actor.raw.finish import difference, merge
from gaussian_head_actor.raw.playback import confidence, rows


def test_two_fits_cannot_silently_reset_parent_or_each_other():
    before = {"bias": torch.tensor([1.0]), "keep": torch.ones(3)}
    state = {**before, "bias": torch.tensor([2.0]), "new": torch.zeros(4)}
    delta = difference(before, state)
    assert set(delta) == {"bias", "new"}
    state["bias"].zero_()
    assert delta["bias"].item() == 2.0
    model, patch = {"scatter": 1}, {}
    merge(model, patch, delta, {"sky": True}, {"scatter": 1})
    merge(model, patch, {}, {"cavity": True}, {"hair_sh": {"count": 10}})
    assert model["extensions"] == {"cavity": True, "sky": True}
    with pytest.raises(ValueError, match="Conflicting"):
        merge(model, patch, delta, {}, {})
    with pytest.raises(ValueError, match="Conflicting"):
        merge(model, patch, {}, {"sky": False}, {})
    with pytest.raises(ValueError, match="Conflicting"):
        merge(model, patch, {}, {}, {"scatter": 2})
    with pytest.raises(ValueError, match="Invalid"):
        difference(before, {**before, "bad": torch.tensor(float("nan"))})
    with pytest.raises(ValueError, match="Lost"):
        difference(before, {"bias": torch.tensor([2.0])})


def test_delta_compares_detached_cpu_values_before_recording_changes():
    class Fitted:
        def __init__(self, value):
            self.value = torch.tensor([value], requires_grad=True)

        def detach(self):
            return self

        def cpu(self):
            return self.value.detach()

    before = {"bias": torch.ones(1), "keep": torch.ones(1)}
    delta = difference(before, {"bias": Fitted(2.0), "keep": Fitted(1.0)})
    assert set(delta) == {"bias"}
    assert delta["bias"].device.type == "cpu" and not delta["bias"].requires_grad
    assert delta["bias"].item() == 2.0


def test_lid_marker_blocks():
    data = np.arange(36.0).reshape(3, 2, 6)
    x = np.arange(18.0).reshape(3, 6)
    np.testing.assert_allclose(rows(data) @ x.ravel(), np.einsum("ijk,ik->ij", data, x).ravel())


def test_motion_calibration_stream_owns_preceding_frame():
    arc = np.column_stack([np.linspace(260.0, 300.0, 12), np.full(12, 200.0)])
    m = {"eye_xy": np.broadcast_to(arc, (5, 2, 2, 12, 2)), "eye_span": np.full((5, 2), 60.0)}
    src = np.zeros((5, 720, 720, 3), np.uint8)
    src[1:3] = 100
    seq = SimpleNamespace(dyn_size=5, group=np.array([0, 0, 0, 1, 1]), observed=m, image=src.__getitem__)

    def frames():
        buf = np.empty_like(src[0])
        for val in [0, 100, 0, 100, 100]:
            buf.fill(val)
            yield buf

    trust, score = confidence(seq, frames())
    np.testing.assert_array_equal(trust[:, 0], [0, 0, 1, 0, 0])
    assert score[3, 1] == 0 and score[2, 1] > 1
    with pytest.raises(ValueError, match="camera 0"):
        confidence(seq, iter([]))
    with pytest.raises(ValueError, match="camera 0"):
        confidence(seq, [src[0, 50:]])
