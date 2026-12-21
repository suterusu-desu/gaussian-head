# SPDX-License-Identifier: MIT
"""Optional diagonal brow response on top of the measured chief-ray optics."""


def require_base(stage):
    if getattr(getattr(stage.net, "ocular", None), "refraction", None) is None:
        raise ValueError("Measured brow requires chief-ray ocular calibration")
    if getattr(getattr(stage.net, "quiet_brow", None), "gaze", None) is None or not hasattr(stage.net, "arc"):
        raise ValueError("Measured brow requires the elevated brow and cheek controls")


def configure(stage):
    from .archive import load
    from .runtime import Response

    require_base(stage)
    data = load(stage.ctx.calibration["measured_brow"], stage.ctx)
    response = Response(stage, data)
    response.set_material(data)
    stage.net.quiet_brow = response
    stage.net.ocular.brow = response
