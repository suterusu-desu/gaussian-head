# SPDX-License-Identifier: MIT
"""Opt-in, subject-specific binocular calibration from an independent gaze recording."""


def configure(stage, *, chief_ray=False):
    from .archive import load
    from .runtime import Gaze

    data = load(stage.ctx.calibration["ocular"], stage.ctx, chief_ray=chief_ray)
    operator = Gaze(stage.net, data, chief_ray=chief_ray)
    operator.bind(stage)
    stage.net.ocular = operator
