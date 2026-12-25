# SPDX-License-Identifier: MIT
"""A bounded tongue-tip proposal for excessive lower gingival exposure.

Use the neutral L2 mesh *after* the initial oral bind. Calibrate the strength
with oral_bind.calibrate on its corresponding open jaw. Add the resulting
capture-space vector once to all poses and check the final assemblies for
intersections, including independent tongue controls.
"""

import numpy as np

from .projection import ramp


def capture_delta(frame, center, unit, base, strength):
    """Return one static correction in mm in the registered adult dental frame."""
    if not (0 <= strength <= 1 and np.isfinite(unit) and unit > 0):
        raise ValueError("Invalid tongue bind scale or strength")
    active = base.group("tongue") > 0.5
    if not active.any() or np.any(base.tile[active] != 1007):
        raise ValueError("Expected tongue vertices on the tongue tile")
    local = (frame.upright(base.vertices[active]) - center) / unit
    if not np.isfinite(local).all():
        raise ValueError("Nonfinite tongue coordinates")

    # In dental units the front is negative Z and down is positive Y.
    # Keep the dorsum, posterior root and floor anchored. The anterior
    # underside spreads laterally and rounds down and forward into the gap.
    x, y, z = local.T
    anterior = ramp((-z - 14) / 14)
    underside = ramp((y + 2.5) / 3.5) * ramp((10 - y) / 6)
    weight = anterior * underside
    motion = np.column_stack((0.16 * x * weight, 1.5 * weight, -1.5 * weight))
    delta = np.zeros_like(base.vertices, dtype=float)
    delta[active] = motion @ frame.upright_axes.T * (unit * strength)
    return delta
