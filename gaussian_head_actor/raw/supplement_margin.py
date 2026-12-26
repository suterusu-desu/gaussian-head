"""Fit the two physical lid margins without changing the camera or lower face."""

from gaussian_head_actor.limits import FACE_LIMIT
import numpy as np
from scipy.optimize import minimize

from .aperture import _gram, _interpolate, _project, measured_width
from .precision import BROWS


def robust_step(prior, terms, contacts, seed):
    if not terms:
        return np.zeros_like(seed)
    A, target, weight = (np.concatenate(rows) for rows in zip(*terms))
    G, gap = (np.concatenate(rows) for rows in zip(*contacts))

    def objective(delta):
        residual = A @ delta - target
        penalty = np.sqrt(1.0 + (residual / .55)**2)
        normal = prior @ delta
        crossing = np.minimum(gap + G @ delta - .075, 0)
        cost = .5 * (delta @ normal + crossing @ crossing) + .55**2 * (weight @ (penalty - 1))
        grad = normal + A.T @ (weight * residual / penalty) + G.T @ crossing
        return cost, grad

    # Clipping an unconstrained step loses contact whenever one muscle saturates.
    # Solve inside the actual control limits and redistribute the remaining load.
    fit = minimize(objective, np.zeros_like(seed, dtype=float), method="L-BFGS-B", jac=True,
                   bounds=np.column_stack((-FACE_LIMIT - seed, FACE_LIMIT - seed)),
                   options=dict(maxiter=150, ftol=1e-10, gtol=1e-6))
    if fit.status not in (0, 1) or not np.isfinite(fit.x).all():
        raise ValueError(f"Unstable supplemental lid solve: {fit.message}")
    return fit.x


def closure_flags(quality, width):
    """Don't mistake a narrow slit or a dark iris for a sealed lid.

    GLR reports signed tissue separation, corrected for foreshortening.
    A reversed pair indicates contact. Ambiguous disagreements get no
    photometric margin weight, preserving the measured expression.
    """
    measured = quality[..., 2] > 0
    closed = (measured & (width <= 1.2)) | (width < 0.25)
    result = quality.copy()
    result[..., 2] = closed
    result[..., 3] *= measured == closed
    return result


class Margins:
    """Use the two v4 margin curves, with priors on off-eye skin and brow motion."""

    def __init__(self, rig):
        groups = rig.G
        lid = groups["eyelid_keepabove"]
        self.sides = [lid & groups[k] for k in ("right", "left")]
        upper = rig.B_exp_np[:200].transpose(1, 2, 0)
        brow = np.logical_or.reduce([groups[name] for name in BROWS])
        skin = groups["skin_exterior"] & ~(groups["eye_sockets"] | lid) & (rig.V_rest_np[:, 2] < -35)
        self.prior = (.28 * np.eye(200) / 200 + .5 * _gram(upper[skin])
                      + 1.15 * _gram(upper[brow]) + .025 * _gram(upper[lid]))
        self.curves = []
        for pair in rig.eye_rims:
            rows = []
            for ids in pair:
                idx = ids[2:-2]
                if np.any(rig.W_lbs_np[2:, idx] > 1e-6):
                    raise ValueError("Unexpected ocular rotation on skin margins")
                rows.append((rig.V_rest_np[idx], rig.B_exp_np[:, idx], upper[idx]))
            self.curves.append(rows)

    def fit(self, seed, cameras, yaw, edges, quality, glr_mm):
        prior = self.prior.copy()
        terms, contacts = [], []
        for side, pair in enumerate(self.curves):
            arcs = [(v + np.einsum("k,kij->ij", seed, b), d) for v, b, d in pair]
            lo = max(v[:, 0].min() for v, d in arcs)
            hi = min(v[:, 0].max() for v, d in arcs)
            axis = lo + np.linspace(.18, .82, 14) * (hi - lo)
            (u, bu), (l, bl) = [_interpolate(v, d, axis) for v, d in arcs]
            gap_jac, gap = bl[:, 1] - bu[:, 1], l[:, 1] - u[:, 1]
            contacts.append((gap_jac, gap))

            Q = quality[:, side]
            cos = np.cos(np.deg2rad(yaw))
            estimate = glr_mm[:, side]
            supported = np.isfinite(estimate) & (np.abs(yaw) < 38) & (Q[:, 3] > .15)
            weight = Q[:, 3] * cos**4 / max(1, supported.sum())
            if not supported.any():
                prior += _gram(np.concatenate([bu, bl]))
                continue
            for i in np.flatnonzero(supported):
                line_only = bool(Q[i, 2])
                # Align to the aperture as a pair. Leave room for rendered
                # lash and tear-line footprints, as in the primary fit.
                target = .14 + max(estimate[i] - .65, 0.0)
                offsets = (-.12 - target / 2, -.12 + target / 2) if line_only else (-.35, .45)
                for k, (v, d) in enumerate(((u, bu), (l, bl))):
                    uv, J, scale = _project(v, d, cameras[i])
                    x, y = edges[i, side, k].T
                    diff = (np.interp(uv[:, 0], x, y) - uv[:, 1]) / scale + offsets[k]
                    visible = (uv[:, 0] >= x[0]) & (uv[:, 0] <= x[-1])
                    w = visible * weight[i] * np.clip((3.4 - abs(diff)) / 1.2, 0, 1)
                    terms.append((J[:, 1] / scale, diff, w / len(axis)))
                if line_only:
                    terms.append((gap_jac, target - gap, np.full(len(axis), 5 * weight[i] / len(axis))))
        return seed[:200] + robust_step(prior, terms, contacts, seed[:200])

    def widths(self, lm, xy, yaw):
        widths = np.stack([measured_width(xy, group[lm]) for group in self.sides], axis=1)
        return widths * np.cos(np.deg2rad(yaw[:, None]))

    def apply(self, result, edges, quality, K, glr_mm, orbit):
        """One train-only solve per held expression. Independent rows for moving shots."""
        cameras = K @ result["W"][:, :3]
        e = result["e"].copy()
        groups = [np.flatnonzero(result["train"])] if orbit else np.arange(len(e))[:, None]
        for idx in groups:
            eye = self.fit(e[idx[0]], cameras[idx], result["yaw"][idx], edges[idx], quality[idx], glr_mm[idx])
            if orbit:
                e[:, :200] = eye
            else:
                e[idx, :200] = eye
        return e
