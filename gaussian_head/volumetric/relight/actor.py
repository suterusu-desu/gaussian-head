"""A trained bound head and its capture, as the relighting stage sees them."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial import cKDTree

from ..base_rig import PART_CORNEA, PART_SKIN, quat_to_rotmat
from ..context import AssetContext, file_sha256
from ..raster import C0, ensure_gsplat, make_stage_cam
from .fit import Shot
from .frames import (
    barycentric,
    flattest_axis,
    longest_axis,
    measured_offsets,
    nearest_faces,
    rise,
    sunken,
    tangent_frames,
    tissue,
    vertex_normals,
)
from .light import Studio, studio_visibility
from .material import CORNEA, EYE, FLESH, HAIR, Material
from .render import Pose, colors_seen, core_disks, decode, rasterize


class Actor:
    """Frozen splats of a `stage1.pt`, with a shading frame and a tissue for each."""

    def __init__(self, config, field, checkpoint, device="cuda"):
        # The raw stages import the volumetric package.
        from ...raw.field_model import SurfHeadAvatar
        from ...raw.field_train import FittingRig

        ctx = AssetContext.from_json(config)
        ensure_gsplat(ctx.gsplat_cuda_dir)
        self.rig = FittingRig(replace(ctx, rest_mesh=Path(field)), device)
        self.identity = file_sha256(checkpoint)
        self.saved = torch.load(checkpoint, map_location=device, weights_only=True)
        with np.load(field) as arrays:
            volumetric = self.saved.get("volumetric", False)
            self.model = SurfHeadAvatar(self.rig, arrays, volumetric=volumetric)
        restore(self.model, self.saved)
        self.model.requires_grad_(False)
        self.device, self.background = self.model.bg.device, decode(self.model.bg)
        self.faces = self.rig.F
        self.zero = torch.zeros(383, device=device), torch.zeros(2, device=device)
        self._bind()

    @torch.no_grad()
    def _bind(self):
        m, rig = self.model, self.rig
        front = torch.eye(4, device=self.device)
        front[2, 3] = 1000.0
        x, q, s, o, *_ = m.forward_field(*self.zero, front, neutral_fast=True)
        rest, tri = rig.V_rest, self.faces[m.binding]
        self.color = decode((C0 * m.sh0[:, 0]).clamp(0.0, 1.0))
        wisp = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        wisp[m.hair_idx] = True
        ear = torch.as_tensor(rig.G["ears"][rig.F_np].any(1), device=x.device)
        ear = ear[m.binding]
        pictures = [self._portrait(yaw, 0) for yaw in range(0, 360, 30)]
        pictures += [self._portrait(0, pitch) for pitch in (-30, 30)]
        seen, shown = colors_seen(x, q, s, o, pictures)
        self.kind = tissue(m.part_id, x, rest[tri], seen, shown, ear, wisp)
        # Many splats blend in a pixel, and alone some have colors that never show.
        near = torch.minimum(torch.maximum(self.color, seen / 2), seen * 2)
        self.color = torch.where(shown[:, None] > 1.0, near, self.color)
        # The wet surface over an iris is the outer eye, which has its own triangles.
        eye = self.kind == EYE
        if eye.any():
            outer = np.flatnonzero(rig.tri_part_np == PART_CORNEA)
            near = nearest_faces(x[eye].cpu().numpy(), rig.T_c.cpu().numpy(), outer)
            tri = tri.clone()
            tri[eye] = self.faces[torch.as_tensor(near, device=x.device)]
        self.corners, self.bary = tri, barycentric(x, rest[tri])
        use = o > 0.05
        low, high = x[use].amin(0), x[use].amax(0)
        self.center = 0.5 * (low + high)
        self.radius = float((x[use] - self.center).norm(dim=1).max()) + 5.0
        # A solid core under the skin, away from thin parts and openings.
        faces = self.faces[rig.tri_part == PART_SKIN]
        normals = vertex_normals(rest, self.faces)
        flesh = torch.isin(self.kind, self.kind.new_tensor(FLESH))
        around = F.normalize(normals[faces].sum(1), dim=-1)
        depth = 3.0 + sunken(rest[faces].mean(1), around, x[flesh & (shown > 1.0)])
        middle = core_disks(rest, faces, normals, depth)[0]
        tree = cKDTree(rest.cpu().numpy())
        distance, near = tree.query(middle.cpu().numpy(), workers=-1)
        near = torch.as_tensor(near, device=x.device)
        inside = ((middle - rest[near]) * normals[near]).sum(1) < -1.5
        deep = torch.as_tensor(distance, device=x.device) > 2.0
        self.core_faces, self.core_depth = faces[inside & deep], depth[inside & deep]
        frame = tangent_frames(rest, self.faces, self.corners, self.bary)
        offset = measured_offsets(
            x, flattest_axis(quat_to_rotmat(q), s), o, self.kind, frame
        )
        smooth = (self.kind == HAIR) | (self.kind == EYE) | (self.kind == CORNEA)
        self.offset = torch.where(smooth[:, None], 0.0, offset)
        self.rise = torch.zeros_like(o)
        self.rise[flesh] = rise(x[flesh], frame[flesh, :, 2], shown[flesh])

    def _portrait(self, yaw, pitch, size=720):
        """The resting head under the studio light in linear color, with its camera."""
        W, K = make_stage_cam(yaw, pitch, size, device=self.device)
        options = {"res": size, "distloss": False, "absgrad": False}
        picture = self.model.render(*self.zero, W, K, neutral_fast=True, **options)
        return decode(picture["rgb"].clamp(0.0, 1.0)), W, K

    def material(self):
        return Material(
            self.kind, self.corners.int(), self.bary, len(self.rig.V_rest), self.offset
        )

    @torch.no_grad()
    def pose(self, expression, gaze, W, rest=False):
        """Splats and frames for one expression. Only the iris depends on the camera."""
        x, q, s, o, _, vertices, _ = self.model.forward_field(
            expression, gaze, W, neutral_fast=rest
        )
        frame = tangent_frames(vertices, self.faces, self.corners, self.bary)
        normals = vertex_normals(vertices, self.faces)
        return Pose(
            x=x,
            q=q,
            s=s,
            # The learned cornea splats are the studio's own highlights. The coat of
            # the eye behind them takes their place.
            o=torch.where(self.kind == CORNEA, 0.0, o),
            frame=frame,
            axis=longest_axis(quat_to_rotmat(q), s),
            hair=self.kind == HAIR,
            normal=frame[:, :, 2],
            center=self.center,
            radius=self.radius,
            core=core_disks(vertices, self.core_faces, normals, self.core_depth),
            rise=self.rise,
        )

    def resting(self, W=None):
        W = torch.eye(4, device=self.device) if W is None else W
        return self.pose(*self.zero, W, rest=True)


def restore(model, saved):
    """Put a saved binding pass into a model made from the same field."""
    device = model.binding.device
    for name in ("mu_local", "q_local", "log_s_local", "op_logit", "sh0", "shN"):
        value = saved["model"][name].clone().to(device)
        setattr(model, name, torch.nn.Parameter(value))
    model.binding = saved["binding"].to(device)
    model.part_id = saved["part_id"].to(device)
    for name in ("vis_ema", "mu_init", "ls_init", "sh0_init"):
        setattr(model, name, saved["model"][name].to(device))
    model.load_state_dict(saved["model"], strict=True)
    model.rebuild_index_buffers()


class Capture:
    """Registered photographs of the resting head and the three held expressions.

    Clip 0 is the level orbit, 1 the vertical one, 2 to 4 the sweeps around closed
    eyes, a grin and an open vowel. Views kept for checks are never sampled.
    """

    SHARE = (0.5, 0.25, 0.25)

    def __init__(self, actor, folder, seed=0):
        from ...raw.field_train import DatasetBank

        # The poses must come from the source that the checkpoint was trained with.
        source = {
            "predicted": actor.saved.get("predicted", False),
            "closure": actor.saved.get("closure_hash") is not None,
        }
        self.actor = actor
        self.bank = DatasetBank(Path(folder), actor.device, **source)
        self.rng = np.random.default_rng(seed)
        ids = self.bank.neutral_ids
        self.clips = [ids[ids < 240], ids[ids >= 240]]
        self.clips += [self.bank.stereo[k]["valid"] for k in (1, 2, 3)]
        every = self.clips[0][:: max(1, len(self.clips[0]) // 12)]
        self.cameras = [self.bank.W_neu[j] for j in every]

    def drive(self, pose):
        """Expression and gaze of a pose: 0 at rest, 1 to 3 for the sweeps."""
        if pose == 0:
            return self.actor.zero
        saved = self.actor.saved
        return tuple(
            saved[k][pose].to(self.actor.device) for k in ("stereo_e", "stereo_g")
        )

    def poses(self, studio, log=print):
        """Each pose with what its splats see of the studio map."""
        found = []
        for k in range(4):
            W = self.bank.W_neu[0]
            pose = self.actor.pose(*self.drive(k), W, rest=k == 0)
            seen = studio_visibility(pose, studio.grid, rasterize)
            found.append((pose, seen))
            log(
                f"pose {k}: mean share of the studio in view {float(seen.shade.mean()):.3f}"
            )
        return found

    def shot(self, clip, j):
        bank, j = self.bank, int(j)
        pose = max(0, clip - 1)
        if pose == 0:
            W, K, photo = bank.W_neu[j], bank.K_neu[j], bank.main[1152 + j]
        else:
            s = bank.stereo[pose]
            K = s["K"] if s["K"].ndim == 2 else s["K"][j]
            W, photo = s["W"][j], s["raw"][j]
        photo = torch.as_tensor(np.array(photo), device=self.actor.device).float() / 255
        view = self.actor.pose(*self.drive(pose), W, rest=pose == 0)
        return Shot(pose, clip, view, W, K, photo)

    def sample(self, step):
        kind = self.rng.choice(3, p=self.SHARE)
        clip = kind if kind < 2 else 2 + self.rng.integers(3)
        return self.shot(clip, self.rng.choice(self.clips[clip]))


def make_studio(actor, frame="camera", cells=128):
    return Studio.even(frame, 5, cells, actor.device)
