"""Fit a calibrated, expression-dependent parent for volumetric rest training."""
from __future__ import annotations
import json
import time
from dataclasses import replace
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F_nn
from scipy.spatial import cKDTree

from ..volumetric.base_rig import (
    OfficialGNMRig, quat_to_rotmat, PART_HAIR, PART_LIP_LOWER, PART_LIP_UPPER, PART_MOUTH_SOCK, PART_SKIN, PART_TONGUE,
)
from ..volumetric.context import file_sha256
from ..volumetric.raster import ensure_gsplat
from ..volumetric.train.backing import local_plate, plate_color, soft_matte
from ..volumetric.train.data import SplitSpec
from ..volumetric.train.error_volume import ErrorGuide, ErrorVolume
from ..volumetric.train.losses import (
    PLAIN, FeatureLoss, ViewGate, build_glr_landmark_weights, fullres_dssim, glr729_reprojection_loss,
    hold_views, matte_loss, over_backdrop, random_backdrop, sobel_edge_loss,
)
from ..volumetric.train.normal_axis import axis_loss, camera_visibility, neighbor_graph
from .field_model import SurfHeadAvatar
from .field_delta import BlockDiagonalDeltas
from .field_densify import BindingDensifier
from .precision import sensor_sigmas
from .prediction import capture_offsets

class FittingRig(OfficialGNMRig):
    """Differentiable lid and lip clearance penalties for pose fitting."""
    def eyeball_collision_loss(self, V_world: torch.Tensor) -> torch.Tensor:
        """
        Official Google GNM eyeball-eyelid non-intersection loss (mm^2) on eyelid_keepabove
        against the exact two-sphere sclera + corneal bulge surface.
        """
        loss = V_world.new_tensor(0.0)
        for side in ('right', 'left'):
            ka = self.eyelid_keepabove[side]
            if len(ka) > 0:
                _, dist, surf_r = self._two_sphere_surface_offsets(V_world, side, ka)
                pen = F_nn.relu(surf_r + 0.50 - dist)
                loss = loss + pen.square().mean()
        return loss

    def sticky_lips_loss(self, V_world: torch.Tensor, gap_mm: float = 1.5) -> torch.Tensor:
        """
        Official Google GNM 5x19 bidirectional sticky_lips cosine ramp penalty (sticky_lips.py):
        Penalizes unnatural tiny lip gaps in (0, 1.5 mm) while exerting ZERO force when lips are open (> 1.5 mm)!
        """
        up = V_world[self.sticky_up]  # (95, 3)
        lo = V_world[self.sticky_lo]  # (95, 3)
        d_mat = torch.cdist(up, lo)   # (95, 95)
        d_u2l = d_mat.min(dim=1).values
        d_l2u = d_mat.min(dim=0).values
        t_u = (d_u2l / gap_mm).clamp(0.0, 1.0)
        t_l = (d_l2u / gap_mm).clamp(0.0, 1.0)
        return 0.25 * ((1.0 - torch.cos(t_u * torch.pi)).mean() + (1.0 - torch.cos(t_l * torch.pi)).mean())
def photo_loss(pred: torch.Tensor, target: torch.Tensor, roi_slice=None) -> torch.Tensor:
    l_rgb = 0.8 * (pred - target).abs().mean() + 0.2 * fullres_dssim(pred, target)
    if roi_slice is not None:
        ys, xs = roi_slice
        pr, tr = pred[ys, xs], target[ys, xs]
        l_roi = 0.8 * (pr - tr).abs().mean() + 0.2 * fullres_dssim(pr, tr) + 0.08 * sobel_edge_loss(pr, tr)
        return 0.65 * l_rgb + 0.35 * l_roi
    return l_rgb + 0.04 * sobel_edge_loss(pred, target)

def view_loss(out, target, roi, background, matte=None, refinement=PLAIN, features=None):
    """Photometric loss of one view, on a random backdrop where the photograph's coverage is known."""
    pred, loss = out['rgb'], 0.
    if matte is not None:
        coverage, trust = matte
        alpha = out['alpha'][..., None]
        loss = refinement.backdrop * matte_loss(alpha, coverage, trust)
        new = random_backdrop(background, trust)
        pred, target = over_backdrop(pred, alpha, background, new), over_backdrop(target, coverage, background, new)
    if features is not None:
        loss = loss + refinement.perceptual * features(pred, target)
    return loss + photo_loss(pred, target, roi)

def make_roi_box(xy_478: np.ndarray, mode: str, res: int = 720):
    """Build clean tight eye or mouth crop slice from MediaPipe 478 landmarks."""
    # Eye indices (33,133,159,145,362,263,386,374) / Mouth indices (61,291,0,17,13,14)
    if mode == 'eye':
        pts = xy_478[[33, 133, 159, 145, 362, 263, 386, 374, 70, 300]]
        pad_x, pad_y = 48, 44
    elif mode == 'mouth':
        pts = xy_478[[61, 291, 0, 17, 13, 14, 37, 267, 84, 314]]
        pad_x, pad_y = 52, 48
    else:
        pts = xy_478[[33, 263, 61, 291, 10, 152]]
        pad_x, pad_y = 40, 40
    if not np.isfinite(pts).all():
        return None
    x0 = int(max(0, np.floor(pts[:, 0].min()) - pad_x))
    x1 = int(min(res, np.ceil(pts[:, 0].max()) + pad_x))
    y0 = int(max(0, np.floor(pts[:, 1].min()) - pad_y))
    y1 = int(min(res, np.ceil(pts[:, 1].max()) + pad_y))
    if (x1 - x0) < 32 or (y1 - y0) < 32:
        return None
    return (slice(y0, y1), slice(x0, x1))

class DatasetBank:
    """Neutral, held and dynamic capture arrays with validation frames excluded."""

    def __init__(self, data:Path,device='cuda', *, predicted=False, closure=False):
        if closure and not predicted:
            raise ValueError("Measured closure requires GNM Prediction poses")
        self.closure_hash = file_sha256(data / "tracks/closure.npz") if closure else None
        self.contact_rows = {}
        self.data = Path(data)
        if closure:
            with np.load(data / "tracks/closure.npz") as contact:
                self.contact_rows = {int(row): j for j, row in enumerate(contact["frames"])}
        self.predicted = predicted
        self.dev = torch.device(device)
        split=SplitSpec()
        self.neutral_ids=split.neutral_train()
        self.dyn_check=split.dyn_check()
        self.dyn_ids=np.flatnonzero(~self.dyn_check)
        self.take_ends=np.array(split.segments)[:,1]
        with np.load(data/'scene.npz') as scene:
            W,K=scene['W'],scene['K']
        if K.ndim==2:
            K=np.tile(K,(len(W),1,1))
        self.main = np.load(data / 'training.npy', 'r')  # (1152 + 361, 720, 720, 3)
        self.photos = {k: np.load(data / name, 'r') for k, name in
                       [(5, 'neutral.npy'), *((k, f'raw{k}.npy') for k in (1, 2, 3, 4))] if (data / name).is_file()}
        self.xy_dyn = np.load(data / 'features.npz')['xy']
        self.full_head = (data / 'full_head.json').is_file()
        if self.full_head:
            from .performance import performance

            selected = performance(self.xy_dyn, split)
            self.macro_ids = selected["oral"]
            self.key_ids = selected["eyes"]
            self.anchors = np.r_[selected["grin"], selected["vowel"]]
            self.mouth_frames = set(self.macro_ids)
            self.eye_frames = set(self.key_ids)
        else:
            self.macro_ids=self.dyn_ids[self.dyn_ids>=912]
            self.key_ids=self.dyn_ids[(self.dyn_ids>=912)|((self.dyn_ids>=192)&(self.dyn_ids<432)&(self.dyn_ids%2==0))]
        al = np.load(data / 'aligned.npz')
        self.W_neu = torch.as_tensor(W, dtype=torch.float32, device=self.dev)
        self.K_neu = torch.as_tensor(K, dtype=torch.float32, device=self.dev)
        self.W_dyn = torch.as_tensor(al['W'], dtype=torch.float32, device=self.dev)
        self.K_dyn = torch.as_tensor(al['K'] if 'K' in al else K[0],dtype=torch.float32,device=self.dev)
        if self.K_dyn.ndim==2:
            self.K_dyn = self.K_dyn.expand(len(self.W_dyn),3,3)
        if self.main.shape != (1513,720,720,3) or self.main.dtype!=np.uint8 or len(W)!=361 or len(self.W_dyn)!=1152:
            raise ValueError('Expected 1152 moving and 361 neutral 720px RGB frames with matching cameras')

        if predicted:
            from .parent_pose import predicted_poses
            performance, holds = predicted_poses(data, closure=closure)
            print("Initializing all 5 performances and 4 studies from GNM Prediction v4", flush=True)
        else:
            performance = np.column_stack([al['e'], al['look']])
        self.e_dyn_init = torch.as_tensor(performance[:, :383], dtype=torch.float32, device=self.dev).contiguous()
        self.g_dyn_init = torch.as_tensor(performance[:, 383:], dtype=torch.float32, device=self.dev).contiguous()
        self.e_dyn = torch.nn.Parameter(self.e_dyn_init.clone())
        self.g_dyn = torch.nn.Parameter(self.g_dyn_init.clone())

        # 4 stereo takes (1=closed lids, 2=grin, 3=AA, 4=gaze holds)
        self.stereo = {}
        self.stereo_e = {}
        self.stereo_g = {}
        self.stereo_e_init = {}
        self.stereo_g_init = {}
        for k in (1, 2, 3, 4):
            f = np.load(data / f'fit{k}.npz')
            valid = split.stereo_train(np.flatnonzero(f['valid']))
            if not len(valid): raise ValueError(f'No valid training frames in fit{k}')
            raw = np.load(data / f'matte{k}.npy', 'r')
            if raw.shape!=(len(f["W"]),720,720,3) or raw.dtype!=np.uint8:
                raise ValueError(f'Stereo video and camera mismatch in fit{k}')
            self.stereo[k] = dict(
                W=torch.as_tensor(f['W'], dtype=torch.float32, device=self.dev),
                K=torch.as_tensor(f['K'], dtype=torch.float32, device=self.dev),
                valid=valid,
                raw=raw,
                xy=f['xy'],
            )
            u = holds[k] if predicted else f['u']
            if k in (1, 2, 3):
                e_i = torch.as_tensor(u[:383], dtype=torch.float32, device=self.dev)
                g_i = torch.as_tensor(u[383:], dtype=torch.float32, device=self.dev)
            else:
                e_i = torch.as_tensor(u[:, :383], dtype=torch.float32, device=self.dev)
                g_i = torch.as_tensor(u[:, 383:], dtype=torch.float32, device=self.dev)
            self.stereo_e_init[k] = e_i.clone()
            self.stereo_g_init[k] = g_i.clone()
            self.stereo_e[k] = torch.nn.Parameter(e_i.clone())
            self.stereo_g[k] = torch.nn.Parameter(g_i.clone())

        self.e_zero = torch.zeros(383, dtype=torch.float32, device=self.dev)
        self.g_zero = torch.zeros(2, dtype=torch.float32, device=self.dev)

        self.has_glr = False
        glr_path = data / 'glr729_landmarks.npz'
        if glr_path.exists():
            glr = np.load(glr_path)
            self.lm_idx = torch.as_tensor(glr['landmark_indices'], dtype=torch.long, device=self.dev)
            self.dyn_glr_xy = torch.as_tensor(glr['dyn_xy'], dtype=torch.float32, device=self.dev)
            sig = sensor_sigmas(glr['dyn_xy'], glr['dyn_sig'])
            self.dyn_glr_sig = torch.as_tensor(sig, dtype=torch.float32, device=self.dev)
            self.dyn_glr_ok = glr['dyn_ok']
            self.stereo_glr = {}
            for k in (1, 2, 3, 4):
                xy = glr[f'stereo{k}_xy']
                sig = sensor_sigmas(xy, glr[f'stereo{k}_sig'], padded=(data / f'native{k}.npy').is_file())
                self.stereo_glr[k] = (
                    torch.as_tensor(xy, dtype=torch.float32, device=self.dev),
                    torch.as_tensor(sig, dtype=torch.float32, device=self.dev),
                    glr[f'stereo{k}_ok'],
                )
            self.has_glr = True
            print(f'Loaded GLR-v4 729-pt landmarks: dyn_ok={int(self.dyn_glr_ok.sum())}/1152, '
                  + ', '.join(f's{k}={int(self.stereo_glr[k][2].sum())}' for k in (1, 2, 3, 4)), flush=True)

    def get_glr(self, k: int, idx: int):
        """Detected landmarks, their error, and where the detector sees a resting face relative to the mesh."""
        if not self.has_glr or k == 5:
            return None, None, None
        # One offset for each of the five takes and a last one for the studies.
        rest = self.glr_rest[-1 if k else int(np.searchsorted(self.take_ends, idx, side='right'))]
        if k == 0:
            if not self.dyn_glr_ok[idx]:
                return None, None, None
            return self.dyn_glr_xy[idx], self.dyn_glr_sig[idx], rest
        xy, sig, ok = self.stereo_glr[k]
        if idx >= len(ok) or not ok[idx]:
            return None, None, None
        return xy[idx], sig[idx], rest

    @torch.no_grad()
    def bind_closure(self, rig):
        """Measure on this rig what the poses are held to: detected landmarks and closed lids."""
        if self.has_glr:
            basis = rig.B_exp.reshape(383, -1, 3).cpu().numpy()
            self.glr_rest = torch.as_tensor(capture_offsets(self.data, rig.V_rest_np, basis),
                                            dtype=torch.float32, device=self.dev)
        if self.closure_hash is None:
            return
        vertices = rig.forward(self.stereo_e_init[1], self.stereo_g_init[1])[0]
        indices = np.concatenate([i[2:-2] for pair in rig.eye_rims for i in pair])
        self.margin = torch.as_tensor(indices, dtype=torch.long, device=self.dev)
        self.contact = vertices[self.margin].clone()
        if self.contact_rows:
            # These skin margins move only in the subject expression basis.
            basis = rig.B_exp.reshape(383, -1, 3)[:, self.margin].reshape(383, -1)
            motion = self.e_dyn_init[list(self.contact_rows)] @ basis
            self.moving_contact = rig.V_rest[self.margin] + motion.reshape(-1, len(indices), 3)

    def pose_params(self):
        params = [self.e_dyn, self.g_dyn]
        for k in (1, 2, 3, 4):
            params.extend([self.stereo_e[k], self.stereo_g[k]])
        return params

    def rig_reg(self, k: int, idx: int, vertices=None) -> torch.Tensor:
        if k == 5:
            return self.e_zero.new_tensor(0.0)
        if k == 0:
            l = 1e-3 * (self.e_dyn[idx] - self.e_dyn_init[idx]).square().mean()
            l = l + 5e-3 * (self.g_dyn[idx] - self.g_dyn_init[idx]).square().mean()
            if idx in self.contact_rows:
                measured = self.moving_contact[self.contact_rows[idx]]
                l = l + 0.009 * F_nn.smooth_l1_loss(vertices[self.margin], measured, beta=0.25)
            # Temporal smoothness if interior frame of same clip
            if 1 <= idx < len(self.e_dyn) - 1 and not self.dyn_check[idx-1:idx+2].any():
                # Avoid crossing take boundaries (192, 432, 672, 912)
                if idx not in (191, 192, 431, 432, 671, 672, 911, 912):
                    l = l + 3e-3 * (self.e_dyn[idx] - 0.5 * (self.e_dyn[idx - 1] + self.e_dyn[idx + 1])).square().mean()
            return l
        if k in (1, 2, 3):
            loss = 2e-4 * (self.stereo_e[k] - self.stereo_e_init[k]).square().mean() + 2e-4 * self.stereo_e[k].square().mean()
            if k == 1 and self.closure_hash is not None:
                # Prevent the open-eye appearance at initialization from
                # pulling both rims off the measured seam during optimization.
                loss = loss + 0.012 * F_nn.smooth_l1_loss(vertices[self.margin], self.contact, beta=0.25)
            return loss
        return 5e-4 * (self.stereo_e[4][idx] - self.stereo_e_init[4][idx]).square().mean() + 1e-3 * (self.stereo_g[4][idx] - self.stereo_g_init[4][idx]).square().mean()

    def get_sample(self, k: int, idx: int):
        if k==5 and idx not in self.neutral_ids or k==0 and self.dyn_check[idx] or k in self.stereo and idx not in self.stereo[k]['valid']:
            raise ValueError(f'Invalid or validation frame {k}/{idx}')
        if k == 5:
            img = torch.as_tensor(self.main[1152 + idx].copy(), dtype=torch.float32, device=self.dev) / 255.0
            return self.e_zero, self.g_zero, self.W_neu[idx], self.K_neu[idx], img, None
        if k == 0:
            img = torch.as_tensor(self.main[idx].copy(), dtype=torch.float32, device=self.dev) / 255.0
            mode = 'mouth' if (idx >= 912 and idx % 2 == 0) else 'face'
            if self.full_head:
                mode = 'mouth' if idx in self.mouth_frames else 'eye' if idx in self.eye_frames else 'face'
            roi = make_roi_box(self.xy_dyn[idx], mode)
            return self.e_dyn[idx], self.g_dyn[idx], self.W_dyn[idx], self.K_dyn[idx], img, roi
        st = self.stereo[k]
        img = torch.as_tensor(st['raw'][idx].copy(), dtype=torch.float32, device=self.dev) / 255.0
        roi = make_roi_box(st['xy'][idx], 'eye' if k in (1, 4) else 'mouth')
        K=st['K'] if st['K'].ndim==2 else st['K'][idx]
        if k in (1, 2, 3):
            return self.stereo_e[k], self.stereo_g[k], st['W'][idx], K, img, roi
        return self.stereo_e[4][idx], self.stereo_g[4][idx], st['W'][idx], K, img, roi

    def matte(self, k, idx, target, background):
        """Coverage of a view that was also stored over its original pale backdrop."""
        photo = self.photos.get(k)
        if photo is None or photo.shape[1:] != tuple(target.shape):
            return None
        try:
            plate = plate_color(photo[idx])
        except ValueError:
            return None
        photo, plate = (torch.as_tensor(np.array(v), dtype=torch.float32, device=self.dev) for v in (photo[idx], plate))
        photo = photo / 255.
        return soft_matte(target, photo, local_plate(target, photo, plate, background), background)[:2]

def load_stage1_into_model(model: SurfHeadAvatar, bank: DatasetBank, ckpt_path: Path):
    ckpt = torch.load(ckpt_path, map_location=model.rig.device, weights_only=True)
    if (ckpt.get("volumetric", False), ckpt.get("predicted", False)) != (model.volumetric, bank.predicted):
        raise ValueError("Resume with the same parent rasterizer and pose source as the binding pass")
    if ckpt.get("closure_hash") != bank.closure_hash:
        raise ValueError("Resume with the same measured closure as the binding pass")
    n_new = len(ckpt['binding'])
    if n_new != len(model.binding):
        for name in ('mu_local', 'q_local', 'log_s_local', 'op_logit', 'sh0', 'shN'):
            setattr(model, name, torch.nn.Parameter(ckpt['model'][name].clone().to(model.rig.device)))
        model.binding = ckpt['binding'].to(model.rig.device)
        model.part_id = ckpt['part_id'].to(model.rig.device)
        model.vis_ema = ckpt['model']['vis_ema'].to(model.rig.device)
        for buf_name in ('mu_init', 'ls_init', 'sh0_init'):
            if buf_name in ckpt['model']:
                setattr(model, buf_name, ckpt['model'][buf_name].to(model.rig.device))
    model.load_state_dict(ckpt['model'], strict=True)
    if hasattr(model, 'rebuild_index_buffers'):
        model.rebuild_index_buffers()
    with torch.no_grad():
        bank.e_dyn.copy_(ckpt['e_dyn'].to(bank.dev))
        bank.g_dyn.copy_(ckpt['g_dyn'].to(bank.dev))
        for k in (1, 2, 3, 4):
            bank.stereo_e[k].copy_(ckpt['stereo_e'][k].to(bank.dev))
            bank.stereo_g[k].copy_(ckpt['stereo_g'][k].to(bank.dev))
    print(f'Loaded {ckpt_path.name}: N={len(model.binding)} bound primitives', flush=True)

def _save(path,model,bank,deltas=None):
    ckpt = {
        'volumetric': model.volumetric,
        'predicted': bank.predicted,
        'closure_hash': bank.closure_hash,
        'model': model.state_dict(),
        'binding': model.binding.cpu(),
        'part_id': model.part_id.cpu(),
        'e_dyn': bank.e_dyn.detach().cpu(),
        'g_dyn': bank.g_dyn.detach().cpu(),
        'stereo_e': {k: bank.stereo_e[k].detach().cpu() for k in (1, 2, 3, 4)},
        'stereo_g': {k: bank.stereo_g[k].detach().cpu() for k in (1, 2, 3, 4)},
    }
    if deltas is not None: ckpt["deltas"]=deltas.state_dict()
    for name in ("model","deltas"):
        for key, v in ckpt.get(name,{}).items():
            if v.is_floating_point() and not v.isfinite().all(): raise RuntimeError(f'Nonfinite {name}.{key}')
    tmp=path.with_suffix(".partial.pt")
    torch.save(ckpt,tmp)
    tmp.replace(path)
    print("Saved",path,len(model.binding),"points",flush=True)

def align_poses(model,bank,steps,*,polish):
    """Refine native expression and gaze with geometry frozen."""
    if not steps: return
    rig=model.rig
    rng=np.random.default_rng(12022 if polish else 12001)
    lm_w=build_glr_landmark_weights(rig, bank.lm_idx) if bank.has_glr else None
    for p in model.parameters(): p.requires_grad_(False)
    opt=torch.optim.Adam(bank.pose_params(),lr=.003 if polish else .007)
    start=time.monotonic()
    for step in range(1,steps+1):
        opt.zero_grad(set_to_none=True)
        batch=[(k,int(rng.choice(bank.stereo[k]['valid']))) for k in (1,2,3,4)]
        if step%2==0:
            # Favor held grin and open vowels and their moving counterparts.
            anchor = rng.choice(bank.anchors) if bank.full_head else 912 + 189
            batch.extend((0,int(j)) for j in (anchor, rng.choice(bank.macro_ids),rng.choice(bank.key_ids),rng.choice(bank.dyn_ids)))
        total=0.
        for k,idx in batch:
            e,g,W,K,tgt,roi=bank.get_sample(k,idx)
            out=model.render(e,g,W,K,res=720,sh_degree=3,distloss=False,absgrad=False)
            loss=photo_loss(out["rgb"],tgt,roi)+bank.rig_reg(k,idx,out["V_def"])
            loss=loss+(.01 if polish else .015)*rig.eyeball_collision_loss(out["V_def"])
            if polish: loss=loss+.004*rig.sticky_lips_loss(out["V_def"])
            xy,sig,rest=bank.get_glr(k,idx)
            if xy is not None:
                loss=loss+(1.5 if polish else 3.)*glr729_reprojection_loss(out["V_def"],W,K,bank.lm_idx,lm_w,xy,sig,rest=rest)
            (loss*.25).backward()
            total+=loss.item()
        opt.step()
        if step==1 or step%50==0 or step==steps:
            if not np.isfinite(total): raise RuntimeError("Nonfinite alignment loss")
            print("pose",step,"/",steps,"loss",round(total/len(batch),6),"seconds",round(time.monotonic()-start,1),flush=True)
    for p in model.parameters(): p.requires_grad_(True)

@torch.no_grad()
def hide_lining(model, bank, every=12, reach=5.0):
    """Clear the splats of the mouth lining that come out through the skin in some take.

    The lining lies a few mm under the cheek. A wide open jaw stretches the cheek
    over it, and a splat that comes through is a dark dot beside the mouth.
    """
    rig = model.rig
    ids = torch.nonzero(model.part_id == PART_MOUTH_SOCK)[:, 0]
    outer = torch.nonzero(torch.isin(rig.tri_part, rig.tri_part.new_tensor([PART_SKIN, PART_LIP_UPPER, PART_LIP_LOWER])))[:, 0]
    skin = rig.tri_part[outer] == PART_SKIN  # between the lips the lining may be seen
    through = torch.zeros(len(ids), dtype=torch.bool, device=ids.device)
    for j in range(0, len(bank.e_dyn), every):
        x, *_, vertices, _ = model.forward_field(bank.e_dyn[j], bank.g_dyn[j], bank.W_dyn[j])
        a, b, c = vertices[rig.F[outer]].unbind(1)
        middle, normal = (a + b + c) / 3.0, F_nn.normalize(torch.linalg.cross(b - a, c - a), dim=1)
        distance, near = cKDTree(middle.cpu().numpy()).query(x[ids].cpu().numpy(), workers=-1)
        near = torch.as_tensor(near, device=ids.device)
        height = ((x[ids] - middle[near]) * normal[near]).sum(1)
        through |= skin[near] & (height > 0.0) & torch.as_tensor(distance < reach, device=ids.device)
    model.op_logit[ids[through]] = -12.0
    print(f"Hid {int(through.sum())} of {len(ids)} splats of the mouth lining that came through the skin", flush=True)
    return ids[through]

def error_guide(model, bank, budget, steps, seed=12001):
    """An error volume in the rest pose, each part carried by its nearest splat's triangle."""
    with torch.no_grad():
        b, rig = model.binding, model.rig
        rest = rig.T_c[b] + torch.einsum('nij,nj->ni', rig.R_c[b], model.mu_local * rig.k_c[b][:, None])
        distance = float(bank.W_neu[:, 2, 3].median())
        pixel = 3.0 * distance / float(bank.K_neu[:, 0, 0].median())
    volume = ErrorVolume(rest.cpu().numpy(), budget, pixel=pixel, distance=distance, steps=steps,
                         anchor=b.cpu().numpy(), seed=seed, device=rig.device)
    return ErrorGuide(volume, len(b), warmup=1200, eps=0.09, seed=seed)

def rest_surfels(model):
    """Neutral centers and normals of the flat surface splats, and their indices."""
    b, rig = model.binding, model.rig
    ids = torch.nonzero(model.is_surf_tbl[model.part_id] > .5).reshape(-1)
    R = rig.R_c[b[ids]]
    x = rig.T_c[b[ids]] + torch.einsum('nij,nj->ni', R, model.mu_local[ids] * rig.k_c[b[ids]][:, None])
    return x, (R @ quat_to_rotmat(model.q_local[ids]))[:, :, 2], ids

def surfel_graph(model, bank, views=24):
    """Neighboring surfels of one part that the same training cameras see."""
    with torch.no_grad():
        pick = bank.neutral_ids[np.linspace(0, len(bank.neutral_ids) - 1, views).astype(int)]
        W, K = bank.W_neu[pick], bank.K_neu[pick]
        geometry = model.forward_field(bank.e_zero, bank.g_zero, W[0], neutral_fast=True)[:4]
        x, n, ids = rest_surfels(model)
    seen = camera_visibility(geometry, W, K, 720, ensure_gsplat()[0], eps=.09)[ids]
    return neighbor_graph(x, n, geometry[3][ids], seen, part=model.part_id[ids])

def train_binding(model,bank,total_steps,*,error_budget=40_000,splat_budget=None,refinement=PLAIN):
    """Joint canonical and pose refinement, with adaptive splitting of moving surfaces.

    An error volume keeps the splat count at `splat_budget`, by default its starting value.
    """
    t_start=time.time()
    rig=model.rig
    rng = np.random.default_rng(12001)
    lm_w = build_glr_landmark_weights(rig, bank.lm_idx) if bank.has_glr else None
    opt = torch.optim.Adam([
        {'params': [model.mu_local],       'lr': 1.2e-3, 'name': 'mu'},
        {'params': [model.log_s_local],    'lr': 3.0e-3, 'name': 'scale'},
        {'params': [model.q_local],        'lr': 8.0e-4, 'name': 'quat'},
        {'params': [model.op_logit],       'lr': 1.5e-2, 'name': 'opa'},
        {'params': [model.sh0],            'lr': 1.5e-3, 'name': 'sh0'},
        {'params': [model.shN],            'lr': 8.0e-5, 'name': 'shN'},
        {'params': [model.sg_dirs, model.sg_log_amp, model.sg_log_sharp,
                    model.lid_ao_w, model.lid_ao_log_sig, model.jbs_self_logit], 'lr': 2.0e-3, 'name': 'optics'},
        {'params': bank.pose_params(),     'lr': 8.0e-4, 'name': 'pose'},
    ], eps=1e-10)

    densifier = BindingDensifier(model, grow_grad2d=0.00045, grow_scale_local=0.50,
                                 prune_opa=0.005, prune_scale_local=2.2, max_splats=555_000)
    if error_budget:
        densifier.guide = error_guide(model, bank, error_budget, 4 * 1200)
        densifier.max_splats = splat_budget or len(model.binding)
    features = FeatureLoss.load(rig.device) if refinement.perceptual else None
    gate = ViewGate(model.shN, refinement.view_ratio) if refinement.view_ratio < 1. else None
    model.glossy = graph = None

    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        hair_mask = (model.part_id == PART_HAIR)
        skin_mask = (model.part_id == PART_SKIN)

        k_st = (step % 4) + 1
        batch = [
            (5, int(rng.choice(bank.neutral_ids))),
            (5, int(rng.choice(bank.neutral_ids))),
            (k_st, int(rng.choice(bank.stereo[k_st]['valid']))),
            (0, int(rng.choice(bank.dyn_ids))),
        ]

        use_dist = (step >= 300)
        use_norm = (step >= 600)
        sh_deg = 3
        late = features if step > .75 * total_steps else None
        step_photo = 0.0
        step_reg = 0.0

        # Accumulate expression views FIRST, attenuate canonical PART_SKIN gradients on expression views (0.15x)
        for k, idx in batch[2:]:
            e, g, W, K, tgt, roi = bank.get_sample(k, idx)
            out = model.render(e, g, W, K, res=720, sh_degree=sh_deg, distloss=use_dist, absgrad=True,
                               neutral_fast=False)
            matte = bank.matte(k, idx, tgt, model.bg) if refinement.backdrop else None
            l_p = view_loss(out, tgt, roi, model.bg, matte, refinement, late)
            regs = model.regularization_losses(out, use_dist=use_dist, use_normal=use_norm)
            l_r = sum(regs.values()) + bank.rig_reg(k, idx, out['V_def']) + 0.015 * rig.eyeball_collision_loss(out['V_def'])
            g_xy, g_sig, rest = bank.get_glr(k, idx)
            if g_xy is not None:
                l_r = l_r + 1.5 * glr729_reprojection_loss(out['V_def'], W, K, bank.lm_idx, lm_w, g_xy, g_sig, rest=rest)
            ((l_p + l_r) * 0.25).backward()
            densifier.accumulate(out['meta'], 720, grad_scale=4.0)
            if step <= 1200:
                densifier.observe(out, W, K, tgt)
            step_photo += l_p.item() * 0.25
            step_reg += l_r.item() * 0.25

        with torch.no_grad():
            for p_arr in (model.mu_local, model.log_s_local, model.q_local, model.op_logit, model.sh0, model.shN):
                if p_arr.grad is not None:
                    p_arr.grad[skin_mask] *= 0.15

        for k, idx in batch[:2]:
            e, g, W, K, tgt, roi = bank.get_sample(k, idx)
            out = model.render(e, g, W, K, res=720, sh_degree=sh_deg, distloss=use_dist, absgrad=True,
                               neutral_fast=True)
            matte = bank.matte(k, idx, tgt, model.bg) if refinement.backdrop else None
            l_p = view_loss(out, tgt, roi, model.bg, matte, refinement, late)
            regs = model.regularization_losses(out, use_dist=use_dist, use_normal=use_norm)
            l_r = sum(regs.values())
            ((l_p + l_r) * 0.25).backward()
            densifier.accumulate(out['meta'], 720, grad_scale=4.0)
            if step <= 1200:
                densifier.observe(out, W, K, tgt)
            step_photo += l_p.item() * 0.25
            step_reg += l_r.item() * 0.25

        if refinement.normal_axis and use_norm:
            if graph is None:
                graph = surfel_graph(model, bank)
            (refinement.normal_axis * axis_loss(*rest_surfels(model)[:2], graph)).backward()

        # Protect static volumetric hair/ears wisps cleanly
        with torch.no_grad():
            for p_arr in (model.mu_local, model.log_s_local, model.q_local, model.op_logit, model.sh0, model.shN):
                if p_arr.grad is not None:
                    p_arr.grad[hair_mask] = 0.0

        frac = step / total_steps
        for grp in opt.param_groups:
            if grp['name'] == 'mu':
                grp['lr'] = 1.2e-3 * (0.1 + 0.9 * (0.5 * (1.0 + np.cos(np.pi * frac))))
            elif grp['name'] == 'pose':
                grp['lr'] = 8.0e-4 * (0.15 + 0.85 * (0.5 * (1.0 + np.cos(np.pi * frac))))

        if gate is not None:
            gate.observe(model.shN)
        if model.glossy is not None:
            hold_views(model.shN, model.glossy)
        opt.step()

        if gate is not None and step == min(300, total_steps):
            model.glossy, gate = gate.close(model.shN, ~hair_mask), None
        if 300 <= step <= 1200 and step % 300 == 0:
            graph = None
            stats = densifier.step(opt)
            print(f'  [DENSIFY @{step:4d}] {stats}', flush=True)

        if step in (1, 100, 300, 600, 900, 1200, total_steps):
            print(f'  [1B step {step:4d}/{total_steps}] photo={step_photo:.4f} reg={step_reg:.4f} '
                  f'N={len(model.binding)} elapsed={time.time()-t_start:.1f}s', flush=True)


def train_expression(model,bank,total_steps,additional=None,refinement=PLAIN):
    """Learn constrained regional residuals on the completed parent topology."""
    rig=model.rig
    dev=rig.device
    t_start=time.time()
    lm_w=build_glr_landmark_weights(rig, bank.lm_idx) if bank.has_glr else None

    # A binding pass can consume random samples for subdivision. A resumed
    # expression pass must initialize the same residuals as an uninterrupted run.
    torch.manual_seed(12001)
    deltas=BlockDiagonalDeltas(model).to(dev)

    opt = torch.optim.AdamW([
        {'params': list(deltas.mlps.parameters()),  'lr': 1.2e-3, 'weight_decay': 1e-2, 'name': 'mlp'},
        {'params': list(deltas.bases.parameters()), 'lr': 6.0e-4, 'weight_decay': 0.0,  'name': 'bases'},
        {'params': [model.mu_local],                'lr': 3.0e-4, 'weight_decay': 0.0,  'name': 'mu'},
        {'params': [model.log_s_local],             'lr': 1.0e-3, 'weight_decay': 0.0,  'name': 'scale'},
        {'params': [model.q_local],                 'lr': 3.0e-4, 'weight_decay': 0.0,  'name': 'quat'},
        {'params': [model.op_logit],                'lr': 4.0e-3, 'weight_decay': 0.0,  'name': 'opa'},
        {'params': [model.sh0],                     'lr': 4.0e-4, 'weight_decay': 0.0,  'name': 'sh0'},
        {'params': [model.shN],                     'lr': 4.0e-5, 'weight_decay': 0.0,  'name': 'shN'},
        {'params': [model.sg_dirs, model.sg_log_amp, model.sg_log_sharp,
                    model.lid_ao_w, model.lid_ao_log_sig, model.jbs_self_logit,
                    deltas.comp_ao_logit],          'lr': 1.0e-3, 'weight_decay': 0.0,  'name': 'optics'},
        {'params': bank.pose_params(),              'lr': 3.0e-4, 'weight_decay': 0.0,  'name': 'pose'},
    ], eps=1e-10)

    rng = np.random.default_rng(12002)
    hair_mask = torch.zeros(len(model.binding), dtype=torch.bool, device=dev)
    hair_mask[model.hair_idx] = True
    skin_mask = (model.part_id == PART_SKIN) & (~hair_mask)
    oral_mask = (model.part_id == PART_TONGUE) | (model.part_id == PART_MOUTH_SOCK)
    features = FeatureLoss.load(dev) if refinement.perceptual else None
    # The binding pass left the harmonics of every diffuse splat at exactly zero.
    glossy = model.shN.detach().abs().amax((1, 2)) > 0 if refinement.view_ratio < 1. else None
    for step in range(1, total_steps + 1):
        opt.zero_grad(set_to_none=True)
        k_st = (step % 4) + 1
        batch = [
            (5, int(rng.choice(bank.neutral_ids))),
            (k_st, int(rng.choice(bank.stereo[k_st]['valid']))),
            (0, int(rng.choice(bank.dyn_ids))),
            (0, int(rng.choice(bank.macro_ids))),  # extra dynamic articulation emphasis
        ]
        sp, sr = 0.0, 0.0
        for k, idx in batch:
            e, g, W, K, tgt, roi = bank.get_sample(k, idx)
            out = model.render(e, g, W, K, res=720, sh_degree=3, distloss=True, absgrad=False,
                               neutral_fast=(k == 5), deltas=deltas)
            matte = bank.matte(k, idx, tgt, model.bg) if refinement.backdrop else None
            l_p = view_loss(out, tgt, roi, model.bg, matte, refinement, features if step > .75 * total_steps else None)
            regs = model.regularization_losses(out, use_dist=True, use_normal=True)
            l_r = sum(regs.values()) + out['delta_reg'] + bank.rig_reg(k, idx, out['V_def'])
            if k != 5:
                l_r = l_r + 0.01 * rig.eyeball_collision_loss(out['V_def']) + 0.003 * rig.sticky_lips_loss(out['V_def'])
                g_xy, g_sig, rest = bank.get_glr(k, idx)
                if g_xy is not None:
                    l_r = l_r + 1.0 * glr729_reprojection_loss(out['V_def'], W, K, bank.lm_idx, lm_w, g_xy, g_sig, rest=rest)
            ((l_p + l_r) * 0.25).backward()
            sp += l_p.item() * 0.25
            sr += l_r.item() * 0.25

        if additional is not None:
            additional.accumulate(model, step, deltas=deltas)

        with torch.no_grad():
            for p_arr in (model.mu_local, model.log_s_local, model.q_local, model.op_logit, model.sh0, model.shN):
                if p_arr.grad is not None:
                    p_arr.grad[hair_mask] = 0.0
                    p_arr.grad[skin_mask] *= 0.10
            if model.sh0.grad is not None:
                model.sh0.grad[oral_mask] *= 3.0
            if glossy is not None:
                hold_views(model.shN, glossy)

        frac = step / total_steps
        cos_d = 0.1 + 0.9 * (0.5 * (1.0 + np.cos(np.pi * frac)))
        for grp in opt.param_groups:
            if grp['name'] in ('mlp', 'bases'):
                grp['lr'] = (1.2e-3 if grp['name'] == 'mlp' else 6.0e-4) * cos_d

        opt.step()
        if step in (1, 100, 300, 600, 1000, 1500, total_steps):
            print(f'  [S2 step {step:4d}/{total_steps}] photo={sp:.4f} reg={sr:.4f} elapsed={time.time()-t_start:.1f}s', flush=True)
    return deltas

def run_parent(ctx,captures,out,*,align=400,stage1=None,stage2=None,resume=False,binding_only=False,
               predicted=False,volumetric=False,closure=False,supplement_root=None,
               error_budget=40_000,splat_budget=None,refinement=PLAIN):
    if binding_only and resume:
        raise ValueError("Cannot resume and stop at the same binding checkpoint")
    stage1=1600 if stage1 is None else stage1
    stage2=1800 if stage2 is None else stage2
    out=Path(out)
    first,second=out/'stage1.pt',out/'stage2.pt'
    if second.exists() or (first.exists() and not resume):
        raise FileExistsError('Use a fresh parent directory, or --resume for a completed stage1 only')
    if align<0 or min(stage1,stage2)<1:
        raise ValueError("Invalid pose or training schedule")
    torch.manual_seed(12001)
    ensure_gsplat(ctx.gsplat_cuda_dir)
    field=(out / 'field.npz').resolve()
    rig=FittingRig(replace(ctx,rest_mesh=field))
    bank=DatasetBank(Path(captures),predicted=predicted,closure=closure)
    bank.bind_closure(rig)
    additional = None
    if supplement_root is not None and not binding_only:
        from ..volumetric.train.supplemental import AdditionalViews

        if not volumetric:
            raise ValueError("Parent supplemental cameras require volume rendering")
        if Path(captures).resolve() != Path(supplement_root).resolve() / "capture":
            raise ValueError("Wrong primary capture folder for parent supplement")
        additional = AdditionalViews(supplement_root, None, rig.ctx, 12002)
    with np.load(field) as arrays:
        model=SurfHeadAvatar(rig,arrays,volumetric=volumetric)
    if resume:
        load_stage1_into_model(model,bank,first)
    else:
        align_poses(model,bank,align,polish=False)
        train_binding(model,bank,stage1,error_budget=error_budget,splat_budget=splat_budget,refinement=refinement)
        hide_lining(model, bank)
        _save(first,model,bank)
        if binding_only:
            return
    model.rebuild_index_buffers()
    align_poses(model,bank,(align+1)//2,polish=True)
    deltas=train_expression(model,bank,stage2,additional,refinement)
    if additional is not None:
        report = {}
        additional.report(report)
        (out / "parent-supplement.json").write_text(json.dumps(report), encoding="utf-8")
    _save(second,model,bank,deltas)
