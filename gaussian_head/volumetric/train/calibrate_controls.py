"""Stage 10: Frame-independent actor control calibration and verifiable checkpoint packaging."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..base_rig import OfficialGNMRig, upper_basis
from ..context import AssetContext, file_sha256
from ..controls import VolumetricController
from ..material import verify_hair_sh
from .data import CaptureSequence


def calibrate_actor_controls(
    ctx: AssetContext,
    seq: CaptureSequence,
    tracks_npz: str | Path,
    out_dir: str | Path,
    *,
    actor_mode: bool = True,
    evidence=None,
    elevate_npz: str | Path | None = None,
) -> Path:
    """Extract frame-independent semantic control basis vectors & OpenXR-68 map into actions.npz.

    Uses only non-check training intervals, solves asymmetric eye-basis reflection in subject space,
    and projects brow commands away from mobile eyelid margins (and eye-wide away from brows).
    """
    r = OfficialGNMRig(ctx, device="cpu")
    E, gaze = seq.data(tracks_npz)
    if evidence is None and Path(seq.paths.features_npz).with_name("full_head.json").is_file():
        # Appearance fitting also requests this bank before raw.controls runs.
        from types import SimpleNamespace

        from ...raw.control_evidence import full_head_evidence

        W, K = seq.cameras(tracks_npz)
        evidence = full_head_evidence(SimpleNamespace(sequence=seq, e=E, g=gaze, W=W, K=K))
    O = r.openxr_W.numpy()
    A = upper_basis(r, ctx.resolve_subject()).numpy().reshape(383, -1, 3)

    def bank(k: int, i: int = 0, j: int = 1000) -> np.ndarray:
        v = seq.training(k)
        a = seq.ranges[k - 1][0]
        sel = v[(v >= i + a) & (v < j + a)]
        if not len(sel) or seq.check[sel].any():
            raise ValueError(f"Invalid or held-out calibration window ({k}, {i}, {j})")
        x = E[sel]
        weight = np.linalg.norm(x - np.median(x, axis=0), axis=1)
        return np.average(x, axis=0, weights=1.0 / (0.75 + weight))

    def mouth(e: np.ndarray) -> np.ndarray:
        p = e.copy()
        p[:200] = 0.0
        p[382] = 0.0
        return p

    def eyes(e: np.ndarray) -> np.ndarray:
        p = e.copy()
        p[200:] = 0.0
        return p

    def mirror(e: np.ndarray) -> np.ndarray:
        d = (e @ A.reshape(383, -1)).reshape(-1, 3)
        v = (d[r.mirror_np] * np.asarray([-1.0, 1.0, 1.0])).reshape(-1)
        b = A[:200].reshape(200, -1).astype(float)
        co = np.linalg.solve(b @ b.T + np.eye(200) * 0.009, b @ v)
        return np.r_[co, np.zeros(183)].astype("f")

    def pair(x: int) -> np.ndarray:
        return O[x] + O[x + 1]

    def shield(p: np.ndarray, group: str, flex: float = 0.014) -> np.ndarray:
        ix = np.concatenate([v for pr in r.eye_rims for v in pr]) if group == "rims" else np.flatnonzero(r.G[group])
        B = A[:200, ix].reshape(200, -1).astype(float)
        t = p.copy()
        t[:200] = np.linalg.solve(B @ B.T / len(ix) + flex * np.eye(200), flex * p[:200])
        return t

    if evidence is not None:
        # Only the three held studies have fixed semantics across sessions.
        # The performances may have changed order, speed and expression depth.
        mean = evidence.mean
        neutral = mean("neutral")
        closure = eyes(.76 * bank(6) + .24 * mean("blink"))
        partial = eyes(mean("squint"))
        tight = .49 * partial + .35 * mirror(partial) + .16 * eyes(1.8 * pair(28))
        squeeze = eyes(mean("squeeze"))
        squeeze = .5 * (squeeze + mirror(squeeze))
        rise = shield(eyes(mean("lift") - neutral), "rims", .032)
        down = shield(eyes(.7 * pair(0) + .3 * (mean("down") - neutral)), "rims", .025) * 1.18
        far = eyes(.65 * pair(59) * 1.9 + .35 * (mean("wide") - neutral))
        far = shield(shield(far, "left_brow_region"), "right_brow_region")
        # Do not treat an arbitrary smile or a pucker as a snarl or a clench.
        curl = mouth(.6 * pair(55) + .4 * pair(61))
        clench = mouth(.65 * mean("clench") + .35 * pair(38))
        payload = dict(
            blink=closure, squeeze=squeeze, squint=tight, smile_eye=eyes(
                .37 * mean("closed") + .63 * mean("teeth") - neutral),
            up=rise, down=down, wide=far, right=eyes(pair(16)), left=eyes(pair(18)),
            high=eyes(pair(20)), low=eyes(pair(14)),
            jaw_mid=mouth(.85 * mean("jaw_mid") + .15 * .51 * O[24]),
            jaw_full=mouth(.70 * bank(8) + .30 * mean("jaw_full")),
            closed=mouth(mean("closed")), teeth=mouth(mean("teeth")), grin=mouth(bank(7)),
            laugh=mouth(mean("laugh")), kiss=mouth(mean("hold")), oh=mouth(mean("deep")),
            wrath=down + curl, curl=curl, clench=clench,
        )
    else:
        reset = bank(1, 0, 14)
        macro = bank(5, 0, 18)
        gaze0 = bank(9, 0, 8)
        held = bank(6)
        closure = eyes(0.76 * held + 0.19 * bank(1, 35, 53) + 0.05 * bank(5, 39, 54))
        squeeze = eyes(0.76 * bank(2, 178, 185) + 0.24 * bank(4, 190, 195))
        squeeze[100:200] = mirror(squeeze)[100:200]
        b = eyes(bank(3, 177, 189))
        tight = 0.49 * b + 0.35 * mirror(b) + 0.16 * eyes(1.8 * pair(28))
        rise = eyes(0.70 * (pair(22) + pair(57)) + 0.30 * (bank(3, 206, 219) - bank(3, 0, 7)))
        down = eyes(0.70 * pair(0) + 0.30 * (bank(2, 139, 154) - bank(2, 0, 6)))
        far = eyes(0.65 * pair(59) * 1.9 + 0.35 * (bank(4, 211, 218) - bank(4, 0, 7)))

        rise = shield(rise, "rims", 0.032) * 1.31
        down = shield(down, "rims", 0.025) * 1.18
        far = shield(shield(far, "left_brow_region"), "right_brow_region")
        if actor_mode:
            assert not seq.check[230:238].any()
            rise = 1.19279124 * shield(eyes(E[230:238].mean(0)), "rims", 0.032)
            squeeze[100:200] = (0.67 * closure + 0.50 * tight)[100:200]

        smile0 = bank(1, 96, 114)
        smile1 = bank(2, 91, 118)
        smile2 = bank(7)
        smile3 = bank(2, 66, 74)
        aa = bank(8)
        lip = bank(1, 154, 167)
        sm = eyes(0.37 * (smile0 - reset) + 0.63 * (smile1 - bank(2, 0, 6)))

        payload: dict[str, np.ndarray] = dict(
            blink=closure, squeeze=squeeze, squint=tight, smile_eye=sm, up=rise, down=down, wide=far,
            right=eyes(0.71 * (bank(5, 117, 126) - macro) + 0.29 * pair(16)),
            left=eyes(0.71 * (bank(5, 92, 101) - macro) + 0.29 * pair(18)),
            high=eyes(0.68 * (bank(9, 10, 22) - gaze0) + 0.32 * pair(20)),
            low=eyes(0.68 * (bank(9, 24, 30) - gaze0) + 0.32 * pair(14)),
            jaw_mid=mouth(0.85 * bank(2, 21, 24) + 0.15 * 0.51 * O[24]),
            jaw_full=mouth(0.70 * aa + 0.30 * bank(2, 37, 47)),
            closed=mouth(smile0), teeth=mouth(smile1), grin=mouth(smile2), laugh=mouth(smile3),
            kiss=mouth(lip), oh=mouth(0.74 * bank(1, 173, 178) + 0.26 * bank(4, 40, 44)),
            wrath=bank(2, 139, 153), curl=mouth(bank(2, 139, 153)), clench=mouth(bank(2, 153, 161)),
        )
    if actor_mode:
        payload["blink_axis"] = np.asarray([0.0, 0.32, 0.76, 1.0])
        payload["smile_axis"] = np.asarray([0.0, 0.45, 0.665, 1.0])
        if elevate_npz is not None and Path(elevate_npz).is_file():
            with np.load(elevate_npz, allow_pickle=False) as eye_data:
                payload.update(dict(eye_data))

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    out_file = out / "actions.npz"
    np.savez(
        out_file,
        **{k: x.astype("f") for k, x in payload.items()},
        xr=O,
        names=np.asarray(r.openxr_names),
        driver=str(tracks_npz),
    )

    drive = VolumetricController(out_file)
    assert np.all(drive()[0] == 0.0)
    assert np.allclose(drive(blink=1.0)[0], drive.openxr({"eyes_closed_l": 1.0, "eyes_closed_r": 1.0})[0])
    return out_file


def deploy_hair_sh_patch(
    source_ckpt: str | Path,
    dest_dir: str | Path,
    rest_field_pt: str | Path,
    stage2_pt: str | Path,
    patch_npz: str | Path,
) -> Path:
    """Attach a verified luminance-neutral multiview SH3 patch to static hair Gaussians."""
    src = Path(source_ckpt).resolve()
    out = Path(dest_dir).resolve()
    if src.parent == out:
        raise ValueError("Keep the parent checkpoint directory intact")
    ck = torch.load(src, map_location="cpu", weights_only=True)
    assert "hair_sh" not in ck["model"]
    rest_pt = Path(rest_field_pt).resolve()
    q = torch.load(rest_pt, map_location="cpu", weights_only=True)
    tag = torch.load(stage2_pt, map_location="cpu", weights_only=True)["part_id"]
    with np.load(patch_npz, allow_pickle=False) as a:
        assert file_sha256(rest_pt) == str(a["source_sha256"])
        ids, c, H = [torch.from_numpy(a[k]) for k in ("ids", "c", "H")]
        verify_hair_sh(ids, c, H, tag[q["parents"]], q["c"], q["H"])
        meta = dict(source_hash=str(a["source_sha256"]), count=len(ids), patch_hash=file_sha256(patch_npz))
    ck["weights"].update(sh_ids=ids, sh_dc=c, sh_lobes=H)
    ck["model"]["hair_sh"] = meta
    out.mkdir(parents=True, exist_ok=True)
    dst = out / "response.pt"
    tmp = out / "hair.tmp"
    torch.save(ck, tmp)
    tmp.replace(dst)
    spec = dict(parent=src.parent.name, parent_hash=file_sha256(src), **meta)
    (out / "harmonics.json").write_text(json.dumps(spec, indent=2), encoding="utf-8")
    return dst


def package_variant(
    source_ckpt: str | Path,
    dest_dir: str | Path,
    extensions: dict[str, Any],
    extra_weights: dict[str, torch.Tensor] | None = None,
) -> Path:
    """Compose a new verifiable volumetric checkpoint with modular runtime extensions."""
    src = Path(source_ckpt).resolve()
    out = Path(dest_dir).resolve()
    if out == src.parent:
        raise ValueError("Destination must differ from source checkpoint directory")
    ck = torch.load(src, weights_only=True, map_location="cpu")
    fmt = dict(ck["model"])
    w = dict(ck["weights"])
    spec = dict(fmt.get("extensions") or {})
    spec.update(extensions)
    fmt["extensions"] = spec
    if extra_weights:
        for k, tensor in extra_weights.items():
            if not torch.isfinite(tensor).all():
                raise ValueError(f"Non-finite weight tensor: {k}")
            w[k] = tensor.detach().cpu()
    ck["model"] = fmt
    ck["weights"] = w
    meta = dict(model=fmt, parent=src.parent.name, sha256=file_sha256(src), step=ck.get("step", 0))
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "variant.part"
    torch.save(ck, tmp)
    tmp.replace(out / "response.pt")
    (out / "composite.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return out / "response.pt"
