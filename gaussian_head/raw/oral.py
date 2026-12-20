"""Calibrate and install cavity, enamel and sublingual extensions on a fresh Dental actor."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from ..volumetric.context import file_sha256
from ..volumetric.oral import Cavity, EnamelFinish, IrradianceFinish, SublingualFinish
from .oral_pigment import Pigment, absorption, absorption_rows
from .oral_plate import Plate, capture, fit_chroma, fit_plate, photo_system


def _protocol(sequence):
    """Map the arch protocol to local take coordinates, including truncated held blinks."""
    if hasattr(sequence, "paths") and (sequence.paths.training_frames.parent / "full_head.json").is_file():
        return _measured_protocol(sequence)

    def frame(k, offset):
        if len(sequence.ranges) < k:
            raise ValueError(f"Missing oral calibration take {k}")
        start, stop = sequence.ranges[k - 1]
        i = start + offset
        if i >= stop or sequence.check[i]:
            raise ValueError(f"Invalid or held-out oral calibration pose {(k, offset)}")
        return i

    def dynamic(ids):
        starts = np.array([0, 192, 432, 672, 912])
        poses = []
        for i in ids:
            k = np.searchsorted(starts, i, side="right")
            poses.append(frame(k, i - starts[k - 1]))
        return poses

    photos = dynamic([271, 279, 1093, 1101, 511, 755, 342, 689, 228, 260, 274])
    photos.extend([frame(8, 18), frame(8, 54), frame(7, 20)])
    boost = set(dynamic([755, 1093, 1101]) + [frame(8, 54)])
    wet = dynamic([229, 233, 237, 257, 260, 264, 267, 473, 474, 502, 505, 511, 514,
                   689, 693, 697, 703, 745, 749, 1059, 1070, 1075, 1083, 1089, 1091])
    wet.extend(frame(8, offset) for offset in (10, 21, 38, 52, 62))
    pigment = wet + dynamic([271, 273, 764, 766, 768, 1093, 1096, 1099])
    pigment.extend(frame(7, offset) for offset in (6, 16, 32))
    return photos, boost, sorted(pigment), set(wet)


def _measured_protocol(sequence):
    """Choose actual enamel exposures, open vowels and intervening lip contacts across camera angles."""
    import cv2

    from .performance import signatures

    photos, wet, boost, pigment = [], [], set(), []
    for take in (2, 3, 4, 7, 8, 5):
        ids = sequence.training(take)
        xy = sequence.hints[ids]
        gap, width, _, yaw = signatures(xy).T
        enamel = np.zeros(len(ids))
        for j in np.flatnonzero(gap > .055):
            # Measure chroma and a light-to-dark edge *inside* the observed lip aperture.
            points = xy[j, [78, 80, 82, 13, 312, 310, 308, 318, 317, 14, 87, 88]]
            polygon = np.rint(points).astype("i")
            image = sequence.image(ids[j])
            x, y, w, h = cv2.boundingRect(polygon)
            if min(x, y) < 0 or x+w > image.shape[1] or y+h > image.shape[0] or h < 6:
                continue
            inside = cv2.fillPoly(np.zeros((h, w), "u1"), [polygon - (x, y)], 1).astype(bool)
            r, g, b = image[y:y+h, x:x+w].astype("f").transpose(2, 0, 1)
            bright = inside & (g > 104) & (r - g < 42) & (r - b < 62)
            step = max(2, round(.02 * w))
            incisal = bright[:-step] & inside[step:] & (g[:-step] - g[step:] > 42)
            enamel[j] = bright.sum() + 6 * incisal.sum()
        if not (enamel > 20).any():
            continue
        score = np.sqrt(enamel / enamel.max())
        # Span both sides of a held arc and different articulations in moving takes.
        def choose(values, count, distance):
            selected = []
            for j in np.argsort(-values):
                i = int(ids[j])
                if enamel[j] <= 20 or any(abs(i - old) < distance for old in selected):
                    continue
                selected.append(i)
                if len(selected) == count:
                    break
            return selected

        poses = [score - .45 * abs(yaw), score + .8 * gap, score + .65 * width]
        if take in (7, 8):
            poses.extend([score + yaw, score - yaw])
        for curve in poses:
            pose = choose(curve, 1, 1)[0]
            if pose not in photos:
                photos.append(pose)
        exposed = choose(score + gap, 3, 6)
        photos.extend(i for i in exposed if i not in photos)
        boost.add(exposed[0])
        wet.extend(choose(.45 * score + gap, 7, 4))
        pigment.extend(choose(score + width, 5, 3))
    if len(photos) < 8 or len(wet) < 8:
        raise ValueError("Insufficient visible dental surfaces in full-head performances")
    return photos, boost, sorted(set(pigment + wet + photos)), set(wet)


def _write(path, arrays):
    if not all(np.isfinite(x).all() for x in arrays.values()):
        raise FloatingPointError(f"Non-finite oral calibration in {path.name}")
    np.savez_compressed(path, **arrays)


def _fit(net, cap, folder):
    photos, boost, views, wet = _protocol(cap.sequence)
    print("oral: reconstructing canonical dental arches and observed support", flush=True)
    plate = Plate(net, cap, photos[0])
    edge_rows = [absorption_rows(plate, capture(net, cap, i)) for i in sorted(set(photos + views))]
    plate.adjust_support(absorption(plate, edge_rows))
    del edge_rows
    path = folder / "plate-runtime.npz"
    _write(path, plate.data())
    prior = EnamelFinish(net.A, path)
    print("oral: fitting exposed enamel, lining and rigid arch silhouettes", flush=True)
    measured = [photo_system(plate, capture(net, cap, i, finish=prior), boost=i in boost) for i in photos]
    virtual = [plate.virtual(yaw, pitch, side) for side in (0, 1) for pitch in (-13., 9., 0.)
               for yaw in (-32., -18., 0., 18., 32.)]
    correction = fit_plate(plate, measured, virtual)
    del virtual, measured, prior
    data = plate.data(correction)
    _write(path, data)
    finish = EnamelFinish(net.A, path)
    print("oral: chromatic residual at fixed luminance", flush=True)
    rows = [photo_system(plate, capture(net, cap, i, finish=finish), pigment=True) for i in photos]
    dye = folder / "dye.npz"
    _write(dye, {"color": fit_chroma(plate, rows), "bias": data["bias"]})
    del rows, finish
    print("oral: recovering photographed crown pigment and tongue appearance", flush=True)
    pre = IrradianceFinish(net.A, path, dye, upper=True, lower=True, cheek=True, seam=True, tip=True)
    transfer = Pigment(plate)
    for i in views:
        transfer.add(capture(net, cap, i, finish=pre), wet=i in wet)
    calibration = folder / "oral-calibration.npz"
    arrays = transfer.arrays()
    _write(calibration, arrays)
    print("oral: calibrated", len(data["ids"]), "carriers,", len(arrays["enamel"]), "crown and",
          len(arrays["blade"]), "tongue samples", flush=True)
    return {"enamel_plate": path, "enamel_dye": dye, "oral_calibration": calibration}


def _spec(paths):
    plate = {"name": "plate", "sha256": file_sha256(paths["enamel_plate"])}
    dye = {"name": "dye", "sha256": file_sha256(paths["enamel_dye"]), "plate": plate}
    return {"cavity": True, "enamel": {"name": "sublingual", "parent": dye,
            "files": {"oral-calibration.npz": file_sha256(paths["oral_calibration"])}}}


@torch.no_grad()
def calibrate(net, cap, out):
    """Fit on registered RGB takes. Keep the live model mounted for extension packaging.

    Call before installing semantic hooks. The CPU sparse fit uses front-to-back
    composites from the full CUDA field. Only actor-space tables survive export.
    """
    if hasattr(net, "enamel_finish"):
        raise ValueError("Calibrate on the original Dental model before mounting enamel")
    if cap.e.shape[1] != 383:
        raise ValueError("Expected registered 383-coefficient GNM poses")
    target = Path(out).resolve()
    target.mkdir(exist_ok=True, parents=True)
    for name in ("plate-runtime.npz", "dye.npz", "oral-calibration.npz"):
        if (target / name).exists():
            raise FileExistsError(target / name)
    torso = net.torso.clone() if hasattr(net, "torso") else None
    existed = hasattr(net, "cavity")
    if not existed:
        net.cavity = Cavity(net.A)
    try:
        with TemporaryDirectory(dir=target) as folder:
            files = _fit(net, cap, Path(folder))
            module = SublingualFinish(net.A, files["enamel_plate"], files["enamel_dye"], files["oral_calibration"],
                                      upper=True, lower=False, cheek=True, seam=True, tip=True, pigment=True)
            spec = _spec(files)
            paths = {k: p.rename(target / p.name) for k, p in files.items()}
    except Exception:
        if not existed:
            del net.cavity
        raise
    finally:
        if torso is not None:
            net.torso.copy_(torso)
    net.enamel_finish = module
    return spec, paths, {}
