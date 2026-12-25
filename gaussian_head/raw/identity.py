"""Is the driven head still the photographed person?

Picture scores and landmark error after alignment stay the same when the fitted
expressions bend a calm face by three millimetres, although anyone sees another
man. Three measurements do notice it:

* drift: how far the poses of calm frames move the face from the measured neutral
* shape: the jaw width of the rendered and of the photographed calm face, found by
  one landmark detector on both pictures
* specks: dark dots on rendered skin that the photograph does not have, which are
  hidden splats that come through

The limits are absolute. They come from what two photographs of the same calm
person differ by, not from an earlier version. The report also lists shape
ratios without a limit, for diagnosis only.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..volumetric.train.data import SplitSpec
from .pipeline import _write
from .prediction import resting_frames, segments

# Drift: a landmark fit of the calm photographs themselves moves the face by up to
# 0.27 mm on average and by 1.2 mm at the 95th percentile. Uncorrected predictions
# move it by 3.0 to 4.4 mm and 7.1 to 10.4 mm. The limits are about three times the first.
# Jaw: the ratio differs by 1.8 % at the 99th percentile and by at most 2.0 % in 126
# pairs of calm frontal photographs that are two frames apart.
# Specks: photographs two frames apart show none in 79 pairs, so up to 4 % of
# frames could have one by chance (three in 79, a 95 % bound).
LIMITS = {
    "drift_mm": 1.0,
    "drift_p95_mm": 3.0,
    "jaw_percent": 2.0,
    "speck_frames_percent": 4.0,
}

# Landmark pairs, each divided by the distance of the outer eye corners. Only the
# jaw is known to separate the wrong face from the right one.
EYES = 33, 263
RATIOS = {
    "jaw": (172, 397),
    "nose_to_chin": (2, 152),
    "face_height": (168, 152),
    "nose": (129, 358),
    "lips": (61, 291),
}
# Dark in every photograph: lids with brows, lips and nostrils.
FEATURES = (
    (33, 133, 145, 159, 70, 107, 105),
    (263, 362, 374, 386, 300, 336, 334),
    (61, 291, 0, 17, 37, 267, 84, 314),
    (98, 327, 2, 4, 48, 278),
)


def _span(xy, pair):
    return np.linalg.norm(xy[:, pair[0]] - xy[:, pair[1]], axis=1)


def soften(image):
    """Blur beyond the difference between a photograph and a render.

    The detector places the jaw wider in a softer picture: one pixel of blur widens
    a photographed jaw by up to 2%. Neutral renders against their own photographs
    measured 1.3% too wide as they are and 0.3% too narrow after this.
    """
    import cv2

    return cv2.GaussianBlur(image, (0, 0), 1.5)


def turn(xy):
    """Zero from the front, and about 0.3 at a three-quarter view."""
    return (_span(xy, (1, 33)) - _span(xy, (1, 263))) / _span(xy, EYES)


def shape_errors(rendered, photographed):
    """Median difference of each ratio over the frames, in percent of the photograph."""
    eyes = _span(rendered, EYES) / _span(photographed, EYES)
    return {
        name: float(
            100
            * np.median(_span(rendered, pair) / _span(photographed, pair) / eyes - 1)
        )
        for name, pair in RATIOS.items()
    }


def resting_drift(codes, calm, basis, cuts):
    """Distance in mm between the posed and the neutral face on the calm frames of each take."""
    takes = []
    for k, a, b in cuts:
        rows = a + np.flatnonzero(calm[a:b])
        if len(rows):
            moved = np.linalg.norm(
                np.einsum("nk,kva->nva", codes[rows], basis, optimize=True), axis=2
            )
            takes.append(
                {
                    "take": k,
                    "frames": len(rows),
                    "mean_mm": float(moved.mean()),
                    "p95_mm": float(np.percentile(moved, 95)),
                }
            )
    return takes


def _disk(radius):
    import cv2

    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * round(radius) + 1,) * 2)


def skin_mask(xy, shape):
    """Facial skin without lids, brows, lips and nostrils, and the size of the face in pixels."""
    import cv2

    outline = cv2.convexHull(np.float32(xy[:468]))
    size = float(np.sqrt(cv2.contourArea(outline)))
    face, features = np.zeros((2, *shape[:2]), np.uint8)
    cv2.fillConvexPoly(face, np.int32(outline.round()), 1)
    for ids in FEATURES:
        cv2.fillConvexPoly(features, cv2.convexHull(np.int32(xy[list(ids)].round())), 1)
    inside = cv2.erode(face, _disk(0.012 * size)) > 0
    return inside & (cv2.dilate(features, _disk(0.03 * size)) == 0), size


def darkness(rgb, size):
    """How much darker a pixel is than the brightest skin that surrounds it on every side."""
    import cv2

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) + 1
    return 1 - gray / cv2.morphologyEx(gray, cv2.MORPH_CLOSE, _disk(0.03 * size))


def specks(rendered, photographed, xy, contrast=0.3):
    """Mask and count of small dark dots on the skin, without moles and strands of the photograph.

    `xy` are the landmarks of the photograph. A dot may sit a little off its place.
    """
    import cv2

    skin, size = skin_mask(xy, rendered.shape)
    known = cv2.dilate(darkness(photographed, size), _disk(0.03 * size))
    dark = np.uint8(darkness(rendered, size) - known > contrast)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    length, area = stats[:, 2:4].max(1), stats[:, 4]
    dots = (area >= 4) & (length < 0.08 * size) & (np.arange(count) > 0)
    # Whole shapes are judged first, or a feature could cut a strand of hair into dots.
    dots &= np.bincount(labels[skin], minlength=count) > area / 2
    # A jaw a little too narrow uncovers hair. The darkest strand in it is no dot.
    bright = cv2.cvtColor(rendered, cv2.COLOR_RGB2GRAY) + 1.0
    level = np.median(bright[skin])
    for k in np.flatnonzero(dots):
        blob = np.uint8(labels == k)
        around = (cv2.dilate(blob, _disk(0.02 * size)) > 0) & (blob == 0)
        dots[k] = np.mean(bright[around] < (1 - contrast) * level) < 0.8
    return dots[labels], int(dots.sum())


def choose(xy, calm, held, least=8, spread=48):
    """Calm frontal frames for the shape, frames over all takes for specks, and six for the plate.

    Frames that training never saw come first.
    """
    view = turn(xy)
    front = np.abs(view) < 0.12
    rest = np.flatnonzero(calm & front & held)
    if len(rest) < least:
        rest = np.flatnonzero(calm & front)
    if len(rest) < least:
        raise ValueError(
            f"Only {len(rest)} calm frontal frames, at least {least} are needed"
        )
    frames = np.flatnonzero(held)
    sample = frames[
        np.linspace(0, len(frames) - 1, min(spread, len(frames))).astype(int)
    ]
    eyes = _span(xy, EYES)
    gap, width, lids = (
        _span(xy, pair) / eyes for pair in ((13, 14), (61, 291), (159, 145))
    )

    def best(score, rows):
        return int(rows[np.argmax(score[rows])])

    ahead = np.flatnonzero(held & front)
    plate = {
        "calm": int(rest[len(rest) // 2]),
        "smile": best(width - gap, ahead),
        "open": best(gap, ahead),
        "left": best(lids - view - gap, frames),
        "right": best(lids + view - gap, frames),
        "side_open": best(gap + np.minimum(np.abs(view), 0.25), frames),
    }
    return rest, sample, plate


def judge(drift, shape, speck_frames_percent):
    """Pass or fail of each measurement against the absolute limits."""
    result = {
        "drift": all(
            t["mean_mm"] <= LIMITS["drift_mm"] and t["p95_mm"] <= LIMITS["drift_p95_mm"]
            for t in drift
        ),
        "shape": abs(shape["jaw"]) <= LIMITS["jaw_percent"],
        "specks": speck_frames_percent <= LIMITS["speck_frames_percent"],
    }
    return dict(result, likeness=result["drift"] and result["shape"])


def compare(draw, photo, find, codes, basis, xy, calm, held):
    """Measure one head. `draw(j)` renders frame j, `photo(j)` is its photograph, `find` detects landmarks."""
    rest, sample, plate = choose(xy, calm, held)
    drawn = {int(j): draw(int(j)) for j in sorted({*rest, *sample, *plate.values()})}
    shape = shape_errors(
        np.stack([find(soften(drawn[int(j)])) for j in rest]),
        np.stack([find(soften(photo(int(j)))) for j in rest]),
    )
    counts = {
        int(j): specks(drawn[int(j)], photo(int(j)), xy[j])[1]
        for j in sorted({*sample, *plate.values()})
    }
    share = 100 * float(np.mean([n > 0 for n in counts.values()]))
    drift = resting_drift(codes, calm, basis, segments())
    report = {
        "passed": judge(drift, shape, share),
        "limits": LIMITS,
        "drift": drift,
        "shape_percent": shape,
        "shape_frames": rest.tolist(),
        "speck_frames_percent": share,
        "specks": {j: n for j, n in counts.items() if n},
        "plate": plate,
    }
    return report, contact_sheet(
        [(name, photo(j), drawn[j]) for name, j in plate.items()]
    )


def contact_sheet(rows, columns=2):
    """Uncropped photograph and render side by side, two looks to a line."""
    from PIL import Image, ImageDraw

    cells = []
    for name, photograph, rendered in rows:
        cell = Image.fromarray(np.hstack((photograph, rendered)))
        ImageDraw.Draw(cell).text(
            (8, 6), f"{name}: photograph, render", fill=(255, 220, 90)
        )
        cells.append(np.asarray(cell))
    cells += [np.zeros_like(cells[0])] * (-len(cells) % columns)
    return np.vstack(
        [np.hstack(cells[i : i + columns]) for i in range(0, len(cells), columns)]
    )


def face_basis(rig):
    """Expression basis of the facial skin, from the hairline to the chin and in front of the ears."""
    rest = rig.V_rest_np
    face = rig.G["skin_exterior"] & (rest[:, 1] <= 128) & (rest[:, 2] < -25)
    return rig.B_exp.reshape(383, -1, 3).cpu().numpy()[:, face]


def bound_actor(actor, captures, checkpoint):
    """Capture bank, avatar and residuals of a parent, from its stage1.pt or stage2.pt."""
    import torch

    from ..volumetric.context import AssetContext
    from ..volumetric.raster import ensure_gsplat
    from .field_delta import BlockDiagonalDeltas
    from .field_model import SurfHeadAvatar
    from .field_train import DatasetBank, FittingRig, load_stage1_into_model

    ctx = replace(
        AssetContext.from_json(actor),
        rest_mesh=checkpoint.absolute().parent / "field.npz",
    )
    ensure_gsplat(ctx.gsplat_cuda_dir)
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    rig = FittingRig(ctx)
    bank = DatasetBank(
        captures,
        predicted=saved["predicted"],
        closure=saved["closure_hash"] is not None,
    )
    with np.load(ctx.rest_mesh) as field:
        model = SurfHeadAvatar(rig, field, volumetric=saved["volumetric"])
    load_stage1_into_model(model, bank, checkpoint)
    deltas = None
    if "deltas" in saved:
        deltas = BlockDiagonalDeltas(model).to(rig.device)
        deltas.load_state_dict(saved["deltas"])
    return bank, model, deltas


def picture(model, *view, **options):
    """Render as an 8-bit picture like the photographs."""
    import torch

    with torch.no_grad():
        rgb = model.render(*view, distloss=False, absgrad=False, **options)["rgb"]
    return (rgb.clamp(0, 1) * 255).round().byte().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("actor", type=Path)
    parser.add_argument("captures", type=Path)
    parser.add_argument(
        "checkpoint", type=Path, help="stage1.pt or stage2.pt of the parent"
    )
    parser.add_argument(
        "--mesh-tflite",
        type=Path,
        required=True,
        help="Face landmark detector of the build",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    from PIL import Image

    from .tracking import Landmarks

    bank, model, deltas = bound_actor(args.actor, args.captures, args.checkpoint)
    views = bank.e_dyn, bank.g_dyn, bank.W_dyn, bank.K_dyn
    detector = Landmarks(args.mesh_tflite)
    with (
        np.load(args.captures / "aligned.npz") as fit,
        np.load(args.captures / "subject.npz") as subject,
    ):
        calm = resting_frames(fit["e"], subject["basis"])
    report, sheet = compare(
        lambda j: picture(model, *(v[j] for v in views), deltas=deltas),
        lambda j: np.array(bank.main[j]),
        lambda image: detector.detect(image)[0],
        bank.e_dyn.detach().cpu().numpy(),
        face_basis(model.rig),
        bank.xy_dyn,
        calm,
        SplitSpec().dyn_check(),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    _write(args.out / "identity.json", report)
    Image.fromarray(sheet).save(args.out / "identity.jpg", quality=92)
    print(
        json.dumps(
            {
                k: report[k]
                for k in ("passed", "drift", "shape_percent", "speck_frames_percent")
            },
            indent=2,
        )
    )
    if not all(report["passed"].values()):
        raise SystemExit(
            "The head does not pass: "
            + ", ".join(k for k, ok in report["passed"].items() if not ok)
        )


if __name__ == "__main__":
    main()
