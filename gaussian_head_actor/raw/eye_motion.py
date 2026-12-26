"""Refit the integrated eye and palpebral field on adjacent registered exposures.

Only appearance and geometry parameters of the native optical stack change.
No frame-conditioned input is added to the actor or its controller.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import torch

from ..volumetric.context import AssetContext, file_sha256
from ..volumetric.loader import restore_volumetric_model
from ..volumetric.optics import integrate
from ..volumetric.train.capture import RegisteredCapture
from ..volumetric.train.finetune import _write_candidate
from ..volumetric.train.losses import at_rate, radius_loss, robust
from .appearance_eyes import EyeSamples, _parameters
from .finish import source
from .ocular import aperture
from .pipeline import _write
from .visible_aperture import visibility_gains


def temporal_pairs(seq, gaze, visible):
    """Eligible second frames. Both exposures must be visible and in the same training take."""
    pairs = np.array(
        [
            i
            for start, stop in seq.split.segments
            for i in range(start + 1, stop)
            if i in visible and i - 1 in visible and not seq.check[i] and not seq.check[i - 1]
        ],
        dtype=np.int64,
    )
    if not len(pairs):
        raise ValueError("No adjacent visible training frames")
    gap = np.nan_to_num(seq.observed["eye_gap"])
    motion = np.linalg.norm(gaze[pairs] - gaze[pairs - 1], axis=1)
    lids = np.abs(gap[pairs] - gap[pairs - 1]).max(1)
    rapid = pairs[(motion > 1.6) | (lids > np.quantile(lids, 0.88))]
    return pairs, rapid


def exposure_loss(error, visibility, coords, weight):
    """Penalize a lid veil only where the observed aperture has high clearance."""
    u, v = coords
    photo = robust(error[v, u]).mean(1)
    veil = (0.966 - visibility[v, u].clamp(0.0, 1.0)).clamp_min(0.0)
    return ((0.41 * photo + 0.043 * veil + 0.038 * veil.square()) * weight).sum() / weight.sum().clamp_min(
        40.0
    )


def white_visibility_loss(error, rays, coords, weight):
    """Encourage globe visibility under a false veil, without rewarding extra shine.

    Require a real RGB shortfall and weak direct light. Both are detached
    confidence estimates. Only the projected globe coverage has a gradient.
    """
    if not weight.numel():
        return error.new_zeros(())
    u, v = coords
    light = rays.detach()[v, u, :3].mean(1)
    deficit = -error.detach()[v, u].mean(1)
    trust = ((deficit - 0.020) / 0.075).clamp(0.0, 1.0) * ((0.055 - light) / 0.035).clamp(0.0, 1.0)
    veil = (0.925 - rays[v, u, 3].clamp(0.0, 1.0)).clamp_min(0.0)
    return (weight * trust * (0.024 * veil + 0.020 * veil.square())).sum() / weight.sum().clamp_min(40.0)


def held_views(seq, visible):
    """Enumerate all visible held studies, including zero-glint closures."""
    studies = seq.ranges[len(seq.split.segments) :]
    if len(studies) != 4:
        raise ValueError("Expected four held expression studies")
    selected = []
    for start, stop in studies:
        views = [i for i in range(start, stop) if not seq.check[i] and i in visible]
        if not views:
            raise ValueError("Missing visible training observations for a held study")
        selected.extend(views)
    return np.array(selected, dtype=np.int64), studies[0]


class MotionSamples(EyeSamples):
    def __init__(self, cap, actor, device):
        super().__init__(cap, actor, device)
        self.pairs, self.rapid = temporal_pairs(cap.sequence, cap.g, self.boxes)
        self.torso = actor.x.new_zeros((self.count, 6))
        self.torso[: len(cap.torso)] = actor.x.new_tensor(cap.torso)
        self.apertures = {}
        self.held, self.closure = held_views(cap.sequence, self.boxes)

    def window(self, rng, step):
        # Interleave shuffled complete passes through each held study. The
        # lighting sampler alone can miss every fully closed observation.
        if step % 6 == 0:
            index = (step // 6 - 1) % len(self.held)
            if index == 0:
                rng.shuffle(self.held)
            return (int(self.held[index]),)
        if rng.random() < 0.35:
            pool = self.rapid if rng.random() < 0.52 and len(self.rapid) else self.pairs
            i = int(rng.choice(pool))
            return i - 1, i
        return (self.draw(rng),)

    def render(self, net, i):
        self.verify(i)
        e, g, W, K = self.args(i)
        net.tissue.effort = e[:200]
        net.torso = self.torso[i]
        field, penalty, _, _, _ = net.field(e, g, W)
        A = net.A
        rgb, _, rays, _ = integrate(
            field, W, K, A.bg, 720, A.eps, A.globe, net.reflection.packet, witness=True
        )
        target = self.target(i)
        loss = self.cost(i, rgb, target) + penalty
        error = rgb - target
        if self.closure[0] <= i < self.closure[1]:
            # The first held take is a photographed closure. Do not infer
            # exposed sclera from landmark noise on this specific take.
            box = self.boxes[i]
            loss = loss + 0.085 * rays[box][..., 3].clamp(0.0, 1.0).mean()
        elif i < self.S.size:
            if i not in self.apertures:
                coords, channels = aperture(self.S, i)
                extra, gain = visibility_gains(self.S, i, coords, channels[:, 0])
                self.apertures[i] = (
                    torch.as_tensor(coords, device=self.dev, dtype=torch.long).T,
                    A.x.new_tensor(channels[:, 0]),
                    torch.as_tensor(extra, device=self.dev, dtype=torch.long).T,
                    A.x.new_tensor(gain),
                )
            # The witness channels are reflected RGB followed by composited globe coverage.
            measured, evidence, extra, gain = self.apertures[i]
            loss = loss + exposure_loss(error, rays[..., 3], measured, evidence)
            if gain.numel():
                loss = loss + white_visibility_loss(error, rays, extra, gain)
            box = self.boxes[i]
            loss = loss + 1.8 * radius_loss(rgb[box], target[box])
        return loss, error

    def objective(self, net, window):
        previous = None
        total = 0.0
        for i in window:
            loss, error = self.render(net, i)
            if previous is not None:
                # Difference of residuals = rendered change minus photographed
                # change. A rapid saccade should not be penalized for moving.
                box = self.boxes[i]
                loss = loss + 2.15 * robust(error[box] - previous[box]).mean()
            previous = error
            total = total + loss / len(window)
        return total


def validate_parent(actor, inputs):
    receipt = json.loads(actor.with_name("fit.json").read_text(encoding="utf-8"))
    if receipt["checkpoint_sha256"] != inputs["checkpoint"]:
        raise ValueError("Expected the original combined actor checkpoint")
    for key, value in inputs.items():
        if key != "checkpoint" and receipt["source"][key] != value:
            raise ValueError(f"Combined actor and temporal inputs disagree on {key}")


def fit(actor, capture, out, *, steps=6600, seed=265211):
    if steps < 1:
        raise ValueError("Positive refinement step count required")
    actor = Path(actor).resolve()
    ctx = AssetContext.from_json(actor)
    cap = RegisteredCapture.from_json(capture)
    inputs = source(ctx, cap)
    validate_parent(actor, inputs)
    root = Path(out).resolve()
    root.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda")
    net = restore_volumetric_model(ctx, device=dev).eval().requires_grad_(False)
    samples = MotionSamples(cap, net.A, dev)
    groups = _parameters(net, True)
    params = [p.requires_grad_() for group, _ in groups for p in group]
    opt = torch.optim.Adam(
        [dict(params=group, lr=lr, start=lr) for group, lr in groups], eps=1e-9, fused=True
    )
    start = time.perf_counter()
    used = []
    for step in range(1, steps + 1):
        window = samples.window(rng, step)
        used.append(window)
        opt.zero_grad(set_to_none=True)
        at_rate(opt, 0.68 * min(0.37 + step / 160.0, 1.0) * (0.56 + 0.44 * np.cos(step / steps * np.pi)))
        loss = samples.objective(net, window)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 0.32, foreach=True, error_if_nonfinite=True)
        opt.step()
        if step == 1 or step == steps or step % 100 == 0:
            print(
                "eye motion",
                step,
                window,
                "loss",
                round(loss.item(), 6),
                "norm",
                round(norm.item(), 6),
                "seconds",
                round(time.perf_counter() - start, 1),
                flush=True,
            )
    changes = {k: p.detach().cpu() for k, p in net.named_parameters() if p.requires_grad}
    if len(changes) != len(params) or not all(
        k.startswith(("reflection.", "lens.", "lid_field.")) for k in changes
    ):
        raise ValueError("Unexpected trainable tensors in eye refinement")
    dest = root / "response.pt"
    _write_candidate(ctx.checkpoint, dest, changes, steps)
    _write(root / "used.json", used)
    _write(
        root / "fit.json",
        dict(
            source=inputs,
            seed=seed,
            steps=steps,
            updated=sorted(changes),
            checkpoint_sha256=file_sha256(dest),
        ),
    )
    candidate = replace(ctx, checkpoint=dest)
    restored = restore_volumetric_model(candidate, device="cpu").state_dict()
    if any(not torch.equal(restored[k], v) for k, v in changes.items()):
        raise ValueError("Eye refinement changed on reload")
    _write(root / "actor.json", asdict(candidate))
    return root / "actor.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actor", type=Path)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=6600)
    args = parser.parse_args()
    torch.set_num_threads(2)
    fit(args.actor, args.capture, args.out, steps=args.steps)


if __name__ == "__main__":
    main()
