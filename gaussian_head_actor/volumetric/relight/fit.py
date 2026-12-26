"""Separate the studio light from the material, given frozen splats.

What the pictures decide: a light that stays with the camera falls on the same
skin from another side in every view, so shading and albedo come apart. Highlights
move over the skin, which gives the gloss. What they do not decide is the scale
of albedo against light, the common tint of both, and how tissue lets light pass.
Those come from `SKIN_LUMINANCE`, `Priors` and `material.SCATTER`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import torch
from torch.utils.checkpoint import checkpoint

from ..train.losses import fullres_dssim, robust, sobel_edge_loss
from .frames import patches, surface_edges
from .material import CORNEA, EAR, FLESH, KINDS, LUMA, SKIN, SKIN_LUMINANCE
from .render import encode, views
from .shading import shade

CHUNK = 50_000  # splats shaded at once


@dataclass(frozen=True)
class Priors:
    """Weights of everything that the photographs decide poorly or not at all."""

    hue: float = 0.03  # neighboring albedo keeps its hue
    contrast: float = 0.01  # and changes its brightness only in few places
    leak: float = 0.01  # albedo must not follow the irradiance over 15 mm patches
    anchor: float = 1.0  # scale and white balance, see SKIN_LUMINANCE
    tone: float = 3.0  # skin is nowhere much lighter than, or unlike, most of it
    smooth: float = 0.002  # neighboring cells of the studio light
    white: float = 0.02  # no part of the light has much of a tint
    gloss: float = 0.002  # gloss stays near its tissue
    residual: float = 0.25  # painted light is expensive
    normal: float = 0.02  # normals stay near the measured surface
    even: float = 0.2  # and bend together with their neighbors


@dataclass
class Shot:
    """One photograph: which pose and clip, the splats as its camera sees them."""

    pose: int
    clip: int
    view: object  # Pose
    W: torch.Tensor
    K: torch.Tensor
    photo: torch.Tensor | None = None  # sRGB


def luminance(color):
    return color @ color.new_tensor(LUMA)


def correlation(a, b):
    a, b = a - a.mean(), b - b.mean()
    return (a * b).sum() / (a.square().sum() * b.square().sum()).sqrt().clamp_min(1e-9)


def patch_means(values, patch, use):
    """Mean of (N,) values in every patch with at least 20 members in use."""
    n = int(patch.max()) + 1
    count = values.new_zeros(n).index_add(0, patch[use], use[use].to(values))
    total = values.new_zeros(n).index_add(0, patch[use], values[use])
    good = count >= 20
    return total[good] / count[good]


@torch.no_grad()
def survey(material, studio, pose, seen, cameras):
    """Mean irradiance and mean share of highlight of every splat over the cameras.

    The share is taken against a body of the conventional skin tone, so that it does
    not depend on the albedo it is later compared with.

    Each camera counts by how squarely it faces the splat, much as the colors of
    the trained head average the views that saw it.
    """
    c = material.channels()
    white = replace(c, albedo=torch.ones_like(c.albedo))
    received, glossy = torch.zeros_like(pose.x), torch.zeros(len(pose.x)).to(pose.x)
    total = torch.full_like(glossy, 1e-6)
    for W in cameras:
        v = views(pose, W)
        for ids in torch.arange(len(pose.x), device=pose.x.device).split(CHUNK):
            rays, n = studio.rays(seen[ids], 0, W), pose.normal[ids]
            parts = shade(white[ids], n, pose.axis[ids], v[ids], rays, parts=True)
            facing = torch.where(pose.hair[ids], 0.5, (n * v[ids]).sum(1).clamp_min(0))
            body = SKIN_LUMINANCE * luminance(parts["body"])
            shine = luminance(parts["highlight"])
            received[ids] += facing[:, None] * parts["body"] * math.pi
            glossy[ids] += facing * shine / (shine + body).clamp_min(1e-6)
            total[ids] += facing
    return received / total[:, None], glossy / total


@torch.no_grad()
def visible(pose, W, K, size, draw):
    """Splats that change at least a thousandth of a pixel in this view."""
    with torch.enable_grad():
        probe = torch.zeros(len(pose.x), 1, device=pose.x.device, requires_grad=True)
        image = draw(pose.x, pose.q, pose.s, pose.o, probe, W, K, size)[0]
        weight = torch.autograd.grad(image.sum(), probe)[0][:, 0]
    return torch.nonzero(weight > 1e-3)[:, 0]


def studio_picture(material, studio, shot, seen, background, size, draw, paint=True):
    """The photograph as the model explains it, in linear light."""
    pose = shot.view.bent(material.normal)
    ids, view = visible(pose, shot.W, shot.K, size, draw), views(pose, shot.W)

    def part(i):
        light = studio.rays(seen[i], shot.clip, shot.W)
        return shade(material.channels(i), pose.normal[i], pose.axis[i], view[i], light)

    # A splat meets more than a hundred light samples. Keep no graph of that, but
    # shade once more on the way back.
    color = torch.cat(
        [checkpoint(part, i, use_reentrant=False) for i in ids.split(CHUNK)]
    )
    if paint:
        gain = studio.gains[shot.clip - 1].exp() if shot.clip else 1.0
        color = color + material.residual[ids] * gain
    color = torch.zeros_like(pose.x).index_copy(0, ids, color)
    image, alpha = draw(pose.x, pose.q, pose.s, pose.o, color, shot.W, shot.K, size)
    return image + (1.0 - alpha[..., None]) * background


def photo_loss(image, target, features=None):
    """Distance in display values. A clipped highlight may be brighter than white."""
    found = encode(image)
    found = torch.where(target >= 0.995, found.clamp(max=1.0), found)
    loss = 0.8 * (found - target).abs().mean() + 0.2 * fullres_dssim(found, target)
    loss = loss + 0.04 * sobel_edge_loss(found, target)
    return loss if features is None else loss + 0.02 * features(found, target)


def prior_loss(material, studio, received, graph, p, normal):
    """The assumptions listed in `Priors`. `received` is the irradiance of late."""
    (i, j, weight), patch = graph
    skin = material.kind == SKIN
    albedo = 0.95 * material.color.sigmoid()
    log = torch.log(albedo + 1e-3)
    level = log.mean(1)
    step, jump = log[i] - log[j], level[i] - level[j]
    share = weight / weight.sum().clamp_min(1e-6)
    loss = p.hue * (share[:, None] * robust(step - jump[:, None], 0.01)).sum()
    loss = loss + p.contrast * (share * robust(jump, 0.03)).sum()
    tone = luminance(albedo[skin]).median()
    loss = loss + p.anchor * torch.log(tone / SKIN_LUMINANCE).square()
    # Where hair blocks a little too much light, as at ears and temples, the skin
    # would turn white to make up for it. Moles, brows and stubble may be darker.
    flesh = skin | (material.kind == EAR)
    usual = log[skin].median(0).values.detach()
    apart = log[flesh] - usual
    lighter = apart.mean(1)
    tint = (apart - lighter[:, None]).abs().amax(1) * (lighter.detach() > -1.0)
    loss = loss + p.tone * (
        (lighter - math.log(1.4)).clamp_min(0).square().mean()
        + (tint - 0.25).clamp_min(0).square().mean()
    )
    if received is not None:
        mean = patch_means(level, patch, skin)
        light = patch_means(torch.log(received.mean(1) + 1e-3), patch, skin)
        if len(mean) > 3:
            loss = loss + p.leak * correlation(mean, light).square()
        mean = received.mean() / math.pi
        loss = loss + p.residual * material.residual.abs().mean() / mean
    cells = studio.cells
    loss = loss + p.smooth * (cells[:, None] - cells[studio.near]).square().mean()
    # Light and albedo can trade a common tint. The camera was balanced to the light,
    # so its whole power is white, that of the lamps included.
    power = 4.0 * math.pi * cells.exp().mean(0) + studio.lamps.exp().sum(0)
    balance = torch.log(power) - torch.log(power).mean()
    loss = loss + p.anchor * balance.square().sum()
    for part in (cells, studio.lamps):
        if len(part):
            tint = part - part.mean(1, keepdim=True)
            loss = loss + p.white * tint.square().mean()
    loss = loss + p.gloss * material.gloss.square().mean()
    if material.normal.requires_grad:
        loss = loss + p.normal * (material.normal - normal).square().mean()
        change = (material.normal[i] - material.normal[j]).square().sum(1)
        loss = loss + p.even * (share * change).sum()
    return loss


@torch.no_grad()
def first_guess(material, studio, color):
    """One albedo per tissue and one even light that together match the mean color."""
    skin = color[material.kind == SKIN].median(0).values
    bright = float(luminance(skin)) / SKIN_LUMINANCE
    studio.cells.fill_(math.log(max(bright, 1e-3)))
    albedo = torch.full_like(color, 0.004)
    for k in range(len(KINDS)):
        use = material.kind == k
        if use.any() and k != CORNEA:
            albedo[use] = (color[use].median(0).values / bright).clamp(0.004, 0.9)
    material.set_albedo(albedo)


def fit(
    material,
    studio,
    poses,
    sample,
    cameras,
    color,
    draw,
    background,
    *,
    warm=300,
    steps=3000,
    size=720,
    priors=Priors(),
    lamps=4,
    features=None,
    log=print,
):
    """Light first with one albedo per tissue, then light and material together.

    `poses` holds (pose, visibility) pairs, the resting one first, and `sample(step)`
    returns a `Shot`. `color` is the mean linear color of each splat over `cameras`
    in the capture.
    """
    first_guess(material, studio, color)
    rest, rest_seen = poses[0]
    graph = surface_edges(rest.x, material.kind), patches(rest.x, material.kind)
    normal = material.normal.detach().clone()
    history, received = [], None

    def descend(optimizer, step, late=None):
        optimizer.zero_grad(set_to_none=True)
        shot = sample(step)
        image = studio_picture(
            material, studio, shot, poses[shot.pose][1], background, size, draw
        )
        photo = photo_loss(image, shot.photo, late)
        prior = prior_loss(material, studio, received, graph, priors, normal)
        (photo + prior).backward()
        optimizer.step()
        history.append(float(photo.detach()))
        return f"photo {history[-1]:.4f} prior {float(prior.detach()):.4f}"

    material.requires_grad_(False)
    light = torch.optim.Adam([studio.cells, studio.gains], lr=0.05)
    for step in range(warm):
        said = descend(light, step)
        if step % 100 == 0 or step == warm - 1:
            log(f"light {step}/{warm} {said}")
    studio.focus(lamps)

    # Divide the light out of the captured color, within reason for the tissue.
    received = survey(material, studio, rest, rest_seen, cameras)[0]
    guess = 0.95 * material.color.sigmoid()
    found = color * math.pi / received.clamp_min(1e-3)
    found = torch.minimum(torch.maximum(found, guess / 4), guess * 4)
    # Only the product with the light is known. Start on the scale convention.
    scale = SKIN_LUMINANCE / luminance(found[material.kind == SKIN]).median()
    material.set_albedo(found * scale)
    studio.dim(scale)
    received = received / scale

    rates = {
        0.02: [material.color],
        0.01: [material.gloss, *studio.parameters()],
        2e-3: [material.normal],
        5e-4: [material.residual],
    }
    both = torch.optim.Adam(
        [{"params": p, "lr": r, "start": r} for r, p in rates.items()], eps=1e-12
    )
    material.requires_grad_(True)
    material.normal.requires_grad_(False)
    for step in range(steps):
        share = step / steps
        if step == int(0.6 * steps):
            # Normals move last, once light and color are close.
            material.normal.requires_grad_(True)
        if step and step % 250 == 0:
            now = rest.bent(material.normal.detach())
            received = survey(material, studio, now, rest_seen, cameras)[0]
        for group in both.param_groups:
            group["lr"] = group["start"] * (
                0.1 + 0.45 * (1 + math.cos(math.pi * share))
            )
        said = descend(both, warm + step, features if share > 0.75 else None)
        if step % 250 == 0 or step == steps - 1:
            log(f"both {step}/{steps} {said}")
    material.requires_grad_(False)
    studio.requires_grad_(False)
    return history


@torch.no_grad()
def separation(material, studio, pose, seen, cameras, color):
    """Numbers that show how much studio light is left in the material.

    `color` is the mean linear color of each splat in the capture. Its correlation
    with the irradiance is what no separation at all would give.
    """
    pose = pose.bent(material.normal)
    received, glossy = survey(material, studio, pose, seen, cameras)
    skin = material.kind == SKIN
    flesh = torch.isin(material.kind, material.kind.new_tensor(FLESH))
    albedo = 0.95 * material.color.sigmoid()
    log = lambda t: torch.log(luminance(t) + 1e-3)[skin]
    tone, light, before, shine = log(albedo), log(received), log(color), glossy[skin]

    # What a highlight would add to the albedo if it were painted in completely.
    painted = SKIN_LUMINANCE * shine / (1.0 - shine).clamp_min(0.1)
    # Skin under dense hair gets almost no light, and says nothing about highlights.
    lit = light > light.median() + math.log(0.1)

    def highlight_left(values):
        """Share of the highlight found in (N, 3) albedo, beside what follows the light."""
        columns = torch.stack((torch.ones_like(light), light, painted), 1)[lit].double()
        target = luminance(values)[skin][lit].double()[:, None]
        return float(torch.linalg.lstsq(columns, target).solution[2, 0])

    paint, whole = material.residual.abs(), albedo * received / math.pi
    return {
        "albedo_follows_light": float(correlation(tone, light)),
        "capture_follows_light": float(correlation(before, light)),
        # 1 when the highlights are painted into the albedo completely, 0 when not.
        "highlight_left_in_albedo": highlight_left(albedo),
        "highlight_in_capture": highlight_left(
            color * math.pi / received.clamp_min(1e-3)
        ),
        "highlight_share": float(shine.mean()),
        "residual_share_flesh": float(paint[flesh].mean() / whole[flesh].mean()),
        "residual_share": float(paint.mean() / whole.mean()),
        "skin_albedo": [round(float(v), 4) for v in albedo[skin].median(0).values],
        "albedo_spread": float(tone.std()),
        "capture_spread": float(before.std()),
        "light_spread": float(light.std()),
        "clip_gains": [[round(float(v), 3) for v in g] for g in studio.gains.exp()],
    }
