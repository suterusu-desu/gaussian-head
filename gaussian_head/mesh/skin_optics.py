# SPDX-License-Identifier: MIT
"""Bind the dermis and microrelief ports to the GNM skin atlas.

Three separations are kept throughout. Pigment is what survives without a light.
Relief is what the normal map can show at one texel. Roughness is the slope energy
below that texel. Nothing here multiplies pigment by occlusion or blurs light: the
path tracer already integrates both.
"""

import numpy as np

from ._support.dermis import chromophore_gain, chromophores, lean, narrow
from .projection import ramp
from .relief import relax


def edges(quads):
    """Unique undirected quad edges."""
    a = np.sort(np.stack((quads, np.roll(quads, -1, axis=1)), 2).reshape(-1, 2), 1)
    return np.unique(a, axis=0)


def _extend(value, pairs, steps, op):
    out = value.copy()
    for _ in range(steps):
        last = out.copy()
        op.at(out, pairs[:, 0], last[pairs[:, 1]])
        op.at(out, pairs[:, 1], last[pairs[:, 0]])
    return out


def closing(value, pairs, steps):
    """Grey closing over mesh rings. Fills dark lines narrower than twice ``steps``."""
    if steps < 1 or value.ndim != 1 or not np.isfinite(value).all():
        raise ValueError("Expected a finite scalar field and a positive radius")
    grown = _extend(value, pairs, steps, np.maximum)
    return np.maximum(value, _extend(grown, pairs, steps, np.minimum))


def clear_shadow(log_albedo, zone, pairs, adj, *, steps=9, onset=0.02, full=0.09):
    """Replace narrow baked shadow by the reflectance on either side of it.

    A cast shadow the light solve could not explain ends up in the dye as a dark
    line. Dye does not know where the jaw is, so a dark line inside ``zone`` is not
    dye. Trusted neighbours are carried across by harmonic continuation, in all
    three bands, so the filled skin takes the hue of its surroundings as well.
    Returns the corrected field and the weight of the change.
    """
    luma = log_albedo @ np.array([0.3, 0.6, 0.1])
    smooth = relax(luma, adj, 3)
    depth = closing(smooth, pairs, steps) - smooth
    weight = np.clip(relax(ramp((depth - onset) / (full - onset)), adj, 3) * 1.5, 0, 1)
    weight = weight * np.clip(zone, 0, 1)
    trust = (1 - weight)[:, None]
    out = log_albedo.copy()
    for _ in range(320):
        out = trust * log_albedo + (1 - trust) * (adj @ out)
    return out, weight


def separate(tone, red_green, green_blue, red):
    """Dye and relief from one registered still band.

    ``tone`` is log luminance contrast and the ratios are log R/G and log G/B. Gloss
    and shading move the bands together, so they are returned as relief contrast.
    """
    green = tone - 0.3 * red_green + 0.1 * green_blue
    rgb = np.column_stack((green + red_green, green, green - green_blue))
    return chromophores(rgb, red)


def tail(contrast, onset):
    """Contrast darker than any plausible relief shading: hair, moles, open pores."""
    return np.minimum(contrast + onset, 0)


def dye(concentration, dark, red, *, limit=0.30):
    """Bounded relative gain on measured pigment. Even skin returns one."""
    return chromophore_gain(concentration, red, limit=limit) * np.exp(dark)[:, None]


def level(contrast, rms, noise):
    """Unit-variance relief evidence and its share of the observed energy.

    The stills show relief only where the lamp grazes or reflects. Dividing by the
    local contrast makes one relief field out of lit and shaded skin. The share
    falls to zero where the band holds nothing but sensor noise.
    """
    energy = np.square(rms)
    share = energy / (energy + noise**2)
    return contrast / np.sqrt(energy + noise**2), share


def partition(slopes, lobe, inside, *, window, texel_sigma=0.55, floor=0.26):
    """Split one apparent lobe into a filtered normal and the roughness beneath it.

    ``lobe`` is the roughness of the skin seen from afar, relief included. The map
    carries what a texel can hold and roughness keeps the rest, so the total does
    not depend on viewing distance or on the size of the atlas. ``window`` is the
    radius in texels over which the resolved slope energy is averaged.
    """
    import cv2

    mean, _ = lean(slopes, texel_sigma)
    mean[~inside] = 0
    mass = cv2.GaussianBlur(inside.astype("f4"), (0, 0), window)
    power = cv2.GaussianBlur(
        (np.square(mean).sum(2) * inside).astype("f4"), (0, 0), window
    ) / np.maximum(mass, 1e-3)
    resolved = np.minimum(power, 0.92 * lobe**4)
    # A wet rim is already sharper than the floor. It keeps its own lobe.
    rough = narrow(lobe, resolved, np.minimum(floor, lobe))
    return mean, rough.astype("f4"), power


def lip_border(distance, lower, side, *, definition=0.5, softness=0.12):
    """Vermilion coverage from the signed distance (mm) inside the lip outline.

    Port of ``lipBorder`` in Humanoit ``src/portrait/vermilion.js`` (MIT), without the
    lipstick controls. ``lower`` is 1 on the lower bank and ``side`` runs from 0 at the
    midline to 1 near the corners. No lip scan is read: relief stays with the stills.
    """
    width = 0.94 - 0.33 * definition
    width = width + softness * (6.15 - 2.55 * lower + 1.12 * side)
    d = distance + softness * (0.26 + 0.87 * lower) * (1 - side)
    t = np.clip((d + 0.82 * width) / (1.98 * width), 0, 1)
    return t * t * (3 - 2 * t)


def lip_layer(log_albedo, lip, distance, lower, side, adj, *, steps=240):
    """Finite Kubelka-Munk vermilion over the facial skin continued beneath it.

    The measured lip colour is the reflectance of the full layer, so the middle of the
    lip keeps it exactly. Only the border, where the layer thins, is composed anew.
    """
    from ._support.dermis import vermilion

    keep = np.clip(1 - 1.4 * lip, 0, 1)[:, None] * (distance < -1.2)[:, None]
    skin = log_albedo.copy()
    full = (1 - np.clip(1.4 * (1 - lip), 0, 1))[:, None] * (distance > 0.9)[:, None]
    dye = log_albedo.copy()
    for _ in range(steps):
        skin = keep * log_albedo + (1 - keep) * (adj @ skin)
        dye = full * log_albedo + (1 - full) * (adj @ dye)
    zone = ramp((distance + 3.5) / 1.5)[:, None] * (1 - full)
    cover = lip_border(distance, lower, side)
    mixed = np.log(np.maximum(vermilion(np.exp(skin), np.exp(dye), cover), 1e-4))
    return log_albedo + zone * (mixed - log_albedo), cover
