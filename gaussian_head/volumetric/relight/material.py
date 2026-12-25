"""What each splat is made of, independent of light, view and expression."""

from __future__ import annotations

import json
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np
import torch

SKIN, LIP, LID, EAR, EYE, TEETH, MOUTH, HAIR, CORNEA = range(9)
KINDS = ("skin", "lip", "lid", "ear", "eye", "teeth", "mouth", "hair", "cornea")
FLESH = (SKIN, LIP, LID, EAR)

# Median linear luminance given to the skin. One static light of unknown power
# cannot tell a pale face in dim light from a dark face in bright light, so this
# number is a convention and not a measurement.
SKIN_LUMINANCE = 0.33
LUMA = (0.2126, 0.7152, 0.0722)

# Allowed range and starting value for each kind, in the order of KINDS. F0 follows
# from the refractive indices of skin (1.40), water (1.33), enamel (1.62) and
# keratin (1.55). `coat` is a film of water, saliva or sebum over the surface. The
# film of an eye is smoother than its limit here. Splats half a millimeter apart on
# a ball of 8 mm turn by about 0.06 rad, and a narrower lobe would only sparkle.
RANGE = {
    "roughness": (
        (0.30, 0.25, 0.30, 0.30, 0.20, 0.12, 0.20, 0.18, 0.05),
        (0.75, 0.65, 0.75, 0.75, 0.70, 0.50, 0.60, 0.60, 0.06),
        (0.50, 0.42, 0.50, 0.50, 0.45, 0.25, 0.35, 0.35, 0.05),
    ),
    "specular": (
        (0.020, 0.020, 0.020, 0.020, 0.015, 0.030, 0.015, 0.030, 0.019),
        (0.045, 0.045, 0.045, 0.045, 0.030, 0.070, 0.035, 0.080, 0.021),
        (0.028, 0.028, 0.028, 0.028, 0.020, 0.055, 0.025, 0.046, 0.020),
    ),
    "coat": (
        (0.0, 0.0, 0.0, 0.0, 0.70, 0.0, 0.0, 0.0, 0.99),
        (0.6, 1.0, 0.8, 0.5, 1.00, 1.0, 1.0, 1e-6, 1.00),
        (0.1, 0.3, 0.1, 0.05, 0.98, 0.5, 0.6, 0.0, 1.00),
    ),
    "coat_roughness": (
        (0.15, 0.10, 0.12, 0.15, 0.18, 0.10, 0.10, 0.20, 0.18),
        (0.40, 0.35, 0.40, 0.40, 0.36, 0.25, 0.25, 0.40, 0.20),
        (0.28, 0.20, 0.25, 0.28, 0.24, 0.16, 0.16, 0.30, 0.19),
    ),
}
GLOSS = tuple(RANGE)
# Light that leaves elsewhere than it entered. Never lit from behind in the
# capture, so these are chosen by tissue and held fixed.
SCATTER = (
    (0.10, 0.045, 0.025),
    (0.16, 0.050, 0.040),
    (0.14, 0.060, 0.040),
    (0.30, 0.130, 0.080),
    (0.05, 0.040, 0.035),
    (0.12, 0.100, 0.080),
    (0.16, 0.050, 0.040),
    (0.00, 0.000, 0.000),
    (0.00, 0.000, 0.000),
)
KEPT = ("residual", "gloss", "kind", "corners", "bary")
CHANNELS = {
    "albedo": (3,),
    "roughness": (),
    "specular": (),
    "coat": (),
    "coat_roughness": (),
    "scatter": (3,),
    "normal": (2,),
}


@dataclass
class Channels:
    """Intrinsic channels of N points, plus the switch between surface and strand."""

    albedo: torch.Tensor
    roughness: torch.Tensor
    specular: torch.Tensor
    coat: torch.Tensor
    coat_roughness: torch.Tensor
    scatter: torch.Tensor
    normal: torch.Tensor
    hair: torch.Tensor

    def __getitem__(self, index):
        return Channels(*(getattr(self, f.name)[index] for f in fields(self)))


class Material(torch.nn.Module):
    """Unbounded parameters behind the bounded channels.

    Color is free per splat. The four gloss channels show only in a few views, so
    they live on the vertices of the mesh, as an offset from the starting value of
    the tissue, and each splat interpolates the three corners of its triangle.
    """

    def __init__(self, kind, corners, bary, vertices, normal=None):
        super().__init__()
        n = len(kind)
        for name, value in (("kind", kind), ("corners", corners), ("bary", bary)):
            self.register_buffer(name, value)
        low, high, start = torch.tensor([RANGE[k] for k in GLOSS]).permute(1, 2, 0)
        share = ((start - low) / (high - low)).clamp(0.02, 0.98)
        self.register_buffer("low", low)
        self.register_buffer("span", high - low)
        self.register_buffer("start", torch.logit(share))
        self.register_buffer("scatter", torch.tensor(SCATTER))
        self.color = torch.nn.Parameter(torch.zeros(n, 3))
        self.gloss = torch.nn.Parameter(torch.zeros(vertices, len(GLOSS)))
        self.normal = torch.nn.Parameter(
            torch.zeros(n, 2) if normal is None else normal.clone()
        )
        self.residual = torch.nn.Parameter(torch.zeros(n, 3))
        self.to(kind.device)

    @torch.no_grad()
    def set_albedo(self, value):
        self.color.copy_(torch.logit((value / 0.95).clamp(1e-4, 0.9999)))

    def channels(self, index=slice(None)):
        kind = self.kind[index]
        offset = self.gloss[self.corners[index].long()] * self.bary[index][..., None]
        gloss = (self.start[kind] + offset.sum(1)).sigmoid()
        gloss = self.low[kind] + self.span[kind] * gloss
        albedo = 0.95 * self.color[index].sigmoid()
        return Channels(
            albedo=albedo,
            # What passes through cannot also be reflected.
            scatter=torch.minimum(self.scatter[kind], 1.0 - albedo),
            normal=self.normal[index],
            hair=kind == HAIR,
            **dict(zip(GLOSS, gloss.unbind(1), strict=True)),
        )


def save(path, material, studio, **about):
    """One compressed file with plain arrays, readable without this package."""
    c = material.channels()
    arrays = {name: getattr(c, name) for name in CHANNELS}
    arrays |= {k: getattr(material, k) for k in KEPT}
    arrays |= {f"studio_{k}": v for k, v in studio.arrays().items()}
    about |= {
        "kinds": KINDS,
        "skin_luminance": SKIN_LUMINANCE,
        "light_frame": studio.frame,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".partial.npz")
    np.savez_compressed(
        partial,
        about=json.dumps(about),
        **{k: v.detach().cpu().numpy() for k, v in arrays.items()},
    )
    partial.replace(path)


def load(path, device="cpu"):
    """The material and studio light of a saved file, ready to shade or to refine."""
    from .light import Studio

    with np.load(path, allow_pickle=False) as z:
        z = {k: z[k] for k in z.files}
    about = json.loads(str(z.pop("about")))
    get = {k: torch.as_tensor(v, device=device) for k, v in z.items()}
    vertices = len(get["gloss"])
    m = Material(get["kind"], get["corners"], get["bary"], vertices, get["normal"])
    m.set_albedo(get["albedo"])
    with torch.no_grad():
        m.residual.copy_(get["residual"])
        m.gloss.copy_(get["gloss"])
    studio = {k[7:]: v for k, v in get.items() if k.startswith("studio_")}
    return m, Studio(about["light_frame"], **studio), about


def load_channels(path):
    """The seven intrinsic channels as float32 arrays, the binding of their frame, and
    what the file says about itself, such as the hash of its checkpoint.

    `normal` holds (u, v). See `frames.tangent_frames` for the exact frame.
    `residual` belongs to the studio light and is left out on purpose.
    """
    with np.load(path, allow_pickle=False) as z:
        about = json.loads(str(z["about"]))
        channels = {k: z[k].astype(np.float32) for k in CHANNELS}
        n = len(z["kind"])
        binding = {k: z[k] for k in ("kind", "corners", "bary")}
    for name, shape in CHANNELS.items():
        if channels[name].shape != (n, *shape) or not np.isfinite(channels[name]).all():
            raise ValueError(f"Expected finite {name} of shape {(n, *shape)}")
    return channels, binding, about
