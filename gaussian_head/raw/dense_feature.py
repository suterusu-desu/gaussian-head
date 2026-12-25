"""Optional frozen features that tell a pixel's surroundings apart between two takes.

A patch of smooth skin looks like the next one, and a patch seen from far above
no longer looks like itself. The tokens of a vision transformer see the whole
face, so they find the right place to within a few pixels. There the patch is
registered again. Matches inside one take do not need this.

The tokens hold more than identity. Within one take the true matches are known
from small steps, and Fisher's linear discriminant keeps the directions in which
different places differ more than one place seen twice (DMap, arXiv:2612.35478).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

MODEL = "vit_small_patch14_dinov2.lvd142m"
PATCH = (
    14  # side of a token of the model, which is laid over one cell of the match grid
)
BLOCKS = (
    8,
    11,
)  # tokens of an inner block keep more position, the last one more meaning


def load_backbone(device="cuda"):
    """DINOv2 ViT-S/14 from timm, or nothing when it cannot be had."""
    try:
        import timm

        model = timm.create_model(
            MODEL, pretrained=True, num_classes=0, dynamic_img_size=True
        )
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        print("Matching patches alone, no DINOv2 features:", error, flush=True)
        return None
    model = model.eval().requires_grad_(False).to(device)
    settings = model.pretrained_cfg
    mean, std = (
        torch.tensor(settings[key], device=device)[:, None, None]
        for key in ("mean", "std")
    )

    def tokens(images):
        with torch.autocast(images.device.type, dtype=torch.bfloat16):
            found = model.forward_intermediates(
                (images - mean) / std,
                indices=list(BLOCKS),
                norm=True,
                intermediates_only=True,
            )
        return torch.cat([F.normalize(t.float(), dim=1) for t in found], 1)

    return tokens


def _read(tokens, index, xy):
    """Interpolated tokens (P, C) of images `index` at cell coordinates xy (P, 2)."""
    h, w = tokens.shape[1:3]
    low = xy.floor()
    part, low = xy - low, low.long()
    value = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            x = (low[:, 0] + dx).clamp(0, w - 1)
            y = (low[:, 1] + dy).clamp(0, h - 1)
            share = (part[:, 0] if dx else 1 - part[:, 0]) * (
                part[:, 1] if dy else 1 - part[:, 1]
            )
            value = value + share[:, None] * tokens[index, y, x].float()
    return value


def discriminant(a, b, size=128):
    """Mean and projection that keep what tells places apart, from matching tokens a and b."""
    a, b = a.double(), b.double()
    mean = 0.5 * (a.mean(0) + b.mean(0))
    a, b = a - mean, b - mean
    within = (a - b).T @ (a - b) / (2 * len(a))
    total = (a.T @ a + b.T @ b) / (2 * len(a))
    eye = torch.eye(len(mean), dtype=mean.dtype, device=mean.device)
    ridge = 0.01 * total.diagonal().mean()
    root = torch.linalg.cholesky(within + ridge * eye)
    half = torch.linalg.solve_triangular(root, total, upper=False)
    whole = torch.linalg.solve_triangular(root, half.T, upper=False)
    _, axes = torch.linalg.eigh(0.5 * (whole + whole.T))
    keep = axes[:, -min(size, len(mean)) :]
    return mean, torch.linalg.solve_triangular(root.T, keep, upper=True).T


class FeatureMatcher:
    """Follows pixels between takes like `Matcher`, from a predicted and from a recognized place."""

    def __init__(self, views, edges, backbone, *, gap=8):
        self.matcher, self.stride = views.matcher, views.stride
        self.device, self.shape = views.device, views.shape
        known = views.spread(views.valid[..., None].float())[..., 0] > 0
        source, target, match, root = edges[gap]
        # A frame in `gap` is enough to learn from, and all of them would fill the memory.
        some = torch.arange(0, len(views.frames), gap, device=self.device)
        first = source % gap == 0
        source, target = source[first], target[first]
        good = root[first].abs().sum((-1, -2)) > 0
        e, k = torch.nonzero(good, as_tuple=True)
        p, q = views.pixel[source[e], k], match[first][e, k]
        self.tokens = self._extract(views.frames, some, backbone)
        a, b = (
            _read(self.tokens, i // gap, xy / self.stride - 0.5)
            for i, xy in ((source[e], p), (target[e], q))
        )
        self.basis = discriminant(a, b)
        self.tokens = self._extract(
            views.frames, torch.arange(len(views.frames)), backbone, self.basis
        )
        # Cells of the backdrop never match.
        self.tokens *= known[..., None]
        # The known matches also tell how sharp the similarity should be.
        pick = torch.arange(0, len(e), max(1, len(e) // 20_000), device=self.device)
        source, target, p, q = source[e][pick], target[e][pick], p[pick], q[pick]
        trials = []
        for self.sharpness in (5.0, 10.0, 20.0, 40.0):
            near, sure = self.locate(source, target, p, q)
            miss = float((near - q).norm(dim=1)[sure].median()) if sure.any() else 1e9
            trials.append((miss, self.sharpness, float(sure.float().mean())))
        self.spread, self.sharpness, self.found = min(trials)

    @torch.no_grad()
    def _extract(self, frames, ids, backbone, basis=None, batch=8):
        """Tokens (N, h, w, C), one per cell of the match grid."""
        h, w = self.shape
        kind = torch.float16 if "cuda" in str(self.device) else torch.float32
        result = []
        for part in ids.cpu().split(batch):
            image = torch.as_tensor(frames[part.numpy()], device=self.device)
            image = image[:, : h * self.stride, : w * self.stride].permute(0, 3, 1, 2)
            image = F.interpolate(
                image.float() / 255.0,
                size=(h * PATCH, w * PATCH),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
            tokens = backbone(image).permute(0, 2, 3, 1).float()
            if basis is not None:
                mean, project = (t.float() for t in basis)
                tokens = F.normalize((tokens - mean) @ project.T, dim=-1)
            result.append(tokens.to(kind))
        return torch.cat(result)

    def _seek(self, source, target, p, q, reach):
        """Best cell near q, moved to the center of the similarity around it."""
        h, w = self.shape
        axis = torch.arange(-reach, reach + 1, device=p.device)
        offset = torch.stack(torch.meshgrid(axis, axis, indexing="xy"), -1).view(-1, 2)
        wanted = F.normalize(_read(self.tokens, source, p / self.stride - 0.5), dim=1)
        cell = (q / self.stride - 0.5).round().long()[:, None] + offset
        inside = (cell >= 0).all(-1) & (cell[..., 0] < w) & (cell[..., 1] < h)
        x, y = cell[..., 0].clamp(0, w - 1), cell[..., 1].clamp(0, h - 1)
        there = self.tokens[target[:, None], y, x].to(wanted)
        like = (there @ wanted[..., None])[..., 0]
        like = like.masked_fill(~inside, -1.0)
        best = like.argmax(1)
        close = (offset[best][:, None] - offset).abs().amax(-1) <= 1
        share = (like * self.sharpness).masked_fill(~close, -torch.inf).softmax(1)
        found = (cell.float() * share[..., None]).sum(1)
        return (found + 0.5) * self.stride, like.gather(1, best[:, None])[:, 0]

    @torch.no_grad()
    def locate(self, source, target, p, q, *, reach=4, least=0.3, chunk=8192):
        """Place that looks like p within `reach` cells of q, and whether p is found from there."""
        near, sure = torch.empty_like(q), torch.empty(len(q), dtype=torch.bool)
        sure = sure.to(q.device)
        for part in torch.arange(len(p), device=p.device).split(chunk):
            s, t = source[part], target[part]
            near[part], like = self._seek(s, t, p[part], q[part], reach)
            home, _ = self._seek(t, s, near[part], p[part], reach)
            back = (home - p[part]).norm(dim=1)
            sure[part] = (like > least) & (back < self.stride)
        return near, sure

    def follow(self, source, target, p, q, warp=None, **options):
        """Matches and information like `Matcher.follow`.

        Two registrations that end in different places cancel each other, and so
        does one that features clearly place elsewhere.
        """
        if warp is None:
            warp = torch.eye(2, device=p.device, dtype=p.dtype).expand(len(p), 2, 2)
        near, sure = self.locate(source, target, p, q)
        found, root = self.matcher.follow(source, target, p, q, warp, **options)
        options["iterations"] = ((1, 4), (0, 4))
        again, other = self.matcher.follow(source, target, p, near, warp, **options)
        other = other * sure[:, None, None]
        first, second = (r.abs().sum((-1, -2)) > 0 for r in (root, other))
        apart = (found - again).norm(dim=1)
        lost = first & second & (apart > 1.0)
        lost |= (
            first & ~second & sure & ((found - near).norm(dim=1) > 1.5 * self.stride)
        )
        use = second & ~first
        found = torch.where(use[:, None], again, found)
        root = torch.where(use[:, None, None], other, root)
        return found, root * ~lost[:, None, None]
