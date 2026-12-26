"""Rest-space material support and posed lower oral contact in GNM millimetres."""

import torch
from torch.nn.functional import normalize


def fade(value):
    u = value.clamp(0., 1.)
    return u.square() * (3. - 2. * u)


def coverage(points):
    """Do not project facial expression banks through the mandible onto the neck.

    Preserve mobile anterior chin and front cheek, feather out toward the
    submental turn, ear and sideburn. This affects shared offsets only.
    """
    x, y, z = points.unbind(1)
    lateral = (x - 4.).abs()
    front = fade((-z - 27.) / 36.)
    cheek = fade((62. - lateral) / 16.)
    chin = fade((122. - y) / 15.)
    return (front * cheek * chin)[:, None]


def rigid_slivers(points, scales, color, fixed):
    """Reject thin pale backing discs assigned to rigid hair inside the cheek.

    Keep actual filaments, the hairline, sideburns and the ear silhouette.
    """
    x, y, z = points.unbind(1)
    thin, middle, long = scales.sort(1).values.unbind(1)
    inside = (y > 20.) & (y < 83.) & ((x - 4.).abs() < 59.) & (z < -54.)
    sheet = (thin < .05) & (middle > .85) & (long > 2.5)
    pale = (color[:, 0] > .30) & (color[:, 1] > .20)
    return fixed & inside & sheet & pale


def inside_surface(pos, cov, surface, normal, weight):
    dist = ((pos - surface) * normal).sum(1)
    variance = ((cov @ normal[..., None]).squeeze(2) * normal).sum(1)
    offset = (dist + 2.5 * variance.clamp_min(1.e-10).sqrt() + .55).clamp(0., 8.)
    return pos - (weight * offset)[:, None] * normal


class RootContact:
    """Keep buried gum/lining footprints behind the cheek after transport."""

    def __init__(self, material):
        r = material.r
        self.contact = getattr(r, "contact", None)
        if self.contact is None:
            return
        x = material.x
        group = r.G["gums"][r.F_np[material.b.cpu().numpy()]].all(1)
        gum = (material.part == 10) & torch.as_tensor(group, device=x.device)
        lining = material.part == 8
        # The recessed lateral lining returns above the lower gum line at
        # the commissures. Protect that return without tucking the central
        # opening or translating visible crowns.
        lower = ((x[:, 1] - 72.) / 7.).clamp(0., 1.)
        corner = fade(((x[:, 0] - 4.).abs() - 14.) / 6.) * fade((x[:, 1] - 59.) / 8.)
        depth = torch.maximum(lower, corner * lining)
        roots = (gum | lining) & (depth > 0.) & (x[:, 2] < -60.)
        self.roots = torch.where(roots)[0]
        self.weight = depth[self.roots]
        face = self.contact.skin
        u, v, z = r.V_rest[face].unbind(1)
        self.area = face[(v > 49.) & (v < 111.) & ((u - 4.).abs() < 47.) & (z < -40.)]
        if len(self.area) < 4:
            raise ValueError("Insufficient lower facial support")

    def apply(self, vertices, state):
        if self.contact is None or not len(self.roots):
            return state
        x, cov, *other = state
        pos = x[self.roots]
        with torch.no_grad():
            d, j = torch.cdist(pos, vertices[self.area]).topk(4, largest=False)
            ids = self.area[j]
            w = torch.softmax(-d.square() / 5., dim=1)[..., None]
            weight = self.weight * ((14. - d[:, 0]) / 6.).clamp(0., 1.)
        normal = self.contact.sign * self.contact._normals(vertices)
        n = normalize((w * normal[ids]).sum(1), dim=1)
        surface = (w * vertices[ids]).sum(1)
        # A retracted lip can flip the nearest tangent over the rim of the
        # mouth. A back-facing plane would eject lining through the cheek.
        # Admit only outward-facing planes in the local arch cross-section.
        outward = normalize(torch.stack((pos[:, 0] - 4., torch.zeros_like(pos[:, 1]),
                                          pos[:, 2] + 48.), 1), dim=1)
        weight = weight * fade((n * outward).sum(1) / .35)
        tucked = inside_surface(pos, cov[self.roots], surface, n, weight)
        return (x.index_copy(0, self.roots, tucked), cov, *other)
