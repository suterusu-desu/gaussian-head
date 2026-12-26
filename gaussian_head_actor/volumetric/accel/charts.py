"""Exact actor charts for forward-only playback.

Calibrated per-gesture branches and forward hooks are invoked with the exact
same inputs and combined in model order, while view-independent static
increments are pre-evaluated once.
"""

from __future__ import annotations

from gaussian_head_actor.limits import FACE_LIMIT
import torch

from ..raster import mv


class Charts:
    @torch.no_grad()
    def __init__(self, m, program):
        self.m = m
        self.saved = m.correct, m.A.inherit
        a = m.A
        d = a.D.d
        n = self.count = len(a.face)
        R = torch.float32
        I = torch.int32
        if not (m.fmt.get("dental") and m.fmt.get("articulate") and m.fmt.get("refined")):
            raise ValueError("Unsupported chart hierarchy")
        if len(m.parts) != 4 or m.gain.shape != (n, 1) or m.detail_scale.shape != (n, 11):
            raise ValueError("Unexpected model dimensions")
        if torch.isin(m.live, m.inside).any():
            raise ValueError("Overlapping rest updates")
        inner = m.inner.tanh()
        paint = m.paint.tanh() * m.gate
        static = a.x.new_zeros(n, 10)
        static[m.inside] = torch.cat(
            [inner[:, :3] * m.inner_m, 0.52 * inner[:, 3:6], 3.5 * inner[:, 6:7], m.chroma(inner[:, 7:10], 0.4, 0.18)],
            1,
        )
        static[m.live] = torch.cat(
            [mv(m.basis, paint[:, :3] * m.limit), 0.42 * paint[:, 3:6], 1.75 * paint[:, 6:7], m.chroma(paint[:, 7:10], 0.265, 0.25)],
            1,
        )
        tooth = m.rigid_tone.tanh()
        self.enamel = (
            tooth[:, :3] * m.span * m.molar_scale,
            0.39 * tooth[:, 3:6],
            tooth[:, 6] * 4.1,
            0.57 * tooth[:, 7:8] + 0.095 * tooth[:, 8:9] * m.warmth,
        )
        self.geometry = a.r.R_c[a.bf].contiguous()
        assert self.geometry.shape == (n, 3, 3) and static.shape == (n, 10)
        self.base = tuple(f.contiguous() for f in (m.gain, m.detail_scale, self.geometry, static))
        self.evaluate = program.bind("face_properties", *([R] * 10))

        # Inherited regional base deformation uses disjoint groups in original order,
        # sharing each parent output across all densified children.
        self.lower = []
        masks = []
        rates = []
        for j, _, k, s, _ in d.specs:
            ids = getattr(d, f"idx_{j}")
            if not len(ids):
                continue
            w = getattr(d, f"w_{j}")
            mu = getattr(d, f"mu_amp_{j}")
            ls = getattr(d, f"ls_amp_{j}")
            assert d.bases[j].shape == (len(ids), k, 11)
            masks.append(ids)
            rates.append(torch.cat([mu, ls, w, a.D.w[ids]], 1))
            self.lower.append((d.mlps[j], s, d.bases[j].transpose(0, 1).reshape(k, -1).contiguous()))
        table = torch.cat(masks)
        if len(torch.unique(table)) != len(table):
            raise ValueError("Intersecting regional charts")
        to_local = torch.full((len(a.m.binding),), -1, dtype=I, device=a.x.device)
        to_local[table] = torch.arange(len(table), device=a.x.device, dtype=I)
        ix = to_local[a.rid]
        rates_t = torch.cat(rates)
        assert ix.shape == (n,) and rates_t.shape == (len(table), 6) and a.T0.shape == (n, 3, 3)
        self.hierarchy = (ix.contiguous(), rates_t.contiguous(), a.T0.contiguous())
        self.legacy = program.bind("parent_delta", I, *([R] * 7))
        self.legacy_count = len(table)

        g = torch.zeros(len(a.m.binding), device=a.x.device)
        h = torch.zeros_like(g)
        for i in range(4):
            loc = getattr(d, f"idx_{i}")
            g[loc] = d.comp_ao_logit[i].sigmoid() * 0.45
            h[loc] = (getattr(d, f"w_{i}") * getattr(d, f"sk_{i}")).view(-1)
        self.ao = (a.m.binding[a.rid], g[a.rid], h[a.rid], a.D.w[a.rid])

    def ambient(self, lo: torch.Tensor) -> torch.Tensor:
        ix, g, h, gate = self.ao
        comp = (1.0 - lo).clamp(0.0, 0.75)[ix]
        return 1.0 + ((1.0 - (g * comp * h).clamp(0.0, 0.4)) - 1.0)[:, None] * gate

    def bind(self) -> None:
        self.m.correct = self.correct
        self.m.A.inherit = self.inherit

    def release(self) -> None:
        self.m.correct, self.m.A.inherit = self.saved

    def inherit(self, e: torch.Tensor):
        if torch.is_grad_enabled():
            raise RuntimeError("Forward only")
        q = torch.cat((e[:350].clamp(-FACE_LIMIT, FACE_LIMIT), e[350:382].clamp(-14.0, 14.0), e[382:].clamp(-3.5, 3.5)))
        mode = torch.cat([fn(q[s])[0] @ basis for fn, s, basis in self.lower])
        if mode.numel() != self.legacy_count * 11:
            raise ValueError("Unexpected inherited shape")
        values = tuple(mode.new_empty(self.count, 3) for _ in range(4))
        self.legacy(self.count, *self.hierarchy, mode, *values)
        return values

    def correct(self, V0: torch.Tensor, e: torch.Tensor):
        if torch.is_grad_enabled():
            raise RuntimeError("Forward only")
        m = self.m
        features = m.codes(V0, e)
        dv = torch.zeros_like(V0)
        d = e.new_zeros(self.count, 11)
        codes = []
        for part, feature in zip(m.parts, features):
            dv0, dx, _, z = part(feature)
            dv.index_add_(0, part.vertices, dv0)
            d.index_add_(0, part.index, dx)
            codes.append(z)
        dv = m.disp_scale * torch.tanh(dv)
        for _ in range(2):
            mean = (dv[m.adj] * m.wt).sum(1)
            dv = torch.lerp(dv, mean, 0.43)
        V = m.rigidify(V0 + dv)
        V.index_copy_(0, m.upper, m.A.r.V_rest[m.upper])
        V.index_copy_(0, m.orbs, V0[m.orbs])
        dp, dr, ds, dc = [d.new_empty(self.count, 3) for _ in range(4)]
        do = d.new_empty(self.count)
        self.evaluate(self.count, d, *self.base, dp, dr, ds, do, dc)
        extra, reg = m.tissue(e, (dp, dr, ds, do, dc))
        dp, dr, ds, do, dc = extra
        V, penalty = m.articulate(V)
        v = m.mouth_mapper(e[200:382] / m.norm[200:382])
        signal = torch.cat((v[:1] * 0.0 + 1.0, v.tanh()))
        soft = (signal @ m.soft).view(-1, 5).tanh()
        dp.index_add_(0, m.mouth, mv(m.ref, soft[:, :3] * m.flex))
        do.index_add_(0, m.mouth, soft[:, 3] * 5.2)
        dc.index_add_(0, m.mouth, 0.20 * soft[:, 4:5].expand(-1, 3))
        for out, f in zip((dp, ds, do, dc), self.enamel):
            out.index_add_(0, m.tooth_face, f)
        return V, (dp, dr, ds, do, dc), reg + penalty, torch.cat(codes + [v])
