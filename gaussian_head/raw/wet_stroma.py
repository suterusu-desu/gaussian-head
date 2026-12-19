"""Train diffuse globe material against exact sparse foreground compositing."""

from dataclasses import dataclass

import numpy as np
import torch

from ..volumetric.optics import Stroma, angular_radiance, observe_chamber, view_rays
from ..volumetric.raster import smooth
from .wet_light import huber


@dataclass
class Frame:
    uid: torch.Tensor
    ix: torch.Tensor
    row: torch.Tensor
    alpha: torch.Tensor
    features: torch.Tensor
    base: torch.Tensor
    truth: torch.Tensor
    region: torch.Tensor
    visibility: torch.Tensor
    weight: torch.Tensor
    background: torch.Tensor
    direction: torch.Tensor
    side: torch.Tensor
    geo: torch.Tensor
    slope: torch.Tensor
    probability: float
    illumination: torch.Tensor | None = None
    baseline: torch.Tensor | None = None

    def integrate(self, values):
        """Recompute material-dependent reflection gain for every visible carrier."""
        red, green = self.slope.unbind()
        brightness = values[:, :3].mean(1, keepdim=True).clamp(0.0, 1.0)
        rho = (1.046 + 0.223 * red) * (1.0 - (0.64 + 0.29 * green) * brightness)
        channels = torch.cat((values, rho), 1)
        mapped = channels.index_select(0, self.ix) * self.alpha
        total = channels.new_zeros(len(self.truth), channels.shape[1]).index_add_(0, self.row, mapped)
        return self.background + total[:, :3] + total[:, -1:] * self.illumination, total[:, 3:-1]

    @torch.no_grad()
    def light(self, r):
        geo, env, _ = r.sky(r, self.geo, None, None)
        geo, env, _ = r.prism(r, geo, env, None)
        self.illumination = angular_radiance(self.direction, self.side, geo, env)
        self.baseline = self.integrate(self.base)[0]

    def average(self, value):
        return (value * self.weight).sum() / self.weight.sum().clamp_min(12.0)

    def loss(self, model):
        rgb, mel, _, _, phase, exposure = model.color(self.features, self.base, self.uid)
        proposed, iris = self.integrate(torch.cat((rgb, mel), 1))
        reference = huber(self.baseline - self.truth, 0.029).mean(1)
        error = huber(proposed - self.truth, 0.029).mean(1)
        regress = (error - reference - 0.009).clamp_min(0.0)
        occupancy = iris[:, 0] / self.visibility.clamp_min(0.05)
        labeled = (self.region == 2) | (self.region == 3)
        ownership = (occupancy - (self.region == 2).float()).square() * labeled
        prior = huber(mel - model.guide[self.uid, 4:5], 0.029).mean()
        return (
            self.average(error + 0.137 * regress + 0.010 * ownership)
            + 0.0017 * prior
            + 0.00016 * phase.square().mean()
            + 0.0012 * exposure.square().mean()
        )

    @torch.no_grad()
    def errors(self, model):
        proposed = model.color(self.features, self.base, self.uid)[0]
        final = adaptive(self.features, self.base, proposed)
        cols = torch.stack([self.baseline, self.integrate(proposed)[0], self.integrate(final)[0]])
        return ((cols - self.truth).abs().mean(2) * self.weight).sum(1)


def adaptive(features, base, model_rgb):
    """Match Stroma.resolve on a sparse carrier subset."""
    support = 1.0 - smooth((features[:, 30:31] - 0.35) / 0.57)
    residual = 0.087 * (1.0 - 0.845 * support)
    keep = residual * torch.tanh((base - model_rgb) / residual)
    return torch.lerp(base, model_rgb + keep, 0.46 + 0.54 * support).clamp(0.0, 1.5)


def verify(row, slots, alpha, base, expected):
    colors = torch.cat([torch.ones_like(base[:, :1]), base], 1)
    actual = torch.zeros_like(expected).index_add_(0, row, colors[slots] * alpha)
    difference = (actual - expected).abs().amax()
    if not torch.isfinite(difference) or difference > 0.002:
        raise ValueError(f"Sparse and native ocular visibility disagree by {float(difference):.5g}")


@torch.no_grad()
def record(net, sample, values, V, W, K, image, aux, meta, transport, chart, probability):
    r = net.reflection
    xy = torch.as_tensor(sample["xy"], device=W.device, dtype=torch.long)
    side = torch.as_tensor(sample["eye"] % 2, device=W.device, dtype=torch.long)
    x, y = xy.T
    # Retain the full camera and all foreground occluders during rasterization.
    # The sparse pigment solve can then reject eyes behind the other eye.
    eligible = (aux[y, x, 2] > 0.39) & (aux[y, x, 1 - side] < 1.0e-5)
    xy = xy[eligible]
    if len(xy) < 8:
        return
    side = side[eligible]
    x, y = xy.T
    row, entity, a, _ = transport(meta, xy)
    ids, ix = torch.unique(entity, return_inverse=True)
    globe = net.A.globe
    base = values[3][globe[ids]]
    capture = aux[y, x, 2:6]
    verify(row, ix, a[:, None], base, capture)
    features = observe_chamber(r, values[0][globe], V, W, chart)[ids]
    region = torch.as_tensor(sample["region"], device=W.device, dtype=torch.long)[eligible]
    scale = W.new_tensor([0.0, 0.0, 1.0, 1.0, 0.44, 1.23])[region]
    weight = W.new_tensor(sample["photo"])[eligible] * scale * smooth((capture[:, 0] - 0.39) / 0.54)
    return Frame(
        ids.int(),
        ix.int(),
        row.int(),
        a[:, None],
        features,
        base,
        W.new_tensor(sample["rgb"])[eligible],
        region,
        capture[:, 0],
        weight,
        image[y, x] - capture[:, 1:],
        view_rays(xy.float() + 0.5, K, W),
        side,
        r.packet[0].clone(),
        r.incident.param.tanh(),
        probability,
    )


def fit_stroma(r, frames, chart, steps=12000):
    if not frames:
        raise ValueError("No registered globe rays for the optical material")
    model = Stroma(r.pigment.measured, chart, mode="adaptive").to(chart.device)
    for frame in frames:
        frame.light(r)
    frequency = np.array([f.probability for f in frames])
    schedule = np.random.default_rng(4571).choice(len(frames), steps, p=frequency / frequency.sum())
    opt = torch.optim.Adam(
        [
            {"params": [model.exposure], "lr": 0.028},
            {"params": model.phase.parameters(), "lr": 0.0044},
            {"params": model.illum.parameters(), "lr": 0.0051},
            {"params": model.albedo.parameters(), "lr": 0.0053},
        ],
        fused=chart.is_cuda,
    )
    lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=0.00017)
    for j, index in enumerate(schedule):
        opt.zero_grad(set_to_none=True)
        loss = frames[index].loss(model)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.21)
        opt.step()
        lr.step()
        if j % 1500 == 0 or j == steps - 1:
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite corneal material fit")
            print("stroma", j + 1, "training loss", float(loss.detach()), flush=True)
    model.eval()
    mass = torch.stack([f.weight.sum() for f in frames]).sum()
    errors = torch.stack([f.errors(model) for f in frames]).sum(0) * 255.0 / mass
    if not torch.isfinite(errors).all():
        raise ValueError("Invalid measured stroma colors")
    print("globe RGB training MAE, base / full / deployed", errors.tolist(), flush=True)
    return model
