"""MIT. Synthetic CPU contracts for the moving support and optical calibration."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace as Bag

import numpy as np
import torch

from gaussian_head_actor.volumetric.ocular import apply_follow, configure
from gaussian_head_actor.volumetric.ocular.archive import read, save
from gaussian_head_actor.volumetric.ocular.basis import visibility
from gaussian_head_actor.volumetric.ocular.contact import Contact
from gaussian_head_actor.volumetric.ocular.fit import fit_ocular, training_rows
from gaussian_head_actor.volumetric.ocular.limbus import estimate
from gaussian_head_actor.volumetric.ocular.registration import Registered, unique_takes
from gaussian_head_actor.volumetric.ocular.support import (
    Ocular,
    Support,
    condition,
    local_frame,
    tail_mass,
)


def synthetic():
    n = 14
    rest = torch.zeros(2, 21, 3)
    centers = torch.tensor([[-12.0, 0.0, 130.0], [12.0, 0.0, 130.0]])
    for side in range(2):
        for i in range(2):
            ids = slice(9 * i, 9 * (i + 1))
            rest[side, ids, 0] = centers[side, 0] + torch.linspace(-10, 10, 9)
            rest[side, ids, 1] = -5.0 if not i else 5.0
            rest[side, ids, 2] = 117.0
    normal = torch.tensor([[0.0, 0.0, -1.0], [0.0, 0.0, -1.0]])
    rest[:, 18] = centers + torch.tensor([-10.0, 0.0, 0.0])
    rest[:, 19] = centers + torch.tensor([10.0, 0.0, 0.0])
    rest[:, 20] = centers + normal * 12.0
    vtx = torch.arange(42).reshape(2, 21)
    lid = Bag(vertices=vtx, rest=rest)
    planes = Bag(
        vtx=vtx,
        side=torch.tensor([0, 1]),
        top=torch.tensor([True, False]),
        ids=torch.tensor([2, 3]),
        env=torch.ones(2),
    )
    xyz = torch.cat([rest[:, 20], torch.tensor([[-12.0, -2.0, 116.0], [12.0, 2.0, 116.0]])])
    cov = 0.31 * torch.eye(3).repeat(4, 1, 1)
    colors = torch.tensor([[0.71, 0.72, 0.69], [0.81, 0.81, 0.81], [0.09, 0.06, 0.05], [0.08, 0.04, 0.03]])
    field = xyz, cov, torch.full((4,), 0.75), colors
    left, right = -12.0, 12.0
    chart = torch.tensor([[0.0, 0.0, 5.0, 5.0, 12.0], [0.0, 0.0, 5.0, 5.0, 12.0]])
    ids = torch.arange(2)
    reflection = Bag(
        C=centers,
        n=normal,
        R=torch.full((2, 1), 6.4),
        origin=torch.full((2, 1), 6.0),
        stroma=Bag(chart=chart),
        incident=Bag(eye=torch.eye(2)),
        ids=ids,
    )
    geo = torch.zeros(2, 20)
    geo[:, :3] = centers + normal * 6.0
    geo[:, 3:6] = geo[:, 6:9] = normal
    geo[:, 9] = geo[:, 13] = 6.4
    geo[:, 15:18] = 1.0
    geo[:, 18] = 6.4
    geo[:, 19] = 0.64
    env = torch.zeros(1, 3, 36, 36)
    env[:, :, 13:22, 13:22] = 0.8
    reflection.packet = (geo, env, 0.75 * torch.eye(2))
    actor = Bag(globe=ids, x=xyz, c=colors)
    net = Bag(
        training=False,
        A=actor,
        reflection=reflection,
        lid_field=lid,
        planes=planes,
        tissue=Bag(),
        field=lambda *args, **kwargs: (field, None, None, rest.flatten(0, 1), None),
    )
    f = 500.0
    k = np.array([[f, 0.0, 96.0], [0.0, f, 96.0], [0.0, 0.0, 1.0]])
    W = np.repeat(np.eye(4)[None], n, axis=0)
    K = np.repeat(k[None], n, axis=0)
    check = np.zeros(n, dtype=bool)
    check[[2, 7, 11]] = True
    lids = np.zeros((n, 2, 2, 9, 2))
    glints = np.zeros((n, 2, 2))
    image = np.zeros((192, 192, 3), dtype=np.uint8)
    y, x = np.mgrid[:192, :192] + 0.5
    for side, tx in enumerate((left, right)):
        center = 96.0 + tx * f / 118.0
        lids[:, side, :, :, 0] = np.linspace(center - 39.0, center + 39.0, 9)
        lids[:, side, 0, :, 1] = 79.0
        lids[:, side, 1, :, 1] = 113.0
        glints[:, side] = [center + 2.0, 92.0]
        disk = np.hypot(x - center, y - 96.0) < 25.0
        image[disk] = [23, 17, 13] if side == 0 else [63, 105, 160]
        image[np.hypot(x - center - 2.0, y - 92.0) < 6.0] = [243, 248, 253]
    obs = {
        "eye_xy": lids,
        "eye_span": np.full((n, 2), 78.0),
        "eye_gap": np.full((n, 2), 34.0),
        "eye_conf": np.ones((n, 2)),
        "glint_xy": glints,
        "glint_conf": np.ones((n, 2)),
        "eye_closed": np.zeros((n, 2), bool),
    }
    split = Bag(neutral_train=lambda: np.array([1], dtype=int))

    def photo(i):
        if check[i]:
            raise AssertionError("Read held RGB in fitting")
        return image

    seq = Bag(
        ranges=[(0, n)],
        size=n,
        image=photo,
        check=check,
        split=split,
        observed=obs,
        scene={"W": W, "K": K},
        training=lambda _: np.flatnonzero(~check),
    )
    g = np.zeros((n, 2))
    g[:, 0] = np.linspace(-5.0, 5.0, n)
    cap = Bag(sequence=seq, W=W, K=K, e=np.zeros((n, 383)), g=g, torso=None)
    return net, cap, field


class TestMeasuredOptics(unittest.TestCase):
    def test_split_rejects_held_or_duplicated_training(self):
        _, cap, _ = synthetic()
        seq = cap.sequence
        for ids in ([0, 2], [0, 0], [0, 1], [-1]):
            seq.training = lambda _, values=ids: np.asarray(values)
            with self.assertRaises(ValueError):
                training_rows(seq)

    def test_tail_conditioning_is_positive_and_local(self):
        net, _, field = synthetic()
        layer = net.planes
        x, cov, alpha = [val[layer.ids] for val in field[:3]]
        frame = local_frame(x, cov, net.lid_field.rest, layer.side, layer.top, layer.env)
        limits = torch.tensor([1.0, 1.6, 2.2, 2.8, 3.4, 4.0])
        raw = tail_mass(*frame[:2], alpha, limits)
        nochange = condition(x, cov, alpha, frame, limits, raw, raw, torch.ones_like(alpha))
        for a, b in zip(nochange, (x, cov, alpha), strict=True):
            torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
        new, c, a = condition(x, cov, alpha, frame, limits, raw, raw * 0.01, torch.ones_like(alpha))
        self.assertLess(new[0, 1].item(), x[0, 1].item())
        self.assertGreater(new[1, 1].item(), x[1, 1].item())
        self.assertTrue((torch.linalg.eigvalsh(c) > 0.0).all())
        self.assertTrue(((a > 0.0) & (a < alpha)).all())

    def test_end_to_end_bilateral_and_no_state_leak(self):
        net, cap, field = synthetic()
        vertices = net.lid_field.rest.flatten(0, 1).clone()
        old = net.reflection.packet
        seed = torch.random.get_rng_state()
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "ocular"
            info = fit_ocular(net, cap, root, steps=8)
            self.assertTrue(torch.equal(seed, torch.random.get_rng_state()))
            self.assertFalse(hasattr(net.tissue, "effort"))
            self.assertFalse(hasattr(net, "torso"))
            self.assertIs(net.reflection.packet, old)
            self.assertEqual(info["geometry"]["rest"], 1)
            self.assertGreaterEqual(info["photometry"]["outlines"], 12)
            for key in ("iris", "glints"):
                ids = info["photometry"][key]
                self.assertFalse(cap.sequence.check[ids].any())
            hook = Ocular(net, root)
            self.assertGreater(hook.range[1, 0].item(), hook.range[0, 0].item())
            new = hook(field, vertices, torch.eye(4))
            for a, b in zip((*field, *old), (*new, *net.reflection.packet), strict=True):
                torch.testing.assert_close(a, b, atol=0.0, rtol=0.0)
            vertices[20, 0] += 1.8
            active = hook(field, vertices, torch.eye(4))
            self.assertTrue((active[3][0] < field[3][0]).all())
            self.assertTrue(torch.equal(field[3][1:], active[3][1:]))
            gain = net.reflection.packet[-1]
            self.assertGreater(gain[0, 0].item(), old[-1][0, 0].item())
            self.assertEqual(gain[0, 1].item(), 0.0)
            self.assertTrue(torch.equal(gain[1], old[-1][1]))
            net.planes.ids = net.planes.ids.flip(0)
            with self.assertRaises(ValueError):
                Support(net, root / "tarsal.npz")

    def test_invalid_optical_payload_rejected(self):
        net, cap, _ = synthetic()
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent) / "ocular"
            fit_ocular(net, cap, root, steps=2)
            file = root / "corneal.npz"
            with np.load(file, allow_pickle=False) as data:
                record = {k: data[k] for k in data.files}
            record["anchors"][0, 3] = np.nan
            np.savez_compressed(file, **record)
            with self.assertRaises(ValueError):
                Ocular(net, root)


def angular(net):
    pose = net.lid_field.rest.numpy().copy()
    pose[:, 20, 1] -= 5.0
    return {
        "poses": pose[None],
        "ids": np.arange(4),
        "side": np.array([0, 1, 0, 1]),
        "coeff": np.full((1, 4, 4, 3), 0.03, "f"),
        "profiles": np.full((1, 5, 2, 3), 0.10, "f"),
        "rotate": np.zeros((11, 3), "f"),
        "power": np.zeros((11, 2), "f"),
        "reference": np.array([0.25, 0.8], "f"),
        "shape": np.array([0.35, 0.065, 0.99], "f"),
        "emission": np.full((1, 2, 4, 36, 36), -0.01, "f"),
    }


class TestAngularMaterial(unittest.TestCase):
    def test_old_and_new_archives_are_distinct_and_preserve_pigment(self):
        from gaussian_head_actor.volumetric.ocular.angular import guarded_change, view_basis

        net, _, _ = synthetic()
        archive = angular(net)
        self.assertIsNone(Contact(net, archive).angular)
        extension = {
            "angular_coeff": np.full((1, 12, 2, 3), 0.04, "f"),
            "angular_rows": np.array([0, 3], np.int64),
        }
        model = Contact(net, dict(archive, **extension)).angular
        for direction in ([0.0, 0.0, 1.0], [0.0, 0.4, -0.916]):
            basis = view_basis(torch.tensor(direction), model.centers, model.dc)
            self.assertEqual(torch.count_nonzero(basis), 0)
        color = torch.full((3, 3), 0.17)
        bound = torch.full_like(color, 0.12)
        delta = torch.tensor([[0.6, 0.0, -0.6]]).repeat(3, 1)
        change = guarded_change(color, delta, bound, torch.tensor([1.0, 0.0, 0.5]))
        self.assertEqual(float(change[0, 0]), 0.0)
        self.assertGreater(float(change[1, 0]), 0.0)
        self.assertTrue(torch.equal(change[:, 2], change[0, 2].expand(3)))
        self.assertTrue(((change + color) >= 0.0).all())
        for bad in (
            {"angular_rows": np.array([0, 0], np.int64)},
            {"angular_rows": np.array([0, 4], np.int64)},
            {"angular_rows": np.array([0.0, 3.0])},
            {"angular_coeff": np.full((1, 12, 2, 3), np.nan, "f")},
            {"angular_coeff": np.zeros((1, 11, 2, 3), "f")},
        ):
            with self.assertRaises(ValueError):
                Contact(net, archive | extension | bad)
        with self.assertRaises(ValueError):
            Contact(net, archive | {"angular_rows": extension["angular_rows"]})

    def test_source_solver_and_static_carrier_selection(self):
        from scipy import sparse
        from gaussian_head_actor.volumetric.ocular.angular_fit import _View, _solve

        observed = np.repeat([[0.07, -0.03, 0.04]], 3, axis=0).astype("f")
        basis = np.zeros(12, "f")
        basis[0] = 1.0
        views = [
            _View(
                sparse.eye(3, 4, dtype=np.float32, format="csr"),
                np.full((4, 3), 0.4, "f"), observed, np.ones(3, "f"), basis
            )
            for _ in range(6)
        ]
        rows, values = _solve(views)
        np.testing.assert_array_equal(rows, np.arange(3))
        np.testing.assert_allclose(0.205 * np.tanh(values[0] / 0.205), observed, atol=0.001)
        self.assertFalse(np.any(values[1:]))

    def test_live_pose_storage_is_refreshed_for_each_field(self):
        from gaussian_head_actor.volumetric.ocular import CalibratedEyes

        net, cap, field = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "eye"
            fit_ocular(net, cap, base, steps=2)
            params = angular(net)
            data = {"tarsal": base / "tarsal.npz", "corneal": base / "corneal.npz", "contact": params}
            self.assertIsNone(CalibratedEyes(net, data).pose)
            params.update(angular_rows=np.array([0], np.int64), angular_coeff=np.zeros((1, 12, 1, 3), "f"))
            operator = CalibratedEyes(net, data)
            stable = operator.pose
            packet = net.reflection.packet
            for v in (net.lid_field.rest, torch.as_tensor(params["poses"][0]), net.lid_field.rest):
                net.reflection.packet = packet
                operator(field, v.flatten(0, 1), torch.eye(4))
                self.assertIs(stable, operator.pose)
                self.assertTrue(torch.equal(stable, v))

    def test_same_splat_visibility_preserves_emitter_alpha_and_caller_labels(self):
        from unittest.mock import patch
        from gaussian_head_actor.volumetric.ocular import wet
        from gaussian_head_actor.volumetric.response import Response

        net, _, field = synthetic()
        xyz, cov, opacity, color = [q.clone() for q in field]
        cov[2:] = torch.eye(3) * 2.0
        color[2:] = 0.82
        field = xyz, cov, opacity, color
        net.fmt = {"angular_integral": 1}
        net.A.bg = torch.zeros(3)
        net.A.eps = 0.1
        support = Support(net, dict(
            ids=np.array([2, 3]), raw=np.ones((2, 6), "f"), supported=np.zeros((2, 6), "f"),
            confidence=np.ones(2, "f"), limits=np.array([1.0, 1.6, 2.2, 2.8, 3.4, 4.0], "f"),
        ))
        net.ocular = Bag(
            support=Bag(support=support, side=net.reflection.ids),
            contact=Contact(net, angular(net)), pose=net.lid_field.rest,
        )
        geometry, emitter, weight = net.reflection.packet
        K = torch.tensor([[10.0, 0.0, 1.5], [0.0, 10.0, 0.5], [0.0, 0.0, 1.0]])
        tags = torch.arange(12).reshape(4, 3).float()
        rgb = torch.full((1, 3, 3), 0.45)
        alpha = torch.tensor([[0.82, 0.94, 0.97]])
        visibility = torch.tensor([[0.74, 0.0, 0.08, 0.0], [0.0, 0.0, 0.55, 0.39], [0.0, 0.88, 0.0, 0.09]])
        def project(*args):
            self.assertIs(args[0], field)
            return rgb, alpha, (visibility @ args[-1])[None], None

        with patch.object(wet, "integrate", side_effect=project):
            def render(light):
                packet = geometry, light, weight
                image, a, labels, _ = Response.raster(net, field, torch.eye(4), K, (3, 1), tags, packet)
                self.assertIs(a, alpha)
                torch.testing.assert_close(labels, (visibility @ tags)[None])
                return image

            dark = render(torch.zeros_like(emitter))
            self.assertTrue((dark[0, [0, 2]] < rgb[0, [0, 2]]).all())
            self.assertTrue(torch.equal(dark[0, 1], rgb[0, 1]))
            self.assertTrue(torch.equal(render(torch.ones_like(emitter)), rgb))
            net.ocular.pose = net.lid_field.rest.clone()
            net.ocular.pose[:, :18, 1] = 0.0
            self.assertTrue(torch.equal(render(torch.zeros_like(emitter)), rgb))


class TestAngularOptics(unittest.TestCase):
    def test_single_archive_anchored_to_actor_before_capture(self):
        net, cap, field = synthetic()
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            mesh = root / "identity"
            mesh.write_bytes(b"test identity")
            primary = root / "support"
            fit_ocular(net, cap, primary, steps=2)
            prior = np.zeros((6, 383), "f")
            bank = prior.copy()
            bank[0, 18] = 1.0
            path = root / "ocular.npz"
            contact = angular(net)
            save(
                path,
                mesh,
                {
                    "tarsal": primary / "tarsal.npz",
                    "corneal": primary / "corneal.npz",
                    "contact": contact,
                    "follow": {"prior": prior, "bank": bank},
                },
            )
            stage = Bag(
                net=net,
                control=Bag(d={"gaze_follow": prior}),
                directional=True,
                graph=object(),
                ctx=Bag(calibration={"ocular": path}, rest_mesh=mesh),
            )
            with self.assertRaises(ValueError):
                configure(stage)
            self.assertFalse(hasattr(net, "ocular"))
            stage.graph = None
            configure(stage)
            self.assertTrue(np.array_equal(stage.control.d["gaze_follow"], bank))
            self.assertFalse(prior.any())
            with self.assertRaises(ValueError):
                configure(stage)
            geo, env, weights = net.reflection.packet
            packet = geo, env.repeat(2, 1, 1, 1), weights
            net.reflection.packet = packet
            vertices = net.lid_field.rest.flatten(0, 1)
            result = net.ocular(field, vertices, torch.eye(4))
            for got, expected in zip((*result, *net.reflection.packet), (*field, *packet), strict=True):
                self.assertTrue(torch.equal(got, expected))
            pose = torch.as_tensor(contact["poses"]).reshape(-1, 3)
            rendered = net.ocular(field, pose, torch.eye(4))
            self.assertFalse(torch.equal(rendered[3], field[3]))
            self.assertFalse(torch.equal(net.reflection.packet[1], packet[1]))
            for a, b in zip(rendered[:3], field[:3], strict=True):
                self.assertTrue(torch.equal(a, b))
            mesh.write_bytes(b"another identity")
            with self.assertRaises(ValueError):
                read(path, mesh)

    def test_invalid_curve_must_leave_controller_unchanged(self):
        prior = np.zeros((6, 383), "f")
        controller = Bag(d={"gaze_follow": prior})
        for row, index, value in [(4, 5, 0.03), (1, 301, 0.3), (2, 30, 3.5), (3, 19, np.nan)]:
            bank = prior.copy()
            bank[row, index] = value
            with self.assertRaises(ValueError):
                apply_follow(controller, {"prior": prior, "bank": bank})
            self.assertIs(controller.d["gaze_follow"], prior)

    def test_grazing_rays_and_one_eye_outside_measured_support(self):
        net, _, field = synthetic()
        data = angular(net)
        layer = Contact(net, data)
        geo, env, weights = net.reflection.packet
        packet = geo, env.repeat(2, 1, 1, 1), weights
        v = torch.tensor(data["poses"][0])
        v[1] = net.lid_field.rest[1]
        for angle in (-90, -45, 0, 45, 90):
            camera = torch.eye(4)
            camera[0, 3] = 500.0 * np.sin(np.radians(angle))
            camera[2, 3] = 500.0 * np.cos(np.radians(angle)) - 118.0
            net.reflection.packet = packet
            result = layer(field, v.reshape(-1, 3), camera)
            for channel in (*result, *net.reflection.packet):
                self.assertTrue(torch.isfinite(channel).all())
            self.assertTrue(torch.equal(field[3][[1, 3]], result[3][[1, 3]]))
            self.assertFalse(torch.equal(field[3][2], result[3][2]))
            for got, original in zip(net.reflection.packet, packet, strict=True):
                self.assertTrue(torch.equal(got[1], original[1]))

    def test_visible_limbus_corrects_biased_centroid(self):
        net, _, _ = synthetic()
        rest = net.lid_field.rest.numpy()
        chart = net.reflection.stroma.chart.numpy()
        evidence = []
        target = -24.0
        # Draw only measurements inside the exposed lower portion of each disk.
        for focal in (470.0, 490.0, 510.0):
            P = np.array([[focal, 0, 96, 0], [0, focal, 96, 0], [0, 0, 1, 0]])
            for side, x in enumerate((-12.0, 12.0)):
                theta = np.radians(target)
                position = np.array([x, 12 * np.sin(theta), 130 - 12 * np.cos(theta)])
                projected = P[:, :3] @ position
                center = projected[:2] / projected[2]
                y, xgrid = np.mgrid[0:1.4:0.09, -1.4:1.4:0.085]
                dark = (xgrid * xgrid + y * y < 1.0).ravel()
                xy = np.c_[xgrid.ravel(), y.ravel() * np.cos(theta)] * (5 * focal / projected[2]) + center
                evidence.append((side, P, xy, np.where(dark, 1.0, -1.0)))
        result, info = estimate(rest, chart, np.array([0.0, -10.0]), evidence)
        self.assertLess(abs(result[1] - target), 2.0)
        self.assertLess(info["fitted_error"], 0.4 * info["initial_error"])

    def test_full_occlusion_uses_nearest_carrier_first(self):
        x = np.array([[0, 0, 20], [0, 0, 10]], "f")
        cov = np.repeat(np.eye(3, dtype="f")[None], 2, axis=0)
        W = np.eye(4, dtype="f")
        K = np.array([[20, 0, 0.5], [0, 20, 0.5], [0, 0, 1]], "f")
        M = visibility(x, cov, np.array([0.8, 0.75], "f"), W, K, 0.1, np.array([[0, 0]]))
        np.testing.assert_allclose(M.toarray(), [[0.2, 0.75]], atol=1e-7)


class TestAngularSolve(unittest.TestCase):
    def test_regression_adjoint_and_robust_cornea(self):
        from scipy import sparse

        from gaussian_head_actor.volumetric.ocular.basis import Regressor
        from gaussian_head_actor.volumetric.ocular.calibrate import (
            chart_basis,
            chart_grid,
            smooth_chart,
        )

        rng = np.random.default_rng(28)
        uv = rng.uniform(-3.45, 3.45, size=(400, 2))
        interpolator = chart_basis(uv, 5)
        incidence = np.column_stack([np.ones(len(uv)), rng.normal(size=(len(uv), 3))])
        linear = Regressor(interpolator, incidence)
        values = rng.normal(size=(25, 4, 3))
        witness = rng.normal(size=(400, 3))
        self.assertAlmostEqual(
            float(np.sum(linear.forward(values) * witness)),
            float(np.sum(values * linear.adjoint(witness))),
            places=8,
        )
        response = sparse.hstack([interpolator.multiply(c[:, None]) for c in incidence.T])
        nominal = np.array([0.18, -0.045, 0.028, 0.021])
        target = incidence @ nominal
        target[::21] += 0.25
        rows = [(response.tocsr(), np.ones(len(uv)), target)]
        result = smooth_chart(rows, chart_grid(17, 5), 5, np.ones(4), 0.2, 0.36, 0.06)
        np.testing.assert_allclose(result[:, 1:-1, 1:-1].mean((1, 2)), nominal, atol=0.009)
        with self.assertRaises(ValueError):
            smooth_chart(
                [(response.tocsr()[:20], np.ones(20), target[:20])],
                chart_grid(17, 5),
                5,
                np.ones(4),
                0.2,
                0.36,
                0.06,
            )


class TestSweepSplit(unittest.TestCase):
    def test_reject_duplicate_sources_and_repeated_pixels_across_splits(self):
        with tempfile.TemporaryDirectory() as parent:
            root = Path(parent)
            n = 15
            yaw = np.array([-53, -46, -32, -27, -25, -13, -8, 0, 7, 12, 20, 27, 33, 37, 50.0])
            hold = (yaw == -46) | (yaw == 20)
            W = np.repeat(np.eye(4)[None], n, axis=0)
            W[:, 2, 3] = 400
            W[:, 0, 3] = -5.0 - 400 * np.tan(np.deg2rad(yaw))
            digest = "a" * 64
            registration = {
                "f": np.arange(n),
                "W": W,
                "K": np.repeat(np.eye(3)[None], n, axis=0),
                "xy": np.zeros((n, 478, 2)),
                "train": ~hold,
                "hold": hold,
                "yaw": yaw,
                "g": np.array([0.0, -25.0]),
                "e": np.zeros(383),
                "source_sha256": digest,
                "rest_sha256": "b" * 64,
            }
            rgb = np.broadcast_to(np.arange(n, dtype="u1")[:, None, None, None], (n, 10, 15, 3)).copy()
            rgb[1] = rgb[3]
            np.save(root / "raw.npy", rgb)
            file = root / "registration.npz"
            np.savez(file, **registration)
            take = Registered.read(root, "b" * 64)
            with self.assertRaises(ValueError):
                Registered.read(root, "c" * 64)
            with self.assertRaises(ValueError):
                unique_takes((take,), [digest], [])
            with self.assertRaises(ValueError):
                unique_takes((take, take), [], [])
            (clean,) = unique_takes((take,), [], [rgb[6:7]])
            self.assertEqual(clean.duplicates, (1, 3, 6))
            self.assertFalse(clean.samples.held[1])
            rows = clean.samples.samples()
            self.assertFalse(set(rows).intersection({1, 3, 6, 10}))
            del take, clean  # Release the Windows mapping before temporary directory cleanup.
            registration["train"][1] = True
            np.savez(file, **registration)
            with self.assertRaises(ValueError):
                Registered.read(root, "b" * 64)
            registration["hold"][1] = False
            np.savez(file, **registration)
            with self.assertRaises(ValueError):
                Registered.read(root, "b" * 64)
            registration["yaw"][1] = -36.0
            np.savez(file, **registration)
            with self.assertRaises(ValueError):
                Registered.read(root, "b" * 64)
