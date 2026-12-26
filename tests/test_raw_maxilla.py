# SPDX-License-Identifier: MIT
"""Portable maxillary attachment and withheld ray tests."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch

from gaussian_head_actor.volumetric.maxilla.evidence import train_only
from gaussian_head_actor.volumetric.maxilla.rays import project
from gaussian_head_actor.volumetric.maxilla.runtime import aperture, check
from gaussian_head_actor.volumetric.maxilla.scan import partition


class RigidTests(unittest.TestCase):
    def test_ray_order(self):
        shape = np.array([[0, 0, 1], [5, 0, 1], [0, 5, 1]], dtype=np.float32)
        xyz = np.vstack([shape * 2.0, shape])
        faces = np.arange(6).reshape(2, 3)
        face, z = project(xyz, faces, np.eye(4), np.eye(3), np.zeros(2), 5)
        self.assertEqual(face[1, 1], 1)
        self.assertAlmostEqual(float(z[1, 1]), 1.0)
        self.assertEqual(face[4, 4], -1)
        self.assertTrue(np.isinf(z[4, 4]))

    def test_reserved_views(self):
        angle = np.zeros(240)
        angle[5] = -21.0
        angle[20] = 39.0
        margin = np.full((240, 4), 8.0)
        margin[43] = 0
        keep = np.zeros(240, bool)
        keep[12] = True
        part = partition(angle, angle, keep, margin)
        self.assertEqual(part["repeat"].sum(), 60)
        self.assertEqual(part["angle"].sum(), 2)
        for bad in (5, 20, 43, 181, 239):
            test = keep.copy()
            test[bad] = True
            with self.assertRaises(ValueError):
                partition(angle, angle, test, margin)

    def test_hidden_values_are_irrelevant(self):
        marked = np.zeros(240, bool)
        marked[:6] = True
        shape = (240, 13, 3)
        packet = {
            "train": marked,
            "repeat": ~marked,
            "angle": np.zeros(240, bool),
            "seal": "a",
            "opening": np.ones(3),
            "yaw": np.zeros(240),
        }
        for key in ("scale", "rigid"):
            packet[key] = np.zeros(shape, np.uint8)
            packet[key + "_clean"] = np.ones(shape[:2], bool)
        book = {"seal": "a", "index": np.arange(13)}
        before = train_only(book, packet)
        for key in ("scale", "rigid"):
            packet[key][~marked] = 255
            packet[key + "_clean"][~marked] = False
        after = train_only(book, packet)
        for key in before:
            np.testing.assert_array_equal(before[key], after[key])

    def test_lip_sections(self):
        u = torch.linspace(-0.66, 0.66, 43)
        top = torch.column_stack([u, torch.full_like(u, -0.2), torch.zeros_like(u)])
        bottom = top.clone()
        a, b, band = aperture(top, bottom, u)
        self.assertTrue(torch.equal(a, b))
        self.assertEqual(float(band[0]), 0.0)
        bottom[:, 1] = 0.25
        a, b, band = aperture(top, bottom, u)
        self.assertAlmostEqual(float(((b - a) * band)[21]), 0.45, places=5)

    def test_untrusted_indices(self):
        st = SimpleNamespace(A=SimpleNamespace(r=None, x=torch.zeros(1024, 3)))
        for idx in (
            np.arange(0, 256, dtype=np.int32),
            np.arange(15),
            np.arange(-2, 260),
            np.arange(256)[::-1],
            np.arange(812, 1200),
        ):
            with self.assertRaises(ValueError):
                check(st, {"index": idx})


def test_bound_payload_has_no_local_receipt_dependency(tmp_path):
    from gaussian_head_actor.volumetric.maxilla.runtime import read
    from gaussian_head_actor.volumetric.maxilla.common import content_id
    import pytest

    path = tmp_path / "relocated.npz"
    values = {key: np.ones(2, "f") for key in
              "index delta cov alpha active target strength crown opening evidence seal signature component light_pose".split()}
    values.update(oral_sha256="a" * 64, effort_sha256="b" * 64, format="maxilla-1")
    values["digest"] = content_id(values)
    np.savez(path, **values)
    data = read(path, "a" * 64, "b" * 64)
    assert str(data["format"]) == "maxilla-1"
    with pytest.raises(ValueError, match="Recalibrate"):
        read(path, "b" * 64, "a" * 64)
    values["target"][1] = 0.12
    np.savez(path, **values)
    with pytest.raises(ValueError, match="Inconsistent"):
        read(path, "a" * 64, "b" * 64)


def test_arch_pair_calibrates_only_after_joint_effort(tmp_path):
    import pytest
    from gaussian_head_actor.raw.specialize import plan

    for missing in ("joy", "arch", "arch_side"):
        with pytest.raises(ValueError, match="maxilla"):
            list(plan(tmp_path, {"joy", "arch", "arch_side"} - {missing}, "mesh"))
    stages = list(plan(tmp_path, {"joy", "arch", "arch_side"}, "mesh"))
    assert [k for k, *_ in stages] == ["oral", "ocular", "joy", "maxilla"]
    assert stages[-1][2][:4] == ["--first", tmp_path / "dental/arch", "--second", tmp_path / "dental/arch_side"]
