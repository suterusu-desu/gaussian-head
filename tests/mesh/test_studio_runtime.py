"""Regression tests for gaussian_head.mesh studio Blender forwarding, hair material, and opt-in GPU lease."""

from __future__ import annotations

import contextlib
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from gaussian_head.mesh import studio
from gaussian_head.mesh._support import blender_runtime


def test_runtime_lease_is_opt_in_by_default(monkeypatch):
    monkeypatch.delenv("GAUSSIAN_HEAD_RUNTIME_LEASE", raising=False)
    monkeypatch.delenv("WORKBENCH_RUNTIME_LEASE", raising=False)
    assert blender_runtime.runtime_lease() is None

    monkeypatch.setenv("WORKBENCH_RUNTIME_LEASE", "/opt/lease.ps1")
    assert blender_runtime.runtime_lease() == "/opt/lease.ps1"

    monkeypatch.setenv("GAUSSIAN_HEAD_RUNTIME_LEASE", "/opt/head-lease.ps1")
    assert blender_runtime.runtime_lease() == "/opt/head-lease.ps1"


def test_hair_material_sets_radians_offset_without_name_error(monkeypatch):
    class _Input:
        def __init__(self):
            self.default_value = None

    class _Node:
        def __init__(self, kind):
            self.kind = kind
            self.inputs = {
                k: _Input()
                for k in (
                    "Surface",
                    "Melanin",
                    "Melanin Redness",
                    "Roughness",
                    "Radial Roughness",
                    "IOR",
                    "Offset",
                    "Random Color",
                    "Random Roughness",
                    "Color",
                    "Aspect Ratio",
                    "Coat",
                )
            }
            self.outputs = [object()]

    created_nodes = []

    class _Nodes:
        def clear(self):
            created_nodes.clear()

        def new(self, kind):
            n = _Node(kind)
            created_nodes.append(n)
            return n

    links = []

    class _Links:
        def new(self, a, b):
            links.append((a, b))

    class _Material:
        def __init__(self, name):
            self.name = name
            self.use_nodes = False
            self.node_tree = SimpleNamespace(nodes=_Nodes(), links=_Links())

    fake_bpy = SimpleNamespace(
        data=SimpleNamespace(materials=SimpleNamespace(new=_Material))
    )
    monkeypatch.setitem(sys.modules, "bpy", fake_bpy)

    mat = blender_runtime.hair_material()
    hair_node = next(n for n in created_nodes if n.kind == "ShaderNodeBsdfHairPrincipled")
    assert hair_node.inputs["Offset"].default_value == pytest.approx(math.radians(3))
    assert len(links) == 1
    assert mat.name == "Charcoal hair - melanin"


def test_studio_run_forwards_gaussian_hair_package_into_isolated_blender(tmp_path, monkeypatch):
    captured = {}

    class _FakeProc:
        def wait(self, timeout=None):
            return 0

    @contextlib.contextmanager
    def _fake_leased(cmd, options, *, gpu=True):
        captured["cmd"] = cmd
        captured["env"] = dict(options["env"])
        captured["gpu"] = gpu
        yield _FakeProc()

    monkeypatch.setattr(studio, "studio_executable", lambda: "blender")
    monkeypatch.setattr(studio, "leased_process", _fake_leased)

    out_dir = tmp_path / "out"
    studio.run({"operation": "audit", "output": str(out_dir)}, gpu=False)
    assert "GAUSSIAN_HAIR_PACKAGE" in captured["env"]
    assert Path(captured["env"]["GAUSSIAN_HAIR_PACKAGE"]).is_dir()
    assert captured["env"]["GAUSSIAN_HEAD_CYCLES_DEVICE"] == "cpu"
    assert captured["gpu"] is False


def test_standalone_strict_qa_subprocess_passes_and_catches_penetration(tmp_path):
    import numpy as np
    from gaussian_head.mesh import rig_qa
    from gaussian_head.mesh._support.untangle import MeshData, write_obj

    def _tetra(name, x, size=1.0, *, opened=False):
        v = (np.vstack((np.zeros(3), np.eye(3))) - 0.25) * size + [x, 0.0, 0.0]
        f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
        return MeshData(name, v, f[1:] if opened else f)

    parts = [
        _tetra("upper_teeth_and_gums", 0.0),
        _tetra("lower_teeth_and_gums", 10.0),
        _tetra("tongue", 20.0),
        _tetra("skin", -20.0, opened=True),
        _tetra("Eye.left", 30.0, opened=True),
        _tetra("Cornea.left", 30.0, 3.0),
        _tetra("Eye.right", 40.0, opened=True),
        _tetra("Cornea.right", 40.0, 3.0),
    ]
    counts = {p.name: len(p.faces) for p in parts}
    clean_obj = tmp_path / "clean.obj"
    write_obj(clean_obj, parts)
    assert rig_qa.strict_report(clean_obj, tmp_path / "clean.json", counts) is True

    # Overlapping shells must fail strict QA
    parts[1] = _tetra("lower_teeth_and_gums", 0.2)
    bad_obj = tmp_path / "bad.obj"
    write_obj(bad_obj, parts)
    assert rig_qa.strict_report(bad_obj, tmp_path / "bad.json", counts) is False
