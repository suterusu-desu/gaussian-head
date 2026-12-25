# SPDX-License-Identifier: MIT
"""Independent strict mesh receipt and component-containment checks."""

import copy
import hashlib
import json
from itertools import combinations, permutations
from types import SimpleNamespace

import numpy as np
import pytest

from gaussian_head.mesh import rig_qa
from gaussian_head.mesh._support.untangle import MeshData


def receipt(path):
    names = sorted(rig_qa.SHELLS)
    zeros = dict.fromkeys(rig_qa.PART_ERRORS, 0)
    return {
        "schema": "workbench.mesh-qa/1",
        "model": path.name,
        "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "passed": True,
        "gate": {"strict": True, "passed": True, "status": "passed", "violations": []},
        "summary": dict(
            zeros,
            raw_self_intersections=0,
            flipped_winding_closed_shells=0,
            cross_penetrations=0,
            part_count=8,
            total_triangles=24,
        ),
        "parts": {
            s: dict(zeros, triangles=3, negative_volume_closed_components=0)
            for s in names
        },
        "cross_pairs": {
            f"{a} <-> {b}": {"a": a, "b": b, "cross_penetrations": 0}
            for a, b in combinations(names, 2)
        },
    }


def test_strict_receipt_requires_digest_raw_counts_and_every_pair(tmp_path):
    target = tmp_path / "neutral.obj"
    target.write_text("synthetic")
    record = receipt(target)
    counts = dict.fromkeys(rig_qa.SHELLS, 3)
    assert rig_qa.strict_ok(record, target, counts)
    for field, key, value in [
        ("gate", "strict", False),
        ("summary", "raw_self_intersections", 1),
        ("summary", "total_triangles", 23),
        ("summary", "non_manifold_edges", 1),
        ("gate", "violations", ["failed"]),
        ("parts", "tongue", {}),
    ]:
        trial = copy.deepcopy(record)
        trial[field][key] = value
        assert not rig_qa.strict_ok(trial, target, counts)
    for key in ("parts", "cross_pairs"):
        trial = copy.deepcopy(record)
        trial[key].popitem()
        assert not rig_qa.strict_ok(trial, target, counts)
    trial = copy.deepcopy(record)
    next(iter(trial["cross_pairs"].values()))["cross_penetrations"] = 1
    assert not rig_qa.strict_ok(trial, target, counts)
    trial = copy.deepcopy(record)
    a, b, *_ = trial["cross_pairs"]
    trial["cross_pairs"][a] = trial["cross_pairs"][b]
    assert not rig_qa.strict_ok(trial, target, counts)
    target.write_text("modified")
    assert not rig_qa.strict_ok(record, target, counts)


def test_old_pass_cannot_mask_interrupted_subprocess(tmp_path, monkeypatch):
    target = tmp_path / "neutral.obj"
    target.write_text("synthetic")
    record = receipt(target)
    report = tmp_path / "neutral.json"
    report.write_text(json.dumps(record))
    counts = dict.fromkeys(rig_qa.SHELLS, 3)

    def interrupted(cmd, **_):
        assert "--strict-qa" in cmd
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(rig_qa.subprocess, "run", interrupted)
    with pytest.raises(ValueError, match="fresh"):
        rig_qa.strict_report(target, report, counts)


def tetra(name, x, size=1.0, *, opened=False):
    vertices = (np.vstack((np.zeros(3), np.eye(3))) - 0.25) * size + [x, 0, 0]
    faces = np.array([[0, 2, 1], [1, 2, 3], [0, 3, 2], [0, 1, 3]])
    return MeshData(name, vertices, faces[1:] if opened else faces)


def join(first, second):
    assert first.name == second.name
    return MeshData(
        first.name,
        np.vstack((first.vertices, second.vertices)),
        np.vstack((first.faces, second.faces + len(first.vertices))),
    )


ORAL = ("upper_teeth_and_gums", "lower_teeth_and_gums", "tongue")


def anatomy():
    parts = {name: tetra(name, 10 * i) for i, name in enumerate(ORAL)}
    parts["skin"] = tetra("skin", -20, opened=True)
    for side, x in (("left", 30), ("right", 40)):
        parts["Eye." + side] = tetra("Eye." + side, x, opened=True)
        parts["Cornea." + side] = tetra("Cornea." + side, x, 3)
    return parts


def test_containment_distinguishes_seams_open_hosts_and_disconnected_components():
    parts = anatomy()
    # Unshared seam vertices must still give one sealed enclosing component.
    c = parts["Cornea.left"]
    seam = MeshData(
        c.name, c.vertices[c.faces].reshape(-1, 3), np.arange(12).reshape(-1, 3)
    )
    parts[c.name] = join(tetra(c.name, 50), seam)
    parts["tongue"] = join(parts["tongue"], tetra("tongue", 60, opened=True))
    witness = rig_qa.containment(list(parts.values()))
    assert rig_qa.containment_ok(witness)
    rows = witness["components"]
    assert len(rows) == 10
    assert [r["closed"] for r in rows if r["part"] == c.name] == [True, True]
    assert [r["closed"] for r in rows if r["part"] == "tongue"] == [True, False]
    for i, row in enumerate(rows):
        assert len(row["winding"]) == len(rows)
        assert row["winding"][i] is None
    rows[0]["winding"].pop()
    assert not rig_qa.containment_ok(witness)


@pytest.mark.parametrize(("subject", "host"), list(permutations(ORAL, 2)))
def test_non_crossing_oral_nesting_fails_in_both_directions(subject, host):
    parts = anatomy()
    parts[host] = tetra(host, 10 * ORAL.index(subject), 3)
    witness = rig_qa.containment(list(parts.values()))
    assert rig_qa.containment_ok(witness["panel"])
    assert not rig_qa.containment_ok(witness)


@pytest.mark.parametrize(
    ("subject", "x", "size"),
    [
        ("tongue", 30, 0.3),  # inside the left eye and cornea
        ("tongue", 30, 5),  # encloses the left eye and cornea
        ("Cornea.right", 30, 5),  # one cornea inside another
        ("skin", 20, 0.3),  # skin component inside the tongue
        ("tongue", 20, 0.3),  # two nested components with the same name
        ("Eye.left", 60, 1),  # second inner-eye component outside its cornea
    ],
)
def test_second_component_cannot_hide_an_unapproved_enclosure(subject, x, size):
    parts = anatomy()
    parts["Eye.left"] = tetra("Eye.left", 30)
    parts[subject] = join(parts[subject], tetra(subject, x, size))
    witness = rig_qa.containment(list(parts.values()))
    assert rig_qa.containment_ok(witness["panel"])
    assert not rig_qa.containment_ok(witness)


def test_mixed_open_and_closed_arch_blocks_nested_tongue_in_audit(
    tmp_path, monkeypatch
):
    parts = anatomy()
    arch = ORAL[0]
    parts[arch] = join(tetra(arch, 0, opened=True), tetra(arch, 20, 3))
    surface = SimpleNamespace(vertices=np.empty((0, 3)))
    monkeypatch.setattr(rig_qa.Surface, "load", lambda path: surface)
    monkeypatch.setattr(rig_qa, "scene", lambda *args: list(parts.values()))
    monkeypatch.setattr(rig_qa, "strict_report", lambda *args: True)
    (tmp_path / "nested.npz").write_bytes(b"synthetic")
    assert not rig_qa.audit(tmp_path, ["nested"], 0)
    folder = tmp_path / "qa-l0"
    panel = json.loads((folder / "nested-containment.json").read_text())
    assert set(panel) == rig_qa.SHELLS - {"skin"}
    assert rig_qa.containment_ok(panel)
    rows = json.loads((folder / "nested-components.json").read_text())
    assert [r["closed"] for r in rows if r["part"] == arch] == [False, True]
    tongue = next(r for r in rows if r["part"] == "tongue")
    assert tongue["winding"][1] == pytest.approx(1)
