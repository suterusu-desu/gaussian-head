# SPDX-License-Identifier: MIT
"""Whole head cage and level-two strict QA in actor millimetres."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ._support.untangle import (
    MeshData,
    classify_triangles,
    find_cross_penetrations,
    find_self_intersections,
    load_obj_parts,
    weld_vertex_positions,
    write_obj,
)
from .surface import Refinement, Surface, split_quads


def scene(surface, vertices, subdivision=None):
    """Preserve all triangles and split the separate globes and corneal shells."""
    labels = surface.part_names[surface.part_ids].astype("U32")
    for tile, side in ((1002, "left"), (1004, "right")):
        labels[surface.quad_udim_tiles == tile] = "Eye." + side
        labels[surface.quad_udim_tiles == tile + 1] = "Cornea." + side
    quads = surface.quads
    if subdivision is not None:
        vertices = subdivision.evaluate(vertices)
        quads = subdivision.quads
        labels = np.repeat(labels, 4 ** len(subdivision.steps))
    result = []
    for name in np.unique(labels):
        faces = split_quads(quads[labels == name])
        ids, indices = np.unique(faces, return_inverse=True)
        result.append(MeshData(str(name), vertices[ids], indices.reshape(-1, 3)))
    return result


def winding(point, mesh):
    """Generalized winding number, diagnostic on an open shell."""
    total = 0.0
    for start in range(0, len(mesh.faces), 32768):
        p = np.subtract(
            mesh.vertices[mesh.faces[start : start + 32768]], point, dtype=np.float64
        )
        p /= np.maximum(np.linalg.norm(p, axis=2, keepdims=True), 1e-16)
        a, b, c = p.transpose(1, 0, 2)
        det = (a * np.cross(b, c)).sum(1)
        dot = 1 + (a * b + b * c + c * a).sum(1)
        total += np.arctan2(det, dot).sum()
    return float(total / (2 * np.pi))


def _components(part):
    """Use the strict auditor's seam weld and manifold edge connectivity."""
    faces = weld_vertex_positions(part.vertices)[part.faces]
    other = np.roll(faces, -1, axis=1)
    keys = (
        np.minimum(faces, other) * len(part.vertices) + np.maximum(faces, other)
    ).ravel()
    order = keys.argsort()
    starts = np.r_[0, np.flatnonzero(np.diff(keys[order])) + 1, len(order)]
    pairs = starts[:-1][np.diff(starts) == 2]
    a, b = order[pairs] // 3, order[pairs + 1] // 3
    graph = coo_matrix((np.ones(len(a), bool), (a, b)), shape=(len(faces),) * 2)
    count, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels)
    # A sealed component uses every triangle edge in a manifold pair.
    closed = (sizes >= 4) & (2 * np.bincount(labels[a], minlength=count) == 3 * sizes)
    for i in range(count):
        triangles = part.faces if count == 1 else part.faces[labels == i]
        yield MeshData(part.name, part.vertices, triangles), bool(closed[i])


def _panel(parts):
    """Preserve the historical whole-skin and same-side corneal witnesses."""
    lookup = {part.name: part for part in parts}
    result = {}
    for part in parts:
        if part.name == "skin":
            continue
        point = part.vertices[0]
        result[part.name] = {"skin": winding(point, lookup["skin"])}
        if part.name.startswith("Eye."):
            shell = part.name.replace("Eye.", "Cornea.")
            result[part.name][shell] = winding(point, lookup[shell])
    return result


def containment(parts):
    """Test each connected surface against every other one, in both directions.

    With zero crossings, one witness suffices against a closed oriented host.
    Open hosts (including the neck, inner eyes and oral sheets on GNM) have no
    defined interior. Their winding is a local diagnostic, not a volume proof.
    """
    panel = _panel(parts)
    components = [item for part in parts for item in _components(part)]
    rows = []
    for i, (subject, closed) in enumerate(components):
        vertex = int(subject.faces.min())
        # Avoid a second sweep over the full skin in the single-component case.
        cached = (
            panel.get(subject.name, {})
            if len(components) == len(parts) and vertex == 0
            else {}
        )
        values = []
        for j, (host, _) in enumerate(components):
            if i == j:
                values.append(None)
            elif host.name in cached:
                values.append(cached[host.name])
            else:
                values.append(winding(subject.vertices[vertex], host))
        rows.append(
            {
                "part": subject.name,
                "vertex": vertex,
                "closed": closed,
                "winding": values,
            }
        )
    return {"panel": panel, "components": rows}


def containment_ok(witness):
    """Only an inner eye may be enclosed, by exactly its same-side cornea."""
    covers = {"Eye.left": "Cornea.left", "Eye.right": "Cornea.right"}
    panel = witness.get("panel", witness)
    if not panel or not all(
        abs(value - (shell == covers.get(part))) < 0.5
        for part, result in panel.items()
        for shell, value in result.items()
    ):
        return False
    if "panel" not in witness:
        return True  # Historical panel alone. New audits require both records.
    rows = witness.get("components", [])
    if {row["part"] for row in rows} != set(panel) | {"skin"}:
        return False
    for i, row in enumerate(rows):
        values = row["winding"]
        if len(values) != len(rows) or values[i] is not None:
            return False
        expected = covers.get(row["part"])
        enclosed = 0
        for j, value in enumerate(values):
            if i == j:
                continue
            if value is None:
                return False
            if abs(value) < 0.5:
                continue
            if (
                rows[j]["part"] != expected
                or not rows[j]["closed"]
                or not abs(value - 1) < 0.5
            ):
                return False
            enclosed += 1
        if enclosed != int(expected is not None):
            return False
    return True


SHELLS = frozenset(
    (
        "skin",
        "upper_teeth_and_gums",
        "lower_teeth_and_gums",
        "tongue",
        "Eye.left",
        "Eye.right",
        "Cornea.left",
        "Cornea.right",
    )
)
PART_ERRORS = (
    "self_intersections",
    "degenerate_triangles",
    "inverted_triangles",
    "duplicate_face_pairs",
    "inconsistent_manifold_edges",
    "non_orientable_components",
    "non_manifold_edges",
)


def strict_ok(data, target, counts):
    """Validate the actual strict-QA result, including every anatomical pair."""
    if set(counts) != SHELLS or any(count <= 0 for count in counts.values()):
        return False
    try:
        gate, summary = data["gate"], data["summary"]
        parts, cross = data["parts"], data["cross_pairs"]
        zeros = PART_ERRORS + (
            "raw_self_intersections",
            "flipped_winding_closed_shells",
            "cross_penetrations",
        )
        pairs = {frozenset(p) for p in combinations(counts, 2)}
        if not (
            data["schema"] in ("gaussian-head.mesh-qa/1", "workbench.mesh-qa/1")
            and data["model"] == target.name
            and data["passed"] is True
            and gate["strict"] is True
            and gate["passed"] is True
            and gate["status"] == "passed"
            and gate["violations"] == []
            and summary["part_count"] == len(counts)
            and summary["total_triangles"] == sum(counts.values())
            and all(summary[k] == 0 for k in zeros)
            and set(parts) == SHELLS
            and all(
                part["triangles"] == counts[name]
                and part["negative_volume_closed_components"] == 0
                and all(part[k] == 0 for k in PART_ERRORS)
                for name, part in parts.items()
            )
            and len(cross) == len(pairs)
            and {frozenset((v["a"], v["b"])) for v in cross.values()} == pairs
            and all(v["cross_penetrations"] == 0 for v in cross.values())
        ):
            return False
        with target.open("rb") as stream:
            return (
                data["model_sha256"]
                == hashlib.file_digest(stream, "sha256").hexdigest()
            )
    except (AttributeError, KeyError, TypeError):
        return False


def strict_report(target, report, counts):
    """A successful child exit alone cannot certify a pose or reuse an old report."""
    with TemporaryDirectory(dir=report.parent, prefix="strict-") as folder:
        fresh = Path(folder) / report.name
        with report.with_suffix(".log").open("w", encoding="utf-8") as log:
            status = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gaussian_head.mesh.rig_qa",
                    "strict-qa",
                    str(target),
                    "--strict-qa",
                    "--report",
                    str(fresh),
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if not fresh.is_file():
            raise ValueError(f"No fresh strict QA report for {target.name}")
        # Publish failed receipts too, so the first bad triangle remains inspectable.
        fresh.replace(report)
    result = json.loads(report.read_text(encoding="utf8"))
    return status.returncode == 0 and strict_ok(result, target, counts)


def audit(directory, names, level, *, posed_surface=None):
    if not names:
        raise ValueError("No poses for strict QA")
    destination = directory / ("qa-displaced" if posed_surface else f"qa-l{level}")
    destination.mkdir(exist_ok=True)
    refinement = None
    passed = True
    if posed_surface:
        base = Surface.load(posed_surface / "neutral.npz")
        if level:
            raise ValueError("Displaced poses already use the final tessellation")
    for name in names:
        if Path(name).name != name:
            raise ValueError("Expected a pose stem")
        if posed_surface:
            path = posed_surface / "poses" / f"{name}.npz"
            surface = base
            with np.load(path, allow_pickle=False) as pose:
                vertices = pose["vertices"]
            if vertices.shape != base.vertices.shape or not np.isfinite(vertices).all():
                raise ValueError("Invalid posed vertices")
        else:
            path = directory / f"{name}.npz"
            surface = Surface.load(path)
            vertices = surface.vertices
        if level and refinement is None:
            refinement = Refinement(surface, level)
        if refinement and not np.array_equal(refinement.source.quads, surface.quads):
            raise ValueError("Mismatched cage topology")
        parts = scene(surface, vertices, refinement)
        target = destination / f"{name}.obj"
        report = destination / f"{name}.json"
        write_obj(target, parts)
        inspection = containment(parts)
        witness = inspection["panel"]
        (destination / f"{name}-containment.json").write_text(
            json.dumps(witness, indent=2), encoding="utf-8"
        )
        (destination / f"{name}-components.json").write_text(
            json.dumps(inspection["components"], indent=2), encoding="utf-8"
        )
        inputs = [path, target]
        if posed_surface:
            inputs.append(posed_surface / "neutral.npz")
        (destination / f"{name}-sha256.json").write_text(
            json.dumps(
                {
                    str(source): hashlib.sha256(source.read_bytes()).hexdigest()
                    for source in inputs
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        complete = set(witness) == SHELLS - {"skin"} and all(
            set(row)
            == (
                {"skin", component.replace("Eye.", "Cornea.")}
                if component.startswith("Eye.")
                else {"skin"}
            )
            for component, row in witness.items()
        )
        counts = {part.name: len(part.faces) for part in parts}
        checked = strict_report(target, report, counts)
        accepted = checked and complete and containment_ok(inspection)
        print(name, level, accepted, flush=True)
        passed &= accepted
    return passed


def strict_qa_obj(target: str | Path, report_path: str | Path | None = None) -> dict:
    """Run independent strict topology, self-intersection, and cross-pair QA on a multi-part OBJ."""
    target = Path(target)
    parts_list = load_obj_parts(target)
    part_reports: dict[str, dict] = {}
    total_tris = 0
    totals = dict.fromkeys(PART_ERRORS, 0)
    total_raw_self = 0
    total_neg_vol = 0
    violations: list[str] = []

    for part in parts_list:
        cls = classify_triangles(part.vertices, part.faces)
        si = find_self_intersections(part.vertices, part.faces)
        n_tris = int(len(part.faces))
        raw_si = int(si["count"])
        neg_vol = int(cls["negative_volume_closed_components"])
        err_vals = {
            "self_intersections": raw_si,
            "degenerate_triangles": int(cls["degenerate_triangles"]),
            "inverted_triangles": int(cls["inverted_triangles"]),
            "duplicate_face_pairs": int(cls["duplicate_face_pairs"]),
            "inconsistent_manifold_edges": int(cls["inconsistent_manifold_edges"]),
            "non_orientable_components": int(cls["non_orientable_components"]),
            "non_manifold_edges": int(cls["non_manifold_edges"]),
        }

        part_reports[part.name] = {
            "triangles": n_tris,
            "negative_volume_closed_components": neg_vol,
            "raw_self_intersections": raw_si,
            **err_vals,
        }
        total_tris += n_tris
        total_raw_self += raw_si
        total_neg_vol += neg_vol
        for key, val in err_vals.items():
            totals[key] += val
            if val > 0:
                violations.append(f"{part.name}:{key}={val}")
        if neg_vol > 0:
            violations.append(f"{part.name}:negative_volume_closed_components={neg_vol}")

    cross_pairs: dict[str, dict] = {}
    total_cross = 0
    for a, b in combinations(parts_list, 2):
        cp = find_cross_penetrations(a.vertices, a.faces, b.vertices, b.faces)
        c = int(cp["count"])
        total_cross += c
        cross_pairs[f"{a.name} <-> {b.name}"] = {
            "a": a.name,
            "b": b.name,
            "cross_penetrations": c,
        }
        if c > 0:
            violations.append(f"{a.name}<->{b.name}:cross_penetrations={c}")

    with target.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()

    passed = len(violations) == 0
    record = {
        "schema": "gaussian-head.mesh-qa/1",
        "model": target.name,
        "model_sha256": sha,
        "passed": passed,
        "gate": {
            "strict": True,
            "passed": passed,
            "status": "passed" if passed else "failed",
            "violations": violations,
        },
        "summary": {
            "part_count": len(parts_list),
            "total_triangles": total_tris,
            "raw_self_intersections": total_raw_self,
            "flipped_winding_closed_shells": total_neg_vol,
            "cross_penetrations": total_cross,
            **totals,
        },
        "parts": part_reports,
        "cross_pairs": cross_pairs,
    }
    if report_path is not None:
        out = Path(report_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "strict-qa":
        sp = argparse.ArgumentParser(description="Independent strict mesh QA")
        sp.add_argument("target", type=Path)
        sp.add_argument("--strict-qa", action="store_true")
        sp.add_argument("--report", type=Path, required=True)
        sargs = sp.parse_args(sys.argv[2:])
        rec = strict_qa_obj(sargs.target, sargs.report)
        raise SystemExit(0 if rec["passed"] else 2)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--level", type=int, choices=(0, 2), default=0)
    parser.add_argument("--posed-surface", type=Path)
    args = parser.parse_args()
    raise SystemExit(
        0
        if audit(
            args.directory, args.names, args.level, posed_surface=args.posed_surface
        )
        else 2
    )
