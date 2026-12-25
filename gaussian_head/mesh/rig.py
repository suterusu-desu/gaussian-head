# SPDX-License-Identifier: MIT
"""Offline google/GNM v4 HEAD adapter and reproducible contact proof.

Install the upstream library and supply locally downloaded models. The external
actor provides the identity fit, scan residual and final registered neutral.
No model downloads, actor data or upstream implementations live in this package.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .rig_contact import ContactFit
from .surface import Surface

JOINT_BINDS = ("gnm", "gaussian-head")


def bind_joints(model, identity, bind, residual, convention="gnm"):
    """Choose the pivot contract in model metres, independently of the PCA pose.

    The v4 joint identity basis is not exactly the vertex regressor applied to
    the identity mesh. Only the additional fitted offset needs regression for
    a native actor. The volumetric actor used the regressor on its entire rest
    mesh when trained. Reproduce that choice only for that explicit contract.
    """
    if convention == "gnm":
        joints = (
            model.joint_positions_bind_pose(identity) + model.joint_regressor @ residual
        )
    elif convention == "gaussian-head":
        joints = model.joint_regressor @ (bind + residual)
    else:
        raise ValueError("Unknown joint bind convention")
    return checked(joints, (4, 3), "bind joints")


def saved_bind(archive):
    # Older volumetric rigs predate this field and always regressed the full rest.
    value = (
        str(archive["joint_bind"].item())
        if "joint_bind" in archive
        else "gaussian-head"
    )
    if value not in JOINT_BINDS:
        raise ValueError("Unknown saved joint bind convention")
    return value


def checked(value, shape, label):
    array = np.asarray(value)
    if array.shape != shape or not np.isfinite(array).all():
        raise ValueError(f"Invalid {label}, expected finite {shape}")
    return array


@dataclass(frozen=True)
class Registration:
    """GNM rest metres to capture mm, using row-vector similarity conventions."""

    linear: np.ndarray
    offset: np.ndarray

    def __post_init__(self):
        matrix = checked(self.linear, (3, 3), "registration").astype(float)
        offset = checked(self.offset, (3,), "translation").astype(float)
        u, sigma, vt = np.linalg.svd(matrix)
        scale = float(sigma.mean())
        error = float(np.ptp(sigma))
        if scale <= 0 or np.linalg.det(u @ vt) <= 0 or error > 5e-7 * scale:
            raise ValueError("Registration must be a proper similarity")
        # Float32 capture metadata carries a few ulps of round-off. Remove
        # this shear once so the transpose is the inverse in upright space.
        if error > 1e-13 * scale:
            matrix = scale * (u @ vt)
        object.__setattr__(self, "linear", matrix)
        object.__setattr__(self, "offset", offset)

    @property
    def upright_axes(self):
        return (self.linear.T / np.linalg.norm(self.linear[0])) @ np.diag([1, -1, -1])

    def capture(self, metres):
        return (metres @ self.linear) * 1000 + self.offset

    def upright(self, mm):
        # Canonical contact profile uses a datum 270 mm above the rig origin.
        return (mm - self.offset) @ self.upright_axes + [0, 270, 0]

    def from_upright(self, mm):
        return (mm - [0, 270, 0]) @ self.upright_axes.T + self.offset


def anatomy(part_names, groups, quads):
    membership = np.asarray([groups[name] > 0.5 for name in part_names])
    if not np.all(membership.sum(0) == 1):
        raise ValueError("Anatomical groups must partition every vertex")
    labels = membership.argmax(0)[quads]
    if not np.all(labels == labels[:, :1]):
        raise ValueError("Quad straddles anatomical components")
    return labels[:, 0]


def surface_from_model(model, rest, fitter_groups):
    groups = {name: model.vertex_group(name) for name in model.vertex_group_names}
    for path in sorted(Path(fitter_groups).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            groups[path.stem] = data[path.stem]
    if len(groups) != 54:
        raise ValueError("Expected 46 HEAD and eight v4 fitter groups")
    names = np.asarray(model.mesh_component_names)
    surface = Surface(
        rest,
        model.quads,
        model.quad_uvs,
        model.quad_udim_tiles,
        names,
        anatomy(names, groups, model.quads),
        np.asarray(list(groups)),
        np.asarray(list(groups.values())),
    )
    surface.validate()
    if (
        surface.quads.shape != (17662, 4)
        or len(names) != 6
        or not np.array_equal(np.unique(surface.quad_udim_tiles), np.arange(1001, 1008))
        or not np.array_equal(
            np.concatenate((model.quads[:, [0, 1, 2]], model.quads[:, [2, 3, 0]])),
            model.triangles,
        )
        or not np.allclose(surface.uv, model.quad_uvs_udim, atol=1e-6, rtol=0)
    ):
        raise ValueError("Unexpected GNM topology or UDIM mapping")
    return surface


class HeadRig:
    """Registered v4 rig. The OpenXR variant is only used by OpenXRConversion."""

    def __init__(self, actor, mapper, *, joint_bind="gnm"):
        from gnm.shape.conversion.openxr.openxr_conversion import OpenXRConversion
        from gnm.shape.gnm_numpy import GNM

        if joint_bind not in JOINT_BINDS:
            raise ValueError("Unknown joint bind convention")
        self.joint_bind = joint_bind
        path = Path(actor["gnm_model"])
        model = GNM.from_custom_file(str(path))
        xr = GNM.from_custom_file(str(path.with_name("gnm_openxr_head.npz")))
        if (
            str(model.version) != "4.0"
            or str(xr.version) != "4.0"
            or model.rotation_frame.value != "bone_aligned"
            or (
                model.num_vertices,
                model.identity_dim,
                model.expression_dim,
                xr.expression_dim,
            )
            != (17821, 253, 383, 68)
        ):
            raise ValueError("Expected bone-aligned v4.0 HEAD and OPENXR_HEAD")
        if not Path(mapper).exists():
            raise FileNotFoundError(mapper)
        self.model = model
        self.names = tuple(xr.expression_names)
        self.converter = OpenXRConversion(
            model.major_version, pca_gnm=model, openxr_gnm=xr, model_path=str(mapper)
        )
        self.axes = self.converter.openxr_to_pca(np.eye(68, dtype=np.float32))
        with np.load(actor["openxr_map"], allow_pickle=False) as saved:
            if tuple(saved["names"]) != self.names or not np.allclose(
                self.axes, saved["W"], atol=1e-6, rtol=0
            ):
                raise ValueError("Actor does not match v4 OpenXR conversion")
        with np.load(actor["subject"], allow_pickle=False) as fit:
            self.registration = Registration(fit["R"], fit["t"])
            self.identity = checked(fit["identity"], (253,), "identity").astype(
                np.float32
            )
            self.basis = checked(
                fit["basis"], (383, 17821, 3), "registered expression basis"
            )
            bind = model(identity=self.identity)
            predicted = self.registration.capture(bind) + fit["residual"]
            self.fit_error = float(np.max(np.abs(predicted - fit["v"])))
            self.basis_error = float(
                np.max(
                    np.abs(
                        (model.expression_basis @ self.registration.linear) * 1000
                        - self.basis
                    )
                )
            )
            if not self.fit_error < 0.001 or not self.basis_error < 0.001:
                raise ValueError("Identity or PCA alignment disagrees with the actor")
        with np.load(actor["rest_mesh"], allow_pickle=False) as field:
            rest = checked(field["rest"], (17821, 3), "rest mesh").astype(float)
        self.surface = surface_from_model(model, rest, actor["vertex_groups_dir"])
        self.contact = ContactFit(self.registration.upright(rest), self.surface)

    def calibrate_oral(self, pca):
        """Include the actor's own maximum jaw take in the static bind."""
        delta = np.einsum("i,ijk->jk", checked(pca, (383,), "jaw PCA"), self.basis)
        return self.contact.calibrate_oral(delta @ self.registration.upright_axes)

    def restore_contact(self, path):
        """Require the same actor and static mouth fit when adding new keys."""
        with np.load(path, allow_pickle=False) as z:
            if saved_bind(z) != self.joint_bind:
                raise ValueError("Joint bind differs from saved calibration")
            if not np.array_equal(self.surface.vertices, z["vertices"]):
                raise ValueError("Contact calibration belongs to another actor")
            self.calibrate_oral(z["jaw_calibration"])
            if "tongue_calibration" in z:
                from .tongue import calibrate

                calibrate(self, z["tongue_calibration"])
            if not np.array_equal(self.contact.oral_delta, z["oral_correction"]):
                raise ValueError(
                    "Saved oral correction does not match actor calibration"
                )

    def save(self, path, vertices, **arrays):
        """Keep the official second triangle block's cyclic corner ordering."""
        np.savez(
            path,
            **{**vars(self.surface), "vertices": vertices},
            quad_uvs_udim=self.model.quad_uvs_udim,
            triangles=self.model.triangles,
            triangle_uvs=self.model.triangle_uvs,
            triangle_uvs_udim=self.model.triangle_uvs_udim,
            triangle_udim_tiles=self.model.triangle_udim_tiles,
            **arrays,
        )

    def pose(self, pca, rotations):
        """Apply PCA and v4 FK/LBS with the registered residual in bind space."""
        expression = checked(pca, (383,), "PCA").astype(np.float32)
        rotations = checked(rotations, (4, 3), "axis angles").astype(np.float32)
        bind = self.model.vertex_positions_bind_pose(
            self.identity, np.zeros(383, np.float32)
        )
        rest = self.surface.vertices
        inverse = np.linalg.inv(self.registration.linear) / 1000
        residual = ((rest - self.registration.offset) @ inverse - bind).astype(
            np.float32
        )
        vertices = (
            self.model.vertex_positions_bind_pose(self.identity, expression) + residual
        )
        joints = bind_joints(self.model, self.identity, bind, residual, self.joint_bind)
        vertices += self.model.compute_pose_correctives(rotations)
        posed = self.model.vertex_positions_world(
            vertices, joints, rotations, np.zeros(3, np.float32)
        )
        return self.registration.capture(posed)

    def registered_pose(self, pca, rotations):
        """Retain calibrated PCA to full precision, including during gaze.

        Independent native forward evaluation checks the basis. Its small
        float32 rest discrepancy must not appear as a new expression when
        the first non-zero gaze sample is requested.
        """
        raw = self.surface.vertices + np.einsum("i,ijk->jk", pca, self.basis)
        locked = self.pose(pca, np.zeros_like(rotations))
        error = float(np.max(np.abs(raw - locked)))
        if not error <= 0.001:
            raise ValueError("Registered mesh does not match GNM forward evaluation")
        if np.any(rotations):
            raw += self.pose(pca, rotations) - locked
        return raw, error

    def reverse(self, pca, rotations):
        pca = checked(pca, (383,), "PCA")
        rotations = checked(rotations, (4, 3), "axis angles")
        return checked(
            self.converter.pca_to_openxr(
                pca,
                left_eye_rotation=rotations[self.model.joint_names.index("left_eye")],
                right_eye_rotation=rotations[self.model.joint_names.index("right_eye")],
            ),
            (68,),
            "OpenXR output",
        )

    def control(self, channels):
        vector = np.zeros(68, np.float32)
        for name, value in channels.items():
            if name not in self.names or not 0 <= value <= 1:
                raise ValueError("Invalid OpenXR channel or weight")
            vector[self.names.index(name)] = value
        return self.converter.openxr_to_pca(vector)


@dataclass(frozen=True)
class Take:
    name: str
    blink: float = 0
    jaw: float = 0
    smile: float = 0
    from_probe: bool = False

    def channels(self):
        result = {"jaw_drop": self.jaw}
        for side in ("l", "r"):
            result["eyes_closed_" + side] = self.blink
            result["lip_corner_puller_" + side] = max(self.smile, 0)
            result["lip_corner_depressor_" + side] = max(-self.smile, 0)
        return result

    @property
    def pure_blink(self):
        if self.from_probe or not self.blink:
            return False
        return all(
            k in {"eyes_closed_l", "eyes_closed_r"} or v == 0
            for k, v in self.channels().items()
        )


TAKES = (
    Take("neutral"),
    Take("blink25", 0.25),
    Take("blink50", 0.5),
    Take("blink75", 0.75),
    Take("blink", 1),
    Take("smile", smile=1, from_probe=True),
    Take("frown", smile=-1, from_probe=True),
    Take("brow", from_probe=True),
    Take("jaw", jaw=1, from_probe=True),
    Take("jaw_smile", jaw=0.7, smile=0.7),
    Take("jaw_smile50", jaw=0.7, smile=0.35),
    Take("jaw_mid", jaw=0.7),
    Take("jaw_frown50", jaw=0.7, smile=-0.5),
    Take("jaw_frown", jaw=0.7, smile=-1),
)


def sequences():
    """Explicit 24 fps holds and reversals, no interpolated poses implied."""
    blink = [0, 1, 2, 3, 4, 4, 3, 2, 1, 0]
    reverse = [9] * 6 + [10, 11, 12] + [13] * 6 + [12, 11, 10] + [9] * 6
    return {
        "blink": [TAKES[i] for i in blink],
        "reversal": [TAKES[i] for i in reverse],
        "probes": [TAKES[i] for i in (0, 4, 5, 6, 7, 8)],
    }


def timeline(path):
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "clip",
                "frame",
                "seconds",
                "cage",
                "source",
                "blink",
                "jaw",
                "smile",
                "brow",
            ]
        )
        for name, sequence in sequences().items():
            for frame, take in enumerate(sequence):
                writer.writerow(
                    [
                        name,
                        frame,
                        frame / 24,
                        take.name + ".npz",
                        "actor_pca" if take.from_probe else "OpenXRConversion",
                        take.blink,
                        take.jaw,
                        take.smile,
                        int(take.name == "brow"),
                    ]
                )


def joint_probe(rig, directory):
    """Independent raw FK diagnostic. No jaw joint exists in v4 HEAD.

    Joint rotations are explicit inputs to FK. The forward converter returns
    only 383 PCA weights. The reverse mapper accepts the two gaze rotations
    separately. These diagnostic meshes are not contact-corrected proof poses.
    """
    model = rig.model
    names = list(model.joint_names)
    if set(names) != {"neck", "head", "left_eye", "right_eye"}:
        raise ValueError("Unexpected v4 HEAD joints")
    zero = np.zeros((4, 3), np.float32)
    gaze = zero.copy()
    gaze[[names.index("left_eye"), names.index("right_eye")], 1] = np.deg2rad(12)
    head = zero.copy()
    head[names.index("head")] = np.deg2rad([4, -9, 3])
    pca = rig.control({})
    jaw = rig.control({"jaw_drop": 0.7})
    baseline = rig.pose(pca, zero)
    eye_turn = rig.pose(pca, gaze)
    head_turn = rig.pose(pca, head)
    jaw_motion = rig.pose(jaw, zero)
    estimate = rig.reverse(pca, gaze)
    look = {
        name: float(value)
        for name, value in zip(rig.names, estimate, strict=True)
        if name.startswith("eyes_look")
    }
    look_only = rig.control(look)
    indices = rig.surface.group("eyes") > 0.5
    lower = rig.surface.group("lower_teeth_and_gums") > 0.5
    world = model.bone_aligned_to_world_aligned_rotations(head + gaze)
    roundtrip = model.world_aligned_to_bone_aligned_rotations(world)

    def peak(diff):
        return float(np.linalg.norm(diff, axis=1).max())

    report = {
        "joint_names": names,
        "joint_bind": rig.joint_bind,
        "frame": model.rotation_frame.value,
        "frame_roundtrip_rad": peak(roundtrip - head - gaze),
        "head_peak_mm": peak(head_turn - baseline),
        "gaze_eye_peak_mm": peak((eye_turn - baseline)[indices]),
        "gaze_non_eye_peak_mm": peak((eye_turn - baseline)[~indices]),
        "jaw_pca_lower_arch_peak_mm": peak((jaw_motion - baseline)[lower]),
        "look_from_rotations": look,
        "look_to_pca_norm": float(np.linalg.norm(look_only)),
        "look_to_pca_eye_peak_mm": peak(
            (rig.pose(look_only, zero) - baseline)[indices]
        ),
        "jaw_drop_estimate": float(rig.reverse(jaw, zero)[rig.names.index("jaw_drop")]),
    }
    if (
        report["frame_roundtrip_rad"] > 1e-5
        or report["head_peak_mm"] < 1
        or report["gaze_eye_peak_mm"] < 1
        or max(look.values()) <= 0
        or report["jaw_pca_lower_arch_peak_mm"] < 1
    ):
        raise ValueError("Nonidentity joint probe failed")
    np.savez(
        directory / "joint-probe.npz",
        rest=baseline,
        head=head_turn,
        gaze=eye_turn,
        jaw=jaw_motion,
        head_axis_angles=head,
        gaze_axis_angles=gaze,
        jaw_pca=jaw,
    )
    (directory / "joint-probe.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    return report


def oracle_controls(actor, folder, surface):
    """Tie the production basis and one neutral registration to one oracle.

    The upstream field can reposition the arches independently at rest. The
    skin, tongue and eyes must still coincide with the registered v4 bind.
    Other field-specific coefficients are not raw GNM PCA weights.
    """
    from .oracle import POSES, require_payload

    def digest(path):
        with path.open("rb") as stream:
            return hashlib.file_digest(stream, "sha256").hexdigest()

    data = json.loads(actor.read_text(encoding="utf8"))
    hashes = {"actor": digest(actor)}
    for key in ("actions", "checkpoint", "rest_field"):
        if data.get(key):
            path = Path(data[key])
            hashes[key] = digest(path if path.is_absolute() else actor.parent / path)
    controls, records = {}, {}
    same = None
    for name, recipe in POSES.items():
        directory = folder / name
        manifest = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
        sources = manifest["sha256"]
        if (
            manifest["schema"] != 1
            or manifest["pose"] != name
            or manifest["controls"] != recipe
            or any(sources.get(key) != value for key, value in hashes.items())
            or (same is not None and sources != same)
        ):
            raise ValueError(
                f"Inconsistent actor, controls or oracle sources for {name}"
            )
        same = sources
        records[name] = require_payload(directory, manifest)["mesh.npz"]
        path = directory / "mesh.npz"
        with np.load(path, allow_pickle=False) as probe:
            positions = checked(
                probe["vertices"], surface.vertices.shape, "oracle mesh"
            )
            weights = checked(probe["pose"][:383], (383,), "actor PCA")
            gaze = checked(probe["gaze"], (2,), "actor gaze")
        if name == "neutral":
            stable = (surface.group("upper_teeth_and_gums") < 0.5) & (
                surface.group("lower_teeth_and_gums") < 0.5
            )
            if (
                not stable.any()
                or np.any(weights)
                or np.any(gaze)
                or not np.allclose(
                    positions[stable], surface.vertices[stable], atol=0.001, rtol=0
                )
            ):
                raise ValueError("Oracle neutral disagrees with registered bind")
        if name == "blink" and np.any(gaze):
            raise ValueError("The isolated blink reference requires neutral gaze")
        controls[name] = weights, gaze
    return controls, {"sources": same, "meshes": records}


def gaze_rotations(model, registration, degrees):
    """Transport the field's capture-space yaw/pitch into both GNM joint frames."""
    yaw, pitch = np.deg2rad(checked(degrees, (2,), "actor gaze"))
    world = np.zeros((4, 3), np.float32)
    if yaw == pitch == 0:
        return world
    # Rotation vectors are axial. The registration is a proper similarity,
    # so the inverse change of basis must remove scale and translation.
    inverse = registration.linear.T / np.linalg.norm(registration.linear[0])
    turn = np.array([pitch, -yaw, 0.0]) @ inverse
    for joint in ("left_eye", "right_eye"):
        world[model.joint_names.index(joint)] = turn
    return checked(
        model.world_aligned_to_bone_aligned_rotations(world), (4, 3), "gaze joints"
    )


def build(actor, mapper, probes, directory, *, joint_bind="gnm", tongue_envelope=None):
    directory.mkdir(parents=True, exist_ok=True)
    rig = HeadRig(
        json.loads(actor.read_text(encoding="utf-8")), mapper, joint_bind=joint_bind
    )
    poses, source = oracle_controls(actor, probes, rig.surface)
    calibration, _ = poses["jaw"]
    rig.calibrate_oral(calibration)
    extra = {}
    if tongue_envelope is not None:
        from .tongue import calibrate, controls

        table = controls(json.loads(tongue_envelope.read_text(encoding="utf8")))
        calibrate(rig, table)
        extra["tongue_calibration"] = table
    rig.save(
        directory / "rest.npz",
        rig.surface.vertices,
        jaw_calibration=calibration,
        joint_bind=rig.joint_bind,
        oral_correction=rig.contact.oral_delta,
        **extra,
    )
    timeline(directory / "motion.csv")
    joint_probe(rig, directory)
    summary = {
        "oracle": source,
        "joint_bind": rig.joint_bind,
        "identity_error_mm": rig.fit_error,
        "basis_error_mm": rig.basis_error,
        "oral_bind_max_mm": float(np.linalg.norm(rig.contact.oral_delta, axis=1).max()),
        "poses": {},
    }
    if tongue_envelope is not None:
        summary["tongue_envelope_sha256"] = hashlib.sha256(
            tongue_envelope.read_bytes()
        ).hexdigest()
    for take in TAKES:
        if take.from_probe:
            pca, gaze = poses[take.name]
        else:
            pca, gaze = rig.control(take.channels()), np.zeros(2)
        rotations = gaze_rotations(rig.model, rig.registration, gaze)
        xr = rig.reverse(pca, rotations)
        raw, error = rig.registered_pose(pca, rotations)
        corrected, count = rig.contact.solve(
            rig.registration.upright(raw),
            blink=take.blink,
            jaw=take.jaw,
            smile=take.smile,
            isolate_blink=take.pure_blink,
            seal_lips=take.name in {"neutral", "brow", "frown"} or take.pure_blink,
        )
        vertices = rig.registration.from_upright(corrected)
        rig.save(
            directory / (take.name + ".npz"),
            vertices,
            pca=pca,
            openxr_estimate=xr,
            rotations=rotations,
        )
        delta = np.linalg.norm(vertices - raw, axis=1)
        summary["poses"][take.name] = {
            "forward_error_mm": error,
            "relaxed_vertices": count,
            "corrections_mm_p50_p95_max": {
                str(name): np.percentile(delta[mask > 0.5], [50, 95, 100]).tolist()
                for name, mask in zip(
                    rig.surface.group_names, rig.surface.groups, strict=True
                )
            },
        }
        print(take.name, error, count, flush=True)
    (directory / "rig.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("actor", "mapper", "probes", "directory"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--joint-bind",
        choices=JOINT_BINDS,
        default="gnm",
        help="Native identity pivots or the full-rest regressor used by gaussian-head",
    )
    parser.add_argument(
        "--tongue-envelope",
        type=Path,
        help="Optional JSON list of OpenXR jaw and tongue samples for a shared bind",
    )
    args = parser.parse_args()
    build(**vars(args))
