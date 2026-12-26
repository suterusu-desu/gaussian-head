"""Configurable external asset context for the volumetric Gaussian head runtime.

All actor weights, canonical rest fields, tracking files, and calibration archives
stay strictly outside Git and are resolved via explicit paths or an external JSON
runtime configuration file.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


def file_sha256(path: str | Path) -> str:
    """Compute the SHA-256 hex digest of a file on disk."""
    with Path(path).open("rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def discover_default_gnm_model() -> Path | None:
    """Locate a cached official GNM head archive if installed locally."""
    env = os.environ.get("GAUSSIAN_HEAD_GNM_MODEL") or os.environ.get("GNM_MODEL_NPZ")
    if env:
        p = Path(env).expanduser()
        if p.is_file():
            return p.resolve()
    home = Path.home()
    for rel in (
        ".cache/gnm/models/v4_0/gnm_head.npz",
        ".cache/gnm/models/v3_0/gnm_head.npz",
    ):
        cand = home / rel
        if cand.is_file():
            return cand.resolve()
    return None


@dataclass
class AssetContext:
    """External asset and calibration path resolver for volumetric head inference."""

    asset_root: Path | None = None
    checkpoint: Path | None = None
    actions: Path | None = None
    rest_field: Path | None = None
    stage2: Path | None = None
    gnm_model: Path | None = None
    vertex_groups_dir: Path | None = None
    subject: Path | None = None
    rest_mesh: Path | None = None
    landmarks: Path | None = None
    openxr_map: Path | None = None
    gsplat_cuda_dir: Path | None = None
    calibration: dict[str, Path] = field(default_factory=dict)
    verify_data_hashes: bool = True
    verify_code_hashes: bool = False
    # Set only after validating a packaged actor. Ordinary raw builds retain
    # their stricter in-place scene and subject association.
    capture_scene_sha256: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        for attr in (
            "asset_root",
            "checkpoint",
            "actions",
            "rest_field",
            "stage2",
            "gnm_model",
            "vertex_groups_dir",
            "subject",
            "rest_mesh",
            "landmarks",
            "openxr_map",
            "gsplat_cuda_dir",
        ):
            val = getattr(self, attr)
            if val is not None and not isinstance(val, Path):
                setattr(self, attr, Path(val).expanduser())
        self.calibration = {
            k: (v if isinstance(v, Path) else Path(v).expanduser())
            for k, v in self.calibration.items()
        }

    def _resolve_rel(self, value: str | Path, base: Path | None) -> Path:
        p = Path(value).expanduser()
        if p.is_absolute() or base is None:
            return p
        return (base / p).resolve()

    @classmethod
    def from_json(cls, config_path: str | Path) -> "AssetContext":
        """Load an external runtime configuration JSON file.

        Relative paths are resolved against ``asset_root`` (when specified in the
        JSON) or the directory containing ``config_path``.
        """
        cfg_path = Path(config_path).expanduser().resolve()
        raw: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
        base_dir = cfg_path.parent
        root_raw = raw.get("asset_root")
        asset_root = (
            (base_dir / root_raw).resolve()
            if root_raw is not None and not Path(root_raw).expanduser().is_absolute()
            else (Path(root_raw).expanduser().resolve() if root_raw is not None else base_dir)
        )

        def opt_path(key: str) -> Path | None:
            v = raw.get(key)
            if not v:
                return None
            p = Path(v).expanduser()
            return p if p.is_absolute() else (asset_root / p).resolve()

        cal_raw = raw.get("calibration") or {}
        cal: dict[str, Path] = {}
        for k, v in cal_raw.items():
            if not v:
                continue
            p = Path(v).expanduser()
            cal[str(k)] = p if p.is_absolute() else (asset_root / p).resolve()

        ctx = cls(
            asset_root=asset_root,
            checkpoint=opt_path("checkpoint"),
            actions=opt_path("actions"),
            rest_field=opt_path("rest_field"),
            stage2=opt_path("stage2"),
            gnm_model=opt_path("gnm_model"),
            vertex_groups_dir=opt_path("vertex_groups_dir"),
            subject=opt_path("subject"),
            rest_mesh=opt_path("rest_mesh"),
            landmarks=opt_path("landmarks"),
            openxr_map=opt_path("openxr_map"),
            gsplat_cuda_dir=opt_path("gsplat_cuda_dir"),
            calibration=cal,
            verify_data_hashes=bool(raw.get("verify_data_hashes", True)),
            verify_code_hashes=bool(raw.get("verify_code_hashes", False)),
        )

        if "asset_hashes" in raw:
            ctx._verify_bundle(raw)
        return ctx

    def _verify_bundle(self, raw: dict[str, Any]) -> None:
        if not self.verify_data_hashes:
            raise ValueError("Bundle validation cannot be disabled")
        assets = [self.checkpoint, self.actions, self.stage2, self.rest_field, self.subject,
                  self.rest_mesh, self.landmarks, self.openxr_map, *self.calibration.values()]
        paths = [p for p in assets if p is not None]
        hashes = raw["asset_hashes"]
        if not hashes or set(hashes) != {p.name for p in paths} or len(hashes) != len(paths):
            raise ValueError("Incomplete asset inventory")
        if "asset_roles" in raw:
            # A typo in a controller name can disable it without changing
            # a single archived byte. Older packages list only file hashes.
            roles = {name: path.name for name in ("checkpoint", "actions", "stage2", "rest_field",
                                                   "subject", "rest_mesh", "landmarks", "openxr_map")
                     if (path := getattr(self, name)) is not None}
            roles.update({"calibration/" + key: path.name for key, path in self.calibration.items()})
            if roles != raw["asset_roles"]:
                raise ValueError("Asset roles differ from the packaged actor")
        for p in paths:
            if p.resolve().parent != self.asset_root or file_sha256(p) != hashes[p.name]:
                raise ValueError(f"Asset mismatch for {p.name}")
        if file_sha256(self.resolve_gnm_model()) != raw.get("gnm_hash"):
            raise ValueError("Expected the GNM model used at packaging")
        groups = self.resolve_vertex_groups_dir()
        if groups is None:
            raise ValueError("Set GAUSSIAN_HEAD_VERTEX_GROUPS to the GNM fitter vertex groups directory")
        found = {p.name: file_sha256(p) for p in groups.glob("*.npz")}
        if not found or found != raw.get("vertex_group_hashes"):
            raise ValueError("GNM vertex group set mismatch")
        self.capture_scene_sha256 = raw.get("capture_scene_sha256")

    def actor_hashes(self) -> dict[str, str]:
        """Identify an actor even when several fits share a checkpoint."""
        assets = dict(landmarks=self.landmarks, subject=self.resolve_subject(),
                      parent=self.resolve_stage2(), checkpoint=self.checkpoint,
                      rest=self.resolve_rest_field(), actions=self.actions,
                      rest_mesh=self.rest_mesh, openxr_map=self.openxr_map)
        assets.update({"calibration/" + name: path for name, path in self.calibration.items()})
        return {key: file_sha256(path) for key, path in assets.items() if path is not None}

    def resolve_gnm_model(self) -> Path:
        if self.gnm_model is not None and self.gnm_model.is_file():
            return self.gnm_model
        found = discover_default_gnm_model()
        if found is not None:
            return found
        raise FileNotFoundError(
            "GNM head model archive (gnm_head.npz) not found. Set gnm_model in runtime config "
            "or GAUSSIAN_HEAD_GNM_MODEL."
        )

    def resolve_rest_field(self, source_tag: str | None = None) -> Path:
        if self.rest_field is not None:
            return self.rest_field
        if self.asset_root is not None and source_tag:
            cand = self.asset_root / source_tag / "rest.pt"
            if cand.is_file():
                return cand
        if self.asset_root is not None:
            cand = self.asset_root / "rest.pt"
            if cand.is_file():
                return cand
        raise FileNotFoundError(
            f"Canonical rest field (rest.pt) not found for source={source_tag!r}."
        )

    def resolve_stage2(self) -> Path:
        if self.stage2 is not None:
            return self.stage2
        if self.asset_root is not None:
            for rel in ("stage2.pt", "origin/data/stage2.pt"):
                cand = self.asset_root / rel
                if cand.is_file():
                    return cand
        raise FileNotFoundError("Base avatar checkpoint (stage2.pt) not found in AssetContext.")

    def resolve_subject(self) -> Path:
        if self.subject is not None:
            return self.subject
        if self.asset_root is not None:
            cand = self.asset_root / "subject.npz"
            if cand.is_file():
                return cand
        raise FileNotFoundError("Subject basis archive (subject.npz) not found in AssetContext.")

    def resolve_landmarks(self) -> Path:
        if self.landmarks is not None:
            return self.landmarks
        if self.asset_root is not None:
            for rel in ("glr729_landmarks.npz", "origin/data/glr729_landmarks.npz"):
                cand = self.asset_root / rel
                if cand.is_file():
                    return cand
        raise FileNotFoundError("Landmark indices archive (glr729_landmarks.npz) not found.")

    def resolve_vertex_groups_dir(self) -> Path | None:
        if self.vertex_groups_dir is not None and self.vertex_groups_dir.is_dir():
            return self.vertex_groups_dir
        env = os.environ.get("GAUSSIAN_HEAD_VERTEX_GROUPS")
        if env and Path(env).expanduser().is_dir():
            return Path(env).expanduser()
        if self.asset_root is not None:
            for rel in (
                "vertex_groups",
                "origin/vendor_gnm/gnm/prediction/data/fitter/vertex_groups",
            ):
                cand = self.asset_root / rel
                if cand.is_dir():
                    return cand
        return None

    def resolve_openxr_map(self) -> Path | None:
        if self.openxr_map is not None and self.openxr_map.is_file():
            return self.openxr_map
        if self.asset_root is not None:
            for rel in ("openxr68_to_gnm383.npz", "origin/data/openxr68_to_gnm383.npz"):
                cand = self.asset_root / rel
                if cand.is_file():
                    return cand
        return None

    def resolve_calibration(
        self,
        key: str,
        *fallback_rel_paths: str | Path,
        required: bool = True,
    ) -> Path | None:
        """Resolve a calibration archive by logical key or fallback relative paths."""
        if key in self.calibration:
            p = self.calibration[key]
            if p.is_file() or not required:
                return p
            raise FileNotFoundError(f"Configured calibration[{key!r}] does not exist: {p}")
        if self.asset_root is not None:
            for rel in fallback_rel_paths:
                if not rel:
                    continue
                cand = self.asset_root / rel
                if cand.is_file():
                    return cand
        if required:
            tried = ", ".join(str(x) for x in fallback_rel_paths if x)
            raise FileNotFoundError(
                f"Calibration asset {key!r} not found (tried key in calibration map and [{tried}])."
            )
        return None

    def check_hash(self, path: Path, expected_sha256: str | None, label: str = "") -> None:
        """Verify SHA-256 data integrity when verification is enabled."""
        if not self.verify_data_hashes or not expected_sha256:
            return
        actual = file_sha256(path)
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 mismatch for {label or path.name}: expected {expected_sha256}, got {actual}"
            )
