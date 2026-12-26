"""Fail-closed project manifest, environment diagnostics, and project scaffolding."""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

MANIFEST_FORMAT = "gaussian-head.project/1"
SUPPORTED_MANIFEST_FORMATS = (MANIFEST_FORMAT, "workbench.gaussian-head/1")
MANIFEST_FILENAME = "gaussian_head.json"
DEFAULT_GNM_V4_CACHE = Path.home() / ".cache" / "gnm" / "models" / "v4_0" / "gnm_head.npz"
DEFAULT_VERIFICATION_YAWS = (0.0, -30.0, 30.0)


def sha256_file(path: Path) -> str:
    """Return hex SHA-256 digest of a local file."""
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def resolve_local(root: Path, rel: str | Path, *, allow_external: bool = False) -> Path:
    """Resolve a path relative to project root, blocking path traversal by default."""
    base = Path(root).resolve()
    raw = Path(rel)
    if raw.is_absolute():
        if not allow_external:
            raise ValueError(f"Absolute path disallowed in manifest field: {rel}")
        return raw.resolve()
    target = (base / raw).resolve()
    if not allow_external:
        try:
            target.relative_to(base)
        except ValueError as exc:
            raise ValueError(
                f"Path escapes project root ({base}): {rel}"
            ) from exc
    return target


def manifest_path(project_or_manifest: Path) -> Path:
    """Accept either a project directory or a direct path to gaussian_head.json."""
    path = Path(project_or_manifest)
    if path.is_dir():
        return path / MANIFEST_FILENAME
    return path


def _validate_str_list(value: Any, field: str) -> list[str]:
    if not isinstance(value, list) or not all(
        isinstance(item, str) and item.strip() for item in value
    ):
        raise ValueError(f"Manifest field '{field}' must be a list of non-empty strings")
    return list(value)


def validate_manifest(data: dict[str, Any], root: Path) -> dict[str, Any]:
    """Fail-closed validation of workbench.gaussian-head/1 manifest documents."""
    if not isinstance(data, dict):
        raise ValueError("Manifest root must be a JSON object")
    fmt = data.get("format")
    if fmt not in SUPPORTED_MANIFEST_FORMATS:
        raise ValueError(
            f"Unsupported gaussian-head manifest format {fmt!r}; expected one of {SUPPORTED_MANIFEST_FORMATS!r}"
        )
    name = data.get("name")
    if not isinstance(name, str) or not name.strip():
        raise ValueError("Manifest requires a non-empty string 'name'")

    mode = data.get("mode", "native")
    if mode not in ("native", "external-stage"):
        raise ValueError(
            f"Unsupported manifest mode {mode!r}; expected 'native' or 'external-stage'"
        )

    checkpoints = data.get("checkpoints", {})
    if not isinstance(checkpoints, dict):
        raise ValueError("Manifest field 'checkpoints' must be a JSON object")
    for key, entry in checkpoints.items():
        if not isinstance(key, str) or not key.strip():
            raise ValueError("Checkpoint keys must be non-empty strings")
        if isinstance(entry, str):
            resolve_local(root, entry)
        elif isinstance(entry, dict):
            path_val = entry.get("path")
            if not isinstance(path_val, str) or not path_val.strip():
                raise ValueError(f"Checkpoint '{key}' requires a non-empty string 'path'")
            resolve_local(root, path_val)
            sha = entry.get("sha256")
            if sha is not None and (
                not isinstance(sha, str) or len(sha) != 64
            ):
                raise ValueError(f"Checkpoint '{key}' has invalid sha256 digest")
        else:
            raise ValueError(f"Checkpoint '{key}' must be a relative path or object")

    default_ckpt = data.get("default_checkpoint")
    if default_ckpt is not None:
        if not isinstance(default_ckpt, str) or default_ckpt not in checkpoints:
            raise ValueError(
                f"default_checkpoint {default_ckpt!r} is not present in checkpoints"
            )

    rig_cfg = data.get("rig", {})
    if not isinstance(rig_cfg, dict):
        raise ValueError("Manifest field 'rig' must be a JSON object")
    for numeric_key in (
        "forehead_cutoff_y_mm",
        "forehead_band_mm",
        "cranial_cutoff_z_mm",
        "cranial_band_mm",
    ):
        if numeric_key in rig_cfg:
            val = rig_cfg[numeric_key]
            if not isinstance(val, (int, float)) or isinstance(val, bool):
                raise ValueError(f"rig.{numeric_key} must be numeric")

    if "gnm_model" in rig_cfg and rig_cfg["gnm_model"] is not None:
        if not isinstance(rig_cfg["gnm_model"], str):
            raise ValueError("rig.gnm_model must be a string path or null")

    controls_rel = data.get("controls")
    if controls_rel is not None:
        if not isinstance(controls_rel, str) or not controls_rel.strip():
            raise ValueError("Manifest field 'controls' must be a relative path string")
        resolve_local(root, controls_rel)

    verify_cfg = data.get("verify", {})
    if not isinstance(verify_cfg, dict):
        raise ValueError("Manifest field 'verify' must be a JSON object")
    yaws = verify_cfg.get("camera_yaws_deg", list(DEFAULT_VERIFICATION_YAWS))
    if (
        not isinstance(yaws, list)
        or not yaws
        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in yaws)
    ):
        raise ValueError("verify.camera_yaws_deg must be a non-empty list of numbers")
    for limit_key in (
        "max_cranial_blink_px",
        "max_cranial_blink_mm",
        "max_dental_nonrigid_mm",
        "diff_gain",
    ):
        if limit_key in verify_cfg:
            val = verify_cfg[limit_key]
            if not isinstance(val, (int, float)) or isinstance(val, bool) or val <= 0:
                raise ValueError(f"verify.{limit_key} must be a positive number")

    if mode == "external-stage":
        ext = data.get("external_stage")
        if not isinstance(ext, dict):
            raise ValueError("external-stage mode requires an 'external_stage' object")
        script = ext.get("studio_script")
        if not isinstance(script, str) or not script.strip():
            raise ValueError("external_stage.studio_script must be a relative path")
        resolve_local(root, script)
        if "leased_runner" in ext and ext["leased_runner"] is not None:
            if not isinstance(ext["leased_runner"], str) or not ext["leased_runner"].strip():
                raise ValueError("external_stage.leased_runner must be a relative path or null")
            resolve_local(root, ext["leased_runner"])
        if "python" in ext and ext["python"] is not None:
            if not isinstance(ext["python"], str) or not ext["python"].strip():
                raise ValueError("external_stage.python must be a non-empty string or null")
        if "default_args" in ext:
            _validate_str_list(ext["default_args"], "external_stage.default_args")
        for flag_key in ("checkpoint_flag", "controls_flag"):
            if flag_key in ext and ext[flag_key] is not None:
                if not isinstance(ext[flag_key], str) or not ext[flag_key].startswith("-"):
                    raise ValueError(f"external_stage.{flag_key} must be a CLI flag string")

    return data


def load_manifest(project_or_manifest: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Load and validate gaussian_head.json, returning (root, manifest_file, data)."""
    mpath = manifest_path(project_or_manifest)
    if not mpath.is_file():
        raise FileNotFoundError(
            f"Missing gaussian-head manifest: {mpath}. Run `gaussian-head init <dir>` first."
        )
    data = json.loads(mpath.read_text(encoding="utf-8-sig"))
    root = mpath.parent.resolve()
    validate_manifest(data, root)
    return root, mpath.resolve(), data


def init_project(
    root: Path,
    *,
    name: str | None = None,
    gnm_model: str | None = None,
    mode: str = "native",
) -> dict[str, Any]:
    """Create a clean, private gaussian-head project skeleton outside Git."""
    project_root = Path(root).resolve()
    project_root.mkdir(parents=True, exist_ok=True)
    for sub in ("data", "checkpoints", "controls", "reports", "renders"):
        (project_root / sub).mkdir(exist_ok=True)

    mpath = project_root / MANIFEST_FILENAME
    if mpath.exists():
        _, resolved, existing = load_manifest(mpath)
        return {
            "created": False,
            "root": str(project_root),
            "manifest": str(resolved),
            "format": existing["format"],
            "name": existing["name"],
            "mode": existing.get("mode", "native"),
        }

    doc: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "name": name or project_root.name,
        "mode": mode,
        "rig": {
            "family": "google-gnm-v4",
            "gnm_model": gnm_model,
            "forehead_cutoff_y_mm": -36.0,
            "forehead_band_mm": 17.0,
            "cranial_cutoff_z_mm": -12.0,
            "cranial_band_mm": 26.0,
            "dental_rigid_kabsch": True,
            "corneal_refraction": True,
            "two_sphere_lid_collision": True,
            "sticky_lips_grid": "5x19",
        },
        "checkpoints": {},
        "default_checkpoint": None,
        "controls": None,
        "verify": {
            "camera_yaws_deg": list(DEFAULT_VERIFICATION_YAWS),
            "uncropped_full_head": True,
            "all_splat_anatomical_band": True,
            "max_cranial_blink_px": 0.25,
            "max_cranial_blink_mm": 0.10,
            "max_dental_nonrigid_mm": 0.05,
            "diff_gain": 6.0,
        },
    }
    if mode == "external-stage":
        doc["external_stage"] = {
            "studio_script": "studio.py",
            "leased_runner": None,
            "python": None,
            "default_args": [],
        }

    validate_manifest(doc, project_root)
    mpath.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
    return {
        "created": True,
        "root": str(project_root),
        "manifest": str(mpath),
        "format": doc["format"],
        "name": doc["name"],
        "mode": mode,
    }


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def discover_gnm_model(explicit_path: Path | str | None = None) -> Path | None:
    """Locate an official `google/GNM` v4 `gnm_head.npz` without importing TensorFlow/JAX."""
    if explicit_path is not None:
        p = Path(explicit_path).expanduser()
        if p.is_file():
            return p.resolve()
    for env_key in ("GAUSSIAN_HEAD_ACTOR_GNM_MODEL", "GAUSSIAN_HEAD_GNM_MODEL", "GNM_MODEL_PATH"):
        val = os.environ.get(env_key)
        if val:
            p = Path(val).expanduser()
            if p.is_file():
                return p.resolve()
    if DEFAULT_GNM_V4_CACHE.is_file():
        return DEFAULT_GNM_V4_CACHE.resolve()
    models_root = Path.home() / ".cache" / "gnm" / "models"
    if models_root.is_dir():
        for cand in sorted(models_root.glob("v4*/gnm_head.npz"), reverse=True):
            if cand.is_file():
                return cand.resolve()
    return None


def discover_gnm_vertex_groups_dir(explicit_path: Path | str | None = None) -> Path | None:
    """Locate official `google/GNM` v4 fitter vertex groups (directory or bundled `.npz`).

    Uses `importlib.util.find_spec("gnm")` so installing `google-gnm` as a standard Python
    library automatically exposes its packaged fitter vertex groups without executing heavy
    TensorFlow/JAX top-level imports.
    """
    if explicit_path is not None:
        p = Path(explicit_path).expanduser()
        if p.is_dir() or p.is_file():
            return p.resolve()
    env_val = os.environ.get("GAUSSIAN_HEAD_ACTOR_GNM_VERTEX_GROUPS") or os.environ.get("GAUSSIAN_HEAD_GNM_VERTEX_GROUPS")
    if env_val:
        p = Path(env_val).expanduser()
        if p.is_dir() or p.is_file():
            return p.resolve()
    spec = importlib.util.find_spec("gnm")
    if spec is not None:
        roots: list[Path] = []
        if spec.submodule_search_locations:
            roots.extend(Path(loc) for loc in spec.submodule_search_locations)
        elif spec.origin:
            roots.append(Path(spec.origin).parent)
        for root in roots:
            cand = root / "prediction" / "data" / "fitter" / "vertex_groups"
            if cand.is_dir():
                return cand.resolve()
    return None


def doctor(project: Path | None = None) -> dict[str, Any]:
    """Report runtime capabilities for volumetric 3DGS head workflows (CPU-safe)."""
    has_numpy = _module_available("numpy")
    has_scipy = _module_available("scipy")
    has_torch = _module_available("torch")
    has_gsplat = _module_available("gsplat")
    has_pyside6 = _module_available("PySide6")
    has_gnm = _module_available("gnm")
    has_jax = _module_available("jax")
    has_optax = _module_available("optax")
    ffmpeg = shutil.which("ffmpeg")
    lease_env = os.environ.get("WORKBENCH_RUNTIME_LEASE")

    gnm_pkg_info: dict[str, Any] = {"installed": has_gnm}
    if has_gnm:
        try:
            gnm_pkg_info["version"] = importlib.metadata.version("google-gnm")
        except Exception:  # pragma: no cover - editable/unpacked gnm package
            gnm_pkg_info["version"] = "installed"

    torch_info: dict[str, Any] = {"installed": has_torch, "cuda_available": False}
    if has_torch and os.environ.get("CUDA_VISIBLE_DEVICES") != "-1":
        try:
            import torch

            torch_info["version"] = getattr(torch, "__version__", "unknown")
            torch_info["cuda_available"] = bool(torch.cuda.is_available())
            if torch_info["cuda_available"]:
                torch_info["device_name"] = torch.cuda.get_device_name(0)
        except Exception as exc:  # pragma: no cover - defensive runtime probe
            torch_info["probe_error"] = str(exc)
    elif has_torch:
        try:
            torch_info["version"] = importlib.metadata.version("torch")
            torch_info["cuda_hidden_by_env"] = True
        except Exception as exc:  # pragma: no cover
            torch_info["probe_error"] = str(exc)

    discovered_model = discover_gnm_model()
    gnm_candidate = discovered_model if discovered_model is not None else DEFAULT_GNM_V4_CACHE
    discovered_vg = discover_gnm_vertex_groups_dir()
    report: dict[str, Any] = {
        "format": MANIFEST_FORMAT,
        "python": sys.version.split()[0],
        "packages": {
            "numpy": has_numpy,
            "scipy": has_scipy,
            "torch": torch_info,
            "gsplat": has_gsplat,
            "PySide6": has_pyside6,
            "google_gnm": gnm_pkg_info,
            "jax": has_jax,
            "optax": has_optax,
        },
        "tools": {
            "ffmpeg": ffmpeg,
            "runtime_lease_env": lease_env,
        },
        "gnm_v4_model": {
            "path": str(gnm_candidate),
            "present": gnm_candidate.is_file(),
        },
        "gnm_vertex_groups": {
            "path": str(discovered_vg) if discovered_vg is not None else None,
            "present": discovered_vg is not None,
        },
        "ready_for_cpu_math": has_numpy,
        "ready_for_gnm_v4_fit": bool(has_gnm and has_jax and has_optax),
        "ready_for_gpu_render": bool(torch_info.get("cuda_available") and has_gsplat),
        "ready_for_studio_ui": has_pyside6,
    }
    if project is not None:
        report["project"] = inspect_project(project)
    return report


def inspect_project(project_or_manifest: Path) -> dict[str, Any]:
    """Fail-closed inspection of a gaussian-head project directory and its checkpoints."""
    root, mpath, data = load_manifest(project_or_manifest)
    checkpoints_report: dict[str, Any] = {}
    all_present = True
    for key, entry in data.get("checkpoints", {}).items():
        rel = entry if isinstance(entry, str) else entry["path"]
        resolved = resolve_local(root, rel)
        exists = resolved.exists()
        if not exists:
            all_present = False
        info: dict[str, Any] = {
            "path": rel,
            "exists": exists,
        }
        if exists and resolved.is_file():
            info["size_bytes"] = resolved.stat().st_size
            expected_sha = entry.get("sha256") if isinstance(entry, dict) else None
            if expected_sha is not None:
                actual = sha256_file(resolved)
                info["sha256_match"] = actual == expected_sha
                if actual != expected_sha:
                    raise ValueError(
                        f"Checkpoint '{key}' digest mismatch: expected {expected_sha}, got {actual}"
                    )
        checkpoints_report[key] = info

    controls_info: dict[str, Any] | None = None
    if data.get("controls"):
        cpath = resolve_local(root, data["controls"])
        controls_info = {
            "path": data["controls"],
            "exists": cpath.is_file(),
        }
        if not cpath.is_file():
            all_present = False

    external_info: dict[str, Any] | None = None
    if data.get("mode") == "external-stage":
        ext = data["external_stage"]
        studio_path = resolve_local(root, ext["studio_script"])
        runner_rel = ext.get("leased_runner")
        runner_path = resolve_local(root, runner_rel) if runner_rel else None
        external_info = {
            "studio_script": ext["studio_script"],
            "studio_exists": studio_path.is_file(),
            "leased_runner": runner_rel,
            "leased_runner_exists": runner_path.is_file() if runner_path else None,
            "python": ext.get("python"),
        }
        if not studio_path.is_file():
            all_present = False
        if runner_path is not None and not runner_path.is_file():
            all_present = False

    return {
        "format": data["format"],
        "name": data["name"],
        "mode": data.get("mode", "native"),
        "root": str(root),
        "manifest": str(mpath),
        "default_checkpoint": data.get("default_checkpoint"),
        "checkpoints": checkpoints_report,
        "controls": controls_info,
        "external_stage": external_info,
        "all_declared_files_present": all_present,
        "verify": data.get("verify", {}),
    }
