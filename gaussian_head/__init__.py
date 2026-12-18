"""Volumetric 3D Gaussian head pipeline built on anatomical google/GNM v4 deformation.

MIT-licensed, character-agnostic differentiable PyTorch + gsplat core, full GNM v4 FK/LBS
and collision constraints, meridional Snell corneal refraction, Stage 1-2 training pipeline,
anti-blindfold full-head verification, and live Qt6 studio viewer.

Uses lazy submodule resolution (PEP 562) so pure-JAX/GNM sidecar environments can run
`gaussian-head fit --backend gnm-v4` without requiring PyTorch to be installed alongside JAX.
"""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, str] = {
    # controls
    "CHANNELS": ".controls",
    "PRESETS": ".controls",
    "SCORES": ".controls",
    "SemanticController": ".controls",
    "build_score": ".controls",
    "preset_channels": ".controls",
    # dataset
    "CAPTURE_FORMAT": ".dataset",
    "CaptureDataset": ".dataset",
    "create_synthetic_capture": ".dataset",
    "load_capture": ".dataset",
    "make_synthetic_rig": ".dataset",
    # fit
    "build_glr729_landmark_weights": ".fit",
    "build_glr729_part_multipliers": ".fit",
    "cap_cam_to_gnm_w2c": ".fit",
    "cap_gaze_deg_to_gnm_rot4x3": ".fit",
    "compute_gnm_similarity_alignment": ".fit",
    "default_gnm_to_capture_transform": ".fit",
    "extract_landmarks_glr729": ".fit",
    "fit_capture": ".fit",
    "fit_gnm_torch": ".fit",
    "gnm_eye_rot_to_cap_gaze_deg": ".fit",
    # losses
    "fullres_dssim": ".losses",
    "highfreq_radius_loss": ".losses",
    "perceptual_photo_loss": ".losses",
    "sobel_edge_loss": ".losses",
    # manifest
    "MANIFEST_FILENAME": ".manifest",
    "MANIFEST_FORMAT": ".manifest",
    "SUPPORTED_MANIFEST_FORMATS": ".manifest",
    "discover_gnm_model": ".manifest",
    "discover_gnm_vertex_groups_dir": ".manifest",
    "doctor": ".manifest",
    "init_project": ".manifest",
    "inspect_project": ".manifest",
    "load_manifest": ".manifest",
    "resolve_local": ".manifest",
    # model
    "BrowStrainField": ".model",
    "EvaluatedField": ".model",
    "ExpressionResponse": ".model",
    "InferenceEngine": ".model",
    "SkinSurfaceFinish": ".model",
    "VolumetricGaussianHead": ".model",
    "eval_sh_degree3": ".model",
    "load_checkpoint": ".model",
    "rasterize_gaussians": ".model",
    "save_checkpoint": ".model",
    # optics
    "CornealLens": ".optics",
    "backproject_in_cornea": ".optics",
    "corneal_specular_lobe": ".optics",
    "eyelid_margin_ao": ".optics",
    "refract_ocular_gaussians": ".optics",
    "trace_corneal_bundle": ".optics",
    # rig
    "CORNEAL_APEX_INDEX": ".rig",
    "GNMRig": ".rig",
    "LIMBUS_POINT_INDEX": ".rig",
    "NUM_PARTS": ".rig",
    "PART_CORNEA": ".rig",
    "PART_EYE_INNER": ".rig",
    "PART_HAIR": ".rig",
    "PART_LASH": ".rig",
    "PART_LID_LOWER": ".rig",
    "PART_LID_UPPER": ".rig",
    "PART_LIP_LOWER": ".rig",
    "PART_LIP_UPPER": ".rig",
    "PART_MOUTH_SOCK": ".rig",
    "PART_SKIN": ".rig",
    "PART_TEETH_LOWER": ".rig",
    "PART_TEETH_UPPER": ".rig",
    "PART_TONGUE": ".rig",
    "SCLERA_SIDE_INDICES": ".rig",
    "STICKY_LOWER_LIP_GRID": ".rig",
    "STICKY_UPPER_LIP_GRID": ".rig",
    "blend_polar_frames": ".rig",
    "cranial_support_weight": ".rig",
    "det_3x3_closed": ".rig",
    "inv_3x3_closed": ".rig",
    "polar_decompose_3x3": ".rig",
    "quat_to_rotmat": ".rig",
    "rigidify_arch": ".rig",
    "rodrigues": ".rig",
    "rotmat_to_quat": ".rig",
    "so3_log": ".rig",
    "sticky_lips_seal": ".rig",
    "surface_polar_factors": ".rig",
    # train
    "calibrate_controls": ".train",
    "shield_subspace": ".train",
    "train_canonical": ".train",
    "train_response": ".train",
    # verify
    "VERIFY_FORMAT": ".verify",
    "amplified_diff_rgb": ".verify",
    "audit_anatomical_band_motion": ".verify",
    "audit_arch_rigidity": ".verify",
    "audit_model_invariants": ".verify",
    "make_pinhole_camera": ".verify",
    "render_verification_plates": ".verify",
    "verify_project": ".verify",
    # volumetric (full multi-stage volumetric 3DGS + NVRTC + CUDA Graph runtime)
    "AssetContext": ".volumetric",
    "VolumetricController": ".volumetric",
    "VolumetricStage": ".volumetric",
    "restore_volumetric_model": ".volumetric",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str) -> Any:
    mod_name = _EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(mod_name, __name__)
    val = getattr(mod, name)
    globals()[name] = val
    return val
