"""Full-fidelity volumetric 3D Gaussian head inference runtime."""

from .accel import Deploy, Program, install_live
from .context import AssetContext, discover_default_gnm_model, file_sha256
from .controls import CHANNELS, NAMES, PAIRS, VolumetricController
from .loader import restore_volumetric_model
from .material import Footprint, Material, portrait, portrait_base
from .parity import check_parity_thresholds, compare_stage_frame, parity_trajectory, unmasked_band_displacement_audit
from .raster import C0, T, ensure_gsplat, make_stage_cam, project, save_png, shade, u8
from .scores import Score, alma, cases, closure, play, retime, rotate, sustained
from .skin_neck import bind_body, load_torso_angles
from .stage import VolumetricStage

__all__ = [
    "AssetContext",
    "C0",
    "CHANNELS",
    "Deploy",
    "Footprint",
    "Material",
    "NAMES",
    "PAIRS",
    "Program",
    "Score",
    "T",
    "VolumetricController",
    "VolumetricStage",
    "alma",
    "bind_body",
    "cases",
    "check_parity_thresholds",
    "closure",
    "compare_stage_frame",
    "discover_default_gnm_model",
    "ensure_gsplat",
    "file_sha256",
    "install_live",
    "load_torso_angles",
    "make_stage_cam",
    "parity_trajectory",
    "play",
    "portrait",
    "portrait_base",
    "project",
    "restore_volumetric_model",
    "retime",
    "rotate",
    "save_png",
    "shade",
    "sustained",
    "u8",
    "unmasked_band_displacement_audit",
]
