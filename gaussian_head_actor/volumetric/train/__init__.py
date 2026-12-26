"""Volumetric Gaussian head training from external geometry, calibrations and registered captures.

Stage families (a coverage scan needs an initial fitted response):
  1. Free-space multiview 3DGS + SH3 reconstruction (freespace.py)
  2. GNM surface attachment + volumetric hair/ear separation (freespace.py)
  3. Canonical rest field + neutral adjoint subdivision + mobile recombination (canonical_stage.py)
  4. Motion-aware adjoint coverage scan + 1-axis/2-axis density growth (canonical_stage.py)
  5. Split-deconfounded temporal inverse rig registration (register.py)
  6. Volumetric Response + densified Refined fitting (stages.py)
  7. Articulate (Frontalis + Reflection) + Dental & Aperture fitting (stages.py)
  8. Corneal/Ocular photometry + Surface skin detail + Forehead Strain (stages.py)
  9. Jowl continuum + Cervical/submental fitting + static Hair SH patch (stages.py, calibrate_controls.py)
 10. Frame-independent actor control calibration + verifiable variant packaging (calibrate_controls.py)
"""

from .calibrate_controls import calibrate_actor_controls, deploy_hair_sh_patch, package_variant
from .canonical_stage import (
    contribution_map,
    grow_motion_aware_density,
    recombine_mobile_rest,
    scan_motion_coverage,
    seed_canonical,
    subdivide_neutral,
    train_canonical_rest,
    train_detail_rest,
    transfer_response_weights,
)
from .capture import RegisteredCapture, training_windows
from .data import CaptureDatasetPaths, CaptureSequence, FineTrainingSamples, SplitSpec, TrainingSamples
from .finetune import fit_surface
from .freespace import (
    attach_to_gnm_mesh,
    separate_hair_ears_and_resample_skin,
    skin_volume_mask,
    snap_to_triangles,
    train_freespace_3dgs,
    upgrade_freespace_sh3,
)
from .losses import (
    at_rate,
    band,
    bbox,
    build_glr_landmark_weights,
    freespace_crit,
    fullres_dssim,
    glr729_reprojection_loss,
    make_optimizer,
    nn_clip,
    percept,
    radius_loss,
    robust,
    sobel_edge_loss,
)
from .reconstruct import fit_rest, grow_dense, refine_dense
from .register import register_temporal_tracks
from .stages import (
    train_articulate,
    train_cervical,
    train_dental,
    train_jowl,
    train_ocular_cornea,
    train_refined,
    train_response,
    train_strain,
    train_surface_skin,
)

PIPELINE_STAGES = (
    ("stage1_freespace_3dgs", "Free-space multiview 3DGS + SH3 reconstruction"),
    ("stage2_attach_separate", "Closest-simplex GNM attachment + hair/ear volumetric separation"),
    ("stage3_canonical_rest", "Canonical volumetric rest + adjoint neutral subdivision + mobile recombine"),
    ("stage4_motion_density", "Motion-aware adjoint coverage scan + 1-axis/2-axis moment-matched growth"),
    ("stage5_temporal_register", "Split-deconfounded temporal inverse GNM v4 rig registration"),
    ("stage6_response_refined", "4-part volumetric Response + densified Refined fitting"),
    ("stage7_articulate_dental", "Frontalis/Reflection Articulate + Dental & Aperture fitting"),
    ("stage8_ocular_surface_strain", "Corneal optics/photometry + Surface skin detail + Forehead Strain"),
    ("stage9_jowl_cervical_hair", "Jaw continuum + Cervical/collar tissue + luminance-neutral Hair SH"),
    ("stage10_controls_package", "Frame-independent actor control calibration + SHA-256 variant packaging"),
)

__all__ = [
    "CaptureDatasetPaths",
    "CaptureSequence",
    "FineTrainingSamples",
    "PIPELINE_STAGES",
    "RegisteredCapture",
    "SplitSpec",
    "training_windows",
    "TrainingSamples",
    "at_rate",
    "attach_to_gnm_mesh",
    "band",
    "bbox",
    "build_glr_landmark_weights",
    "calibrate_actor_controls",
    "contribution_map",
    "deploy_hair_sh_patch",
    "fit_rest",
    "fit_surface",
    "freespace_crit",
    "fullres_dssim",
    "glr729_reprojection_loss",
    "grow_dense",
    "grow_motion_aware_density",
    "make_optimizer",
    "nn_clip",
    "package_variant",
    "percept",
    "radius_loss",
    "recombine_mobile_rest",
    "refine_dense",
    "register_temporal_tracks",
    "robust",
    "scan_motion_coverage",
    "seed_canonical",
    "separate_hair_ears_and_resample_skin",
    "skin_volume_mask",
    "snap_to_triangles",
    "sobel_edge_loss",
    "subdivide_neutral",
    "train_articulate",
    "train_canonical_rest",
    "train_cervical",
    "train_dental",
    "train_detail_rest",
    "train_freespace_3dgs",
    "train_jowl",
    "train_ocular_cornea",
    "train_refined",
    "train_response",
    "train_strain",
    "train_surface_skin",
    "transfer_response_weights",
    "upgrade_freespace_sh3",
]
