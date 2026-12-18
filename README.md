# gaussian-head

**Volumetric 3D Gaussian head pipeline built on anatomical [`google/GNM` v4](https://github.com/google/GNM) deformation** — end-to-end differentiable PyTorch + CUDA `gsplat` + live Qt6 studio, zero Blender, zero MetaHuman DNA, pure MIT core.

Each character lives in its own private project directory outside this repository. Actor captures, trained `.pt` weights, calibrated control tables, and renders never belong in Git.

## End-to-End Pipeline

```text
  Multi-view / performance capture (gaussian-head.capture/1)
                 │
                 ▼
  1. fit ────────┴──► Official google/GNM v4 (GLR-v4 729-pt + GMR-v4 + 17-loss FirstOrderFitter)
                 │    or zero-JAX differentiable PyTorch GNM fitter (--backend torch)
                 ▼
  2. train-canonical ─► Stage 1 volumetric 3DGS on neutral multi-view orbit
                 │      • Full 3×3 covariance transport (closed-form 2D polar + same-part JBS)
                 │      • Adjoint-visibility error-driven volumetric subdivision
                 ▼
  3. train-response ──► Stage 2 articulated ExpressionResponse (canonical identity & hair frozen)
                 │      • 4 exact-zero-at-neutral C¹ regional charts + pore-locked skin tangents
                 │      • Rigid SE(3) dental arches + physical CornealLens Snell refraction
                 │      • Optional SkinSurfaceFinish & BrowStrainField
                 ▼
  4. calibrate-controls ► Frame-independent semantic actions.npz + eye-rim/brow subspace shielding
                 │
                 ▼
  5. verify --render ─► Anti-blindfold uncropped 0°/±30° rest/blink/jaw + 6× diff plates
                 │
                 ▼
  6. studio ──────────► Live interactive Qt6 GPU/CPU viewer (CUDA Graph replay + orbit + scores)
```

## Why This Architecture Exists

Most open 3DGS head prototypes fail on the same five artifacts: flat 2D surfels popping at grazing silhouettes, upper-face blink modes pulling the forehead and hairline upward, rubbery shearing teeth during jaw opening, synthetic/painted eyeballs replacing real ocular photography, and cropped frontal verification that hides whole-head drift.

`gaussian-head` bakes the fixes directly into its differentiable rig, transport, optics, and verification gates:

1. **Volumetric 3D Gaussians with full 3×3 covariance transport:** Transports full 3D volumetric covariances ($L = (J_b R) \operatorname{diag}(s)$, $\Sigma = L L^\top$, nonzero 3rd axis — never flat 2D surfels) using closed-form 2D surface polar decomposition with a smooth repeated-eigenvalue guard, $C^\infty$ softplus singular-stretch bounds (`[0.48, 2.05]`), and non-cross-seam same-part JBS neighborhood blending.
2. **Full `google/GNM` v4 anatomical deformation:** 4-joint Forward Kinematics + Linear Blend Skinning (`neck`, `head`, `left_eye`, `right_eye` with conjugate or independent gaze), all 13 anatomical part IDs, official Apache-2.0 GNM v4 fitter vertex groups, two-sphere sclera + corneal-bulge eyelid sliding, `5×19` bidirectional `sticky_lips` contact sealing, and calibrated 68-OpenXR blendshape routing with a $C^1$ dental-arch lip non-penetration barrier (`0.000 mm` shift at neutral).
3. **Continuous cranial/forehead lock (zero hairline blink jump):** Attenuates upper-face expression modes (`[0:200]`) continuously in head-local coordinates above the brow band, independent of `part_id` or hockey-mask seams, while locking `PART_HAIR` to the rigid cranial frame and leaving the brow 100% live.
4. **Rigid SE(3) dental arches:** Pins the maxilla (`upper_teeth_and_gums`) rigidly to rest + bounded offset (eliminating graph-smoothing gum drift) and projects the mandible (`lower_teeth_and_gums`) onto its closest proper rigid motion via branchless CUDAGraph-safe polar decomposition ($\det(R) = +1$) with an exact-zero-at-neutral $C^\infty$ overbite ceiling.
5. **Physical corneal refraction on real photographed eyes:** Traces finite-distance meridional Snell ray bundles ($\eta = 1.336$) through the curved anterior corneal boundary (`backproject_in_cornea` + `trace_corneal_bundle`) and carries the exact analytical 3×3 spatial Jacobian $E = \operatorname{lerp}(I, J_{\text{fwd}} J_{\text{back}}, m)$ into ocular Gaussian covariances $\Sigma' = E \Sigma E^\top$, plus analytical eyelid-margin AO and world-locked catchlights. Never substitutes synthetic eyes.
6. **Anti-blindfold full-head verification:** Renders uncropped frontal and oblique fixed cameras (`0°`, `-30°`, `+30°`), audits displacement across **all** splats in the geometric cranial/hairline band regardless of `part_id` for both pure blink and raised-brow blink decoupling, audits dental-arch SE(3) rigidity, and writes `6×` amplified rest-vs-peak difference plates (`verify --render`).

## Quick Start

### 1. Install

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"

# For RTX/CUDA GPU rasterization (install PyTorch CUDA for your CUDA toolkit + gsplat) and live Qt6 studio:
# uv pip install -e ".[cuda,ui]"

# Optional: official Google GNM v4 library (GMR-v4 / GLR-v4 729-pt / 17-loss JAX fitter + OpenXR):
# (Recommended in a dedicated sidecar venv to keep the PyTorch CUDA runtime TensorFlow-free)
# uv pip install -e ".[gnm-fit]" "google-gnm[predict] @ git+https://github.com/google/GNM.git"
```

### 2. Run the Complete Synthetic End-to-End Pipeline (CPU or CUDA)

No private actor data or external downloads are required to exercise every stage end to end:

```powershell
gaussian-head doctor

# 1. Create a tiny runnable synthetic project + capture dataset
gaussian-head init-synthetic ./demo-project --resolution 32

# 2. Fit GNM expression & gaze tracks (built-in PyTorch fitter)
gaussian-head fit ./demo-project --capture ./demo-project/data/capture --backend torch --steps 60

# 3. Train Stage 1 canonical volumetric 3DGS (with mid-training adjoint subdivision)
gaussian-head train-canonical ./demo-project --capture ./demo-project/data/capture --epochs 6 --device auto

# 4. Train Stage 2 articulated ExpressionResponse (4 regional charts + CornealLens + Finish + Strain)
gaussian-head train-response ./demo-project --capture ./demo-project/data/capture --canonical ./demo-project/checkpoints/canonical.pt --steps 40 --with-cornea --with-finish --with-strain --device auto

# 5. Calibrate frame-independent semantic controls
gaussian-head calibrate-controls ./demo-project --fits ./demo-project/data/capture/gnm_v4_fits.npz --capture ./demo-project/data/capture

# 6. Verify with uncropped 0°/±30° 6× diff plates
gaussian-head verify ./demo-project --checkpoint response --render --resolution 64

# 7. Launch live Qt6 studio viewer (or non-interactive self-test)
gaussian-head studio ./demo-project --checkpoint response --test
```

For real multi-view / monocular human captures using official `google/GNM` v4 (`gnm_head.npz`), see **[docs/DATASET_AND_TRAINING.md](docs/DATASET_AND_TRAINING.md)**.

## Package Layout

| Module | Responsibility |
| --- | --- |
| `gaussian_head/rig.py` | Differentiable PyTorch `GNMRig(nn.Module)`: 4-joint FK+LBS, 13 part IDs, branchless CUDAGraph-safe 3×3 inverse/det/Rodrigues/polar math, closed-form 2D surface polar decomposition + same-part JBS, continuous cranial attenuation, rigid SE(3) dental arches, two-sphere corneal-bulge lid sliding, `5×19` `sticky_lips`, C¹ dental-arch lip barrier, 68-OpenXR routing, and `GNMRig.from_gnm_npz(...)`. |
| `gaussian_head/optics.py` | Differentiable PyTorch `CornealLens(nn.Module)`, `backproject_in_cornea`, `trace_corneal_bundle`, `refract_ocular_gaussians` (exact analytical covariance Jacobian), `eyelid_margin_ao`, and `corneal_specular_lobe`. |
| `gaussian_head/losses.py` | Full-resolution differentiable `fullres_dssim`, `sobel_edge_loss`, `perceptual_photo_loss`, `luminance_highpass`, and `highfreq_radius_loss`. |
| `gaussian_head/dataset.py` | `gaussian-head.capture/1` dataset contract (`capture.json` + `cameras.npz` + `frames.npy`/`frames/` + optional `landmarks_glr729.npz`), loader, and deterministic synthetic rig/capture generator. |
| `gaussian_head/fit.py` | Official `google/GNM` v4 `GLR-v4` 729-pt extractor + `GMR-v4` warm-start + 17-loss `FirstOrderFitter` backend, Kabsch similarity alignment (`compute_gnm_similarity_alignment`, `cap_cam_to_gnm_w2c`), and built-in zero-JAX PyTorch sequence/multi-view fitter (`fit_gnm_torch`). |
| `gaussian_head/model.py` | `VolumetricGaussianHead(nn.Module)` (degree-3 SH, rigid `PART_HAIR`, adjoint-visibility `contribution_map` + `subdivide_volumetric`), `ExpressionResponse(nn.Module)` (4 zero-at-neutral charts, `SkinSurfaceFinish`, `BrowStrainField`), `rasterize_gaussians` (CUDA `gsplat` + differentiable CPU fallback), atomic `.pt` checkpoint I/O, and `InferenceEngine` (CUDA Graph capture + eager parity check). |
| `gaussian_head/train.py` | Stage 1 `train_canonical`, Stage 2 `train_response`, `shield_subspace`, and `calibrate_controls` (`actions.npz`). |
| `gaussian_head/controls.py` | 24 semantic channels + 4 paired controls, C¹ Hermite curves, decoupled frontalis brow vs blink, nonlinear mid-blink lower-lid coupling, 9 presets, and 5 verification motion scores (`control_study`, `turntable`, `alma_study`, `sustained_jaw_reversal`, `blink_sweep`). |
| `gaussian_head/verify.py` | Anti-blindfold verification gates, part-label-independent cranial-band motion auditor, dental SE(3) rigidity auditor, uncropped `0°/-30°/+30°` plate & `6×` diff renderer, and fail-closed `verify_receipt.json`. |
| `gaussian_head/studio.py` | Live dark-theme Qt6 GPU/CPU studio viewer (drag orbit, scroll zoom, live sliders, presets, score playback, shortcuts, PNG+JSON snapshot, `--test` render/diff verification) + `external-stage` adapter. |
| `gaussian_head/manifest.py` | Fail-closed `gaussian-head.project/1` manifest (`gaussian_head.json`), path-traversal guard, SHA-256 verification, and environment `doctor`. |
| `gaussian_head/cli.py` | Standalone `gaussian-head` CLI (`doctor`, `init`, `init-synthetic`, `inspect`, `fit`, `train-canonical`, `train-response`, `calibrate-controls`, `verify`, `studio`). |

## Honest Current Baseline & Open Frontiers

This `0.3.0` release is a clean, reproducible volumetric 3DGS + `google/GNM` v4 baseline — **not** claimed to have closed every gap against commercial studio capture systems:

- **What works cleanly today:** End-to-end fitting, canonical volumetric training with error-driven subdivision, 4-region articulated expression training with locked hairline/forehead, rigid dental arches, physical corneal refraction on real photographed eyes, CUDA Graph live playback, and anti-blindfold verification.
- **Active research frontiers (next milestones):**
  - Deep oblique oral interior & lower dental/gumline continuity under extreme simultaneous jaw-open + camera-yaw angles.
  - Extreme diagonal gaze transitions near the nasal/temporal canthus.
  - Explicit relightable PBR-decomposed Gaussians / hybrid ray-traced Gaussian export for native DXR 1.2 / Vulkan RT engines.

## Testing & Packaging

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
pytest -v
uv build
```

## References & Acknowledgments

`gaussian-head` builds on and faithfully implements techniques from the following upstream open-source projects and peer-reviewed papers:

- **Google GNM v4 (Gaussian/Generic Neural Morphable Head Model):** Google Research, [`google/GNM`](https://github.com/google/GNM) (Apache-2.0) — canonical 17,821-vertex / 35,324-triangle head topology, 4-joint FK/LBS, 383-D expression PCA manifold, 68-OpenXR blendshape conversion, `GLR-v4` 729-point landmarks, `GMR-v4`, two-sphere eyeball collision, and `5×19` `sticky_lips` contact grids.
- **3D Gaussian Splatting:** B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis, *"3D Gaussian Splatting for Real-Time Radiance Field Rendering,"* ACM Transactions on Graphics (SIGGRAPH 2023).
- **GaussianAvatars:** S. Qian, T. Kirschstein, L. Schoneveld, D. Davoli, S. Giebenhain, and M. Nießner, *"GaussianAvatars: Photorealistic Head Avatars with Rigged 3D Gaussians,"* CVPR 2024.
- **SurFhead:** J. Lee, K. Kim, et al., *"SurFhead: Affine Rig Blending for Geometrically Accurate 2D Gaussian Surfel Head Avatars,"* ICLR 2025 (Jacobian-blended frame transport inspiration, adapted here to full volumetric 3D polar frames without flat 2D surfels).
- **GeoAvatar / Volumetric Covariance Transport:** Analytical polar decomposition and surface-anchored volumetric covariance transport across articulated facial meshes.
- **gsplat:** V. Ye, R. Li, J. Kerr, M. Turkulainen, B. Yi, Z. Pan, O. Seiskari, J. Ye, J. Hu, M. Tancik, and A. Kanazawa, *"gsplat: An Open-Source Library for Gaussian Splatting,"* JMLR 2025 ([`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat), Apache-2.0).

## Documentation & License

- [Architecture & Mathematical Spec](docs/ARCHITECTURE.md)
- [Dataset Format & Training Guide](docs/DATASET_AND_TRAINING.md)
- [LICENSE](LICENSE) — MIT License
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — upstream dependency licenses
