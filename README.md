# gaussian-head

**Full-fidelity volumetric 3D Gaussian head runtime and multi-stage training pipeline built on anatomical [`google/GNM` v4](https://github.com/google/GNM) deformation** — PyTorch + CUDA `gsplat` + in-process NVRTC kernels + CUDA Graph buffer reuse + live Qt6 studio, pure MIT core.

Each character lives in its own private asset directory outside this repository. Actor captures, trained `.pt` weights, calibrated `actions.npz` control tables, and renders never belong in Git.

## Architecture Overview (`v0.4.0`)

`gaussian-head` provides two tightly integrated layers:

1. **Full Production Volumetric Runtime & 10-Stage Training Pipeline (`gaussian_head.volumetric`)** — the complete multi-stage volumetric architecture supporting 725k+ Gaussian full-head reconstructions (free volumetric hair silhouette/curls/wisps + ear separation, closed-form 2D polar + footprint integration transport, 4-part articulated response, frontalis tissue, rigid dental arches + oral cavity/enamel/sublingual finish, meridional Snell corneal refraction + factored angular reflection integral + multi-sheet palpebral eyelids, skin micro-relief + forehead strain + jowl/cervical continuums + unified torso collar, actor-calibrated 596-D semantic + OpenXR-68 controls, in-process NVRTC C++17 kernels, and CUDA Graph live storage reuse).
2. **Self-Contained Synthetic / Quick-Start Pipeline (`gaussian_head.model`, `gaussian_head.train`, `gaussian_head.fit`, `gaussian_head.verify`, `gaussian_head.studio`)** — a lightweight runnable pipeline for synthetic smoke testing, `google/GNM` v4 fitting (`--backend gnm-v4` or `--backend torch`), anti-blindfold verification, and live Qt6 inspection.

## 10-Stage Volumetric Training Pipeline (`gaussian_head.volumetric.train`)

```text
  Calibrated multi-view neutral orbit + dynamic performance & stereo captures
                 │
                 ▼
  1. Free-Space 3DGS + SH3 ──► Unconstrained multiview 3DGS preserving full hair volume, curls, wisps, and ears
                 │
                 ▼
  2. Attach & Separate ──────► Exact closest-simplex GNM attachment + volumetric hair/ear separation from skin
                 │
                 ▼
  3. Canonical Rest & Split ─► Canonical volumetric rest field + adjoint-visibility neutral subdivision + mobile recombine
                 │
                 ▼
  4. Motion-Aware Density ───► Adjoint error scan across dynamic poses + 1-axis/2-axis moment-matched growth (~725k splats)
                 │
                 ▼
  5. Temporal Registration ──► Split-deconfounded GNM v4 inverse rig (GLR-729 + iris/lid/lip arcs + bidirectional flow)
                 │
                 ▼
  6. Response & Refined ─────► 4-part articulated volumetric Response -> densified Refined + rigid dental arches
                 │
                 ▼
  7. Articulate & Dental ────► Frontalis brow tissue + corneal Reflection + Dental & Aperture crown support
                 │
                 ▼
  8. Ocular / Skin / Strain ─► Meridional Snell Lens + Oculus/Window/LidField/Pigment/Incident + Surface + Strain
                 │
                 ▼
  9. Jowl / Cervical / Hair ─► Lower jaw continuum + Cervical/Collar tissue + luminance-neutral static Hair SH3
                 │
                 ▼
 10. Controls & Packaging ───► Frame-independent semantic + OpenXR-68 actions.npz + SHA-256 extension packaging
```

Run `gaussian-head volumetric-stages` to inspect the registered training stage table programmatically.

## Key Technical Invariants

1. **Volumetric 3D Gaussians with full 3×3 covariance & footprint transport:** Transports full volumetric covariances ($L = (J_b R)\operatorname{diag}(s)$, $\Sigma = L L^\top$) with closed-form 2D polar decomposition, $C^\infty$ singular-stretch bounds (`[0.48, 2.05]`), non-cross-seam JBS blending, and 24-NN ridge-affine `Footprint` integration with leverage control.
2. **Real photographed hair volume & ear separation:** Free-space multiview 3DGS reconstructs the full silhouette, curls, wisps, and pinna before surface attachment, preserving `PART_HAIR` anisotropy and static luminance-neutral SH3 calibration.
3. **Physical corneal refraction & factored angular reflection:** Traces meridional Snell ray bundles through the anterior cornea with exact analytical spatial Jacobians into ocular Gaussian covariances, paired with factored spherical-lobe directional specular integration (`angular_integral`), palpebral `LidField` / `Tension` / `Fringe` / `Pin` / `Lamina` / `Strand` eyelid transport, and `Sky` / `Prism` / `Stroma` / `RestLight` calibration.
4. **Rigid SE(3) dental arches & multi-stage oral interior:** Pins upper maxilla rigidly and projects lower mandible via proper rigid SE(3) fitting, paired with `Cavity` and 7-stage oral/enamel/vermilion/occlusal/sublingual finish modules.
5. **Decoupled hairline & brow stability:** Combines continuous cranial attenuation, `MidPressure` + `PressureTransport`, `Arc` + `Fibers`, `Elevation` / `Brow`, `Canthus`, `Cranial` forelock lock, and `BrowGlint` with unmasked all-visible-Gaussian verification across `y ∈ [-61, -36] mm` (explicitly verifying full hair/fringe volume exists alongside sub-0.01 mm blink stability).
6. **Real-time NVRTC + CUDA Graph playback:** Compiles 4 device-only C++17 kernels (`orient_field`, `skin`, `parent_delta`, `face_properties`) in-process via NVRTC and captures the full deformation graph with a TorchDispatch buffer-liveness reuse pass (`Audit`/`Reuse`), achieving bit-exact parity with eager execution.

## Quick Start

### 1. Install

```powershell
uv venv --python 3.12
uv pip install -e ".[dev]"

# For CUDA GPU rasterization (install PyTorch CUDA for your toolkit + gsplat) and live Qt6 studio:
# uv pip install -e ".[cuda,ui]"

# Optional: official Google GNM v4 library (recommended in a dedicated sidecar venv):
# uv pip install -e ".[gnm-fit]" "google-gnm[predict] @ git+https://github.com/google/GNM.git"
```

### 2. Run Native Full Volumetric Inference (External Private Runtime Config)

Keep all actor checkpoints, rest fields, and calibration archives outside Git and point to them with an external JSON file (`AssetContext.from_json`):

```powershell
# Inspect the 10-stage volumetric training pipeline registry
gaussian-head volumetric-stages

# Render any semantic pose preset with the native VolumetricStage (NVRTC + CUDA Graph)
gaussian-head volumetric-render ./private/runtime_config.json --preset grin --yaw 30 --resolution 800 --out ./private/out/grin.png

# Run unmasked all-visible-Gaussian blink & hairline band verification (0 deg, -30 deg, +30 deg)
gaussian-head volumetric-verify ./private/runtime_config.json --resolution 800 --out ./private/out/verify
```

### 3. Run the Self-Contained Synthetic End-to-End Pipeline (CPU or CUDA)

No private actor data or downloads are required to run the synthetic end-to-end smoke flow:

```powershell
gaussian-head doctor
gaussian-head init-synthetic ./demo-project --resolution 32
gaussian-head fit ./demo-project --capture ./demo-project/data/capture --backend torch --steps 60
gaussian-head train-canonical ./demo-project --capture ./demo-project/data/capture --epochs 6 --device auto
gaussian-head train-response ./demo-project --capture ./demo-project/data/capture --canonical ./demo-project/checkpoints/canonical.pt --steps 40 --with-cornea --with-finish --with-strain --device auto
gaussian-head calibrate-controls ./demo-project --fits ./demo-project/data/capture/gnm_v4_fits.npz --capture ./demo-project/data/capture
gaussian-head verify ./demo-project --checkpoint response --render --resolution 64
gaussian-head studio ./demo-project --checkpoint response --test
```

## Package Layout

| Module / Package | Responsibility |
| --- | --- |
| `gaussian_head/volumetric/` | Full volumetric 3DGS runtime: `context.py` (`AssetContext` + SHA-256 verification), `raster.py` (`gsplat` + SH3 + pinhole camera), `base_rig.py` (`OfficialGNMRig`, `BaseAvatarState`, `BlockDiagonalDeltas`, `cage_weight`), `material.py` (`Material`, `Footprint`, `portrait`, `install_hair_sh`), `response.py` (`Response`, `Refined`, `Frontalis`, `Articulate`, `Aperture`, `Dental`), `optics.py` (`Lens`, `Oculus`, `Reflection`, `Window`, `Pigment`, `Incident`, `Scatter`, `PupilLight`, `Sky`, `Prism`, `Stroma`, `RestLight`), `eyelids.py` (`LidField`, `Rim`, `Tension`, `Fringe`, `Pin`, `Strand`, `Lamina`), `oral.py` (`Cavity`, `EnamelFinish`..`SublingualFinish`), `skin_neck.py` (`Surface`, `Strain`, `Limit`, `Mentalis`, `Jowl`, `Cervical`, `Collar`, `Recovery`, `Cast`, `install_auricle`), `controls.py` (`VolumetricController`), `hooks.py` (`MidPressure`, `PressureTransport`, `Arc`, `Fibers`, `Elevation`, `Canthus`, `Cranial`, `BrowGlint`), `loader.py` (`restore_volumetric_model`), `stage.py` (`VolumetricStage`), `scores.py` (`play`, `rotate`, `cases`, `sustained`, `alma`, `closure`), `parity.py` (stage-by-stage parity & unmasked band audit). |
| `gaussian_head/volumetric/accel/` | In-process NVRTC C++17 compiler (`device.py`), 4 CUDA kernels (`material.cu`), compiled forward charts (`charts.py`), live accelerated transport/radiance (`live.py`), and TorchDispatch CUDA Graph buffer reuse (`reuse.py`). |
| `gaussian_head/volumetric/train/` | Complete 10-stage volumetric training pipeline: `losses.py`, `data.py` (`SplitSpec`, `CaptureSequence`, `TrainingSamples`, `FineTrainingSamples`), `freespace.py`, `canonical_stage.py`, `register.py`, `stages.py`, `calibrate_controls.py`. |
| `gaussian_head/{rig,optics,losses,dataset,fit,model,train,controls,verify,studio,manifest,cli}.py` | Self-contained synthetic/quick-start pipeline, `google/GNM` v4 fitting backend, live Qt6 viewer, project manifest, and unified `gaussian-head` CLI. |

## Milestones & Open Frontiers

- **Milestone 1 (Complete):** Exact bit-for-bit numerical and rendered-pixel inference parity on full-scale (~725k-Gaussian) volumetric checkpoints across all semantic controls, OpenXR-68 (including 2-eye vergence), captured dynamic takes, neutral orbits, and unmasked all-visible-Gaussian hairline/blink audits.
- **Milestone 2 (Complete):** Full 10-stage volumetric training pipeline retained cleanly in `gaussian_head.volumetric.train` with strict train/validation split guards and zero private data in Git.
- **Milestone 3 (Future Research Frontiers):** Pushing beyond the retained baseline toward relightable PBR-decomposed volumetric Gaussians, extreme-obliquity intraoral/canthus continuity, and native ray-traced Gaussian export.

## Testing & Packaging

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
pytest -v
uv build
```

## References & Acknowledgments

- **Google GNM v4 (Gaussian/Generic Neural Morphable Head Model):** Google Research, [`google/GNM`](https://github.com/google/GNM) (Apache-2.0) — canonical 17,821-vertex / 35,324-triangle head topology, 4-joint FK/LBS, 383-D expression PCA manifold, 68-OpenXR blendshape conversion, `GLR-v4` 729-point landmarks, `GMR-v4`, two-sphere eyeball collision, and `5×19` `sticky_lips` contact grids.
- **3D Gaussian Splatting:** B. Kerbl, G. Kopanas, T. Leimkühler, and G. Drettakis, *"3D Gaussian Splatting for Real-Time Radiance Field Rendering,"* ACM Transactions on Graphics (SIGGRAPH 2023).
- **GaussianAvatars:** S. Qian, T. Kirschstein, L. Schoneveld, D. Davoli, S. Giebenhain, and M. Nießner, *"GaussianAvatars: Photorealistic Head Avatars with Rigged 3D Gaussians,"* CVPR 2024.
- **SurFhead:** J. Lee, K. Kim, et al., *"SurFhead: Affine Rig Blending for Geometrically Accurate 2D Gaussian Surfel Head Avatars,"* ICLR 2025.
- **gsplat:** V. Ye, R. Li, J. Kerr, et al., *"gsplat: An Open-Source Library for Gaussian Splatting,"* JMLR 2025 ([`nerfstudio-project/gsplat`](https://github.com/nerfstudio-project/gsplat), Apache-2.0).

## Documentation & License

- [Architecture & Verification Contract](docs/ARCHITECTURE.md)
- [Dataset Format & Training Guide](docs/DATASET_AND_TRAINING.md)
- [LICENSE](LICENSE) — MIT License
- [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) — upstream dependency licenses
