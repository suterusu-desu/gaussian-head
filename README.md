# gaussian-head

A native volumetric Gaussian head renderer, calibrated capture tools and interactive Qt viewer built on anatomical [google/GNM v4](https://github.com/google/GNM). Keep actor data, training inputs, model weights and review media in a private folder outside Git.

## Build a new actor from footage

For the two-orbit, five-performance, four-hold capture protocol, start with
[reconstruction from raw video](docs/RAW_VIDEO.md). The build command
solves the cameras and identity, fits a free Gaussian cloud, registers
motion with Google GNM Prediction, then trains and calibrates the actor.

```powershell
python -m gaussian_head.raw ../private/footage.json --out ../private/run
gaussian-head volumetric-studio ../private/run/final/actor.json --tracks ../private/run/playback/playback.json
```

## Start with the full actor

Use the **volumetric** commands for a calibrated head. They load the actual response, optical transport, mouth, skin, shoulder and expression controls from the supplied archives. A separate small synthetic example below exercises the basic pipeline.

```powershell
uv pip install -e ".[cuda,ui,review]"
gaussian-head volumetric-studio ../private/actor.json --tracks ../private/capture.json
```

Drag to orbit. Try **B** to blink, then play a matched take or an independent study. Omit `--tracks` to use only live controls and independent tests.

- [Native viewer and controls](docs/VOLUMETRIC_STUDIO.md)
- [Replay, comparison, packaging and checks](docs/RETENTION.md)
- [Training from registered observations](docs/VOLUMETRIC_TRAINING.md)

## Fit a new capture

For a real capture, `gaussian-head fit` now selects [Google GNM Prediction](https://github.com/google/GNM/blob/main/gnm/prediction/README.md) by default. Install its [fitting dependencies](docs/DATASET_AND_TRAINING.md) first. The GLR landmarks, GMR initialization and temporal or multi-view fit provide measurements for registration. Studio uses the resulting rig and calibrated actor without running those predictors at display time. An existing registered take can be replayed without refitting it.

Use one continuous performance or a synchronized set of views of a single pose per fit. Keep the calibrated subject, cameras and original takes when comparing changes. The basic quick-start training commands below do not recreate a finished actor from a new fit.

The graph below describes the research stages. The available entry points resume from specific registered inputs or retained fields. The library does not automate every stage from arbitrary videos.

## Volumetric training stages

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
| `gaussian_head/volumetric/train/` | Capture loading, registered rest and density reconstruction, response fitting, full actor fine-tuning and stage-specific training functions. |
| `gaussian_head/{rig,optics,losses,dataset,fit,model,train,controls,verify,studio,manifest,cli}.py` | Self-contained synthetic/quick-start pipeline, `google/GNM` v4 fitting backend, live Qt6 viewer, project manifest, and unified `gaussian-head` CLI. |

## What the checks establish

A frozen actor can be tested against an independent lossless reference by replaying identical registered cameras and poses. The command reports every differing frame, returns a failing status above the chosen tolerance and records source error separately. The fixed-camera audit probes geometry and compositing visibility across the full forehead band. Review the films as well. A stable silhouette alone cannot establish correct eyelid contact, gaze direction, tooth visibility or skin detail.

A new fit is a separate experiment. Preserve the approved model and compare both full heads throughout each motion before promoting a candidate. A match on a retained actor does not establish reproduction of that actor from raw footage.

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
