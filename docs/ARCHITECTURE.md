# Architecture & Verification Contract

This document specifies the coordinate conventions, mathematical deformation pipeline, volumetric 3DGS model, eye optics and whole-head checks implemented in `gaussian-head-actor`.

## 1. Coordinate Frames & Anatomical Taxonomy

### Head-Local Capture Millimetres vs Raw `google/GNM` v4 Meters

- **Capture-mm convention (used throughout `gaussian-head-actor`):**
  - Units: millimetres (`mm`).
  - Axes: `+X` points toward the subject's left, `+Y` points downward toward the chin, and `-Z` points anteriorly out of the face (matching standard OpenCV pinhole camera conventions when looking along `+Z` from a frontal camera at negative `Z`).
  - Origin: `(0, mid_eye_y, head_z)` so eyes lie near `y ≈ 0 mm`, brows near `y ∈ [-29, 4] mm`, forehead above `y = -36 mm`, hairline near `y ≈ -56 mm`, and upper lip near `y ≈ +65 mm`.
- **Official `google/GNM` v4 `gnm_head.npz` convention:**
  - Units: metres (`m`), `template_vertex_positions` shape `(17821, 3)`, `triangles` shape `(35324, 3)`.
  - Axes: `+X` subject left, `+Y` upward toward crown, `+Z` anteriorly out of the face.
- **Exact proper SO(3) conversion (`GNMRig.from_gnm_npz(..., to_capture_mm=True)`):**
  - Applies `R_x(180°) = diag(1, -1, -1)` ($\det(R) = +1$, preserving triangle winding, outward normals, and left/right handedness), centers at `(0, 0.5 * (J_left_eye.y + J_right_eye.y), J_head.z)`, and scales by `1000.0`.
  - When fitting against capture cameras with official `google/GNM` v4 (`fit --backend gnm-v4`), `cap_cam_to_gnm_w2c` applies the exact inverse similarity transform to OpenCV `world_to_camera` matrices.

### 13 Strict Anatomical Part IDs (`gaussian_head/rig.py`)

| ID | Constant | Max World Scale (`mm`) | Transport Policy |
| --- | --- | --- | --- |
| `0` | `PART_SKIN` | `1.25` | Continuous cranial gate + pore-locked zero tangent residual |
| `1` | `PART_HAIR` | `12.50` | **Strictly rigid head-bone invariant** (zero expression transport) |
| `2` | `PART_LID_UPPER` | `0.95` | Two-sphere corneal-bulge slide + orbit chart |
| `3` | `PART_LID_LOWER` | `0.95` | Two-sphere corneal-bulge slide + orbit chart |
| `4` | `PART_LIP_UPPER` | `1.00` | `5×19` `sticky_lips` + C¹ dental-arch lip barrier + oral chart |
| `5` | `PART_LIP_LOWER` | `1.00` | `5×19` `sticky_lips` + C¹ dental-arch lip barrier + oral chart |
| `6` | `PART_EYE_INNER` | `1.25` | Eye-joint FK/LBS + physical `CornealLens` refraction |
| `7` | `PART_CORNEA` | `1.45` | Eye-joint FK/LBS (excluded from splitting) |
| `8` | `PART_MOUTH_SOCK` | `1.80` | Pinned on neutral Stage 1; oral chart in Stage 2 |
| `9` | `PART_TEETH_UPPER` | `1.35` | **Rigid SE(3) polar projection** (zero per-tooth shear) |
| `10` | `PART_TEETH_LOWER` | `1.35` | **Rigid SE(3) polar projection** (zero per-tooth shear) |
| `11` | `PART_TONGUE` | `1.45` | Pinned on neutral Stage 1; oral chart in Stage 2 |
| `12` | `PART_LASH` | `1.20` | Follows lid rim cleanly |

**Same-part JBS adjacency (`build_same_part_adjacency`):** Per-triangle deformation frames blend exclusively across edge-adjacent neighbors sharing the exact same `part_id`, eliminating lid-to-eyeball, lip-to-tooth, and skin-to-hair cross-seam bleed.

## 2. Differentiable Rig & Volumetric Covariance Transport

1. **Continuous cranial attenuation (`cranial_support_weight`):**
   Upper-face PCA modes (`[0:200]` in GNM v4) and facial Gaussian transport are multiplied by:
   $$w_{\text{cran}}(x, y, z) = \operatorname{smoothstep}\!\left(\frac{y - y_{\text{cut}}}{b_y}\right) \cdot \operatorname{smoothstep}\!\left(\frac{-z - z_{\text{cut}}}{b_z}\right)$$
   with default `y_cut = -36 mm`, `b_y = 17 mm`, `z_cut = -12 mm`, `b_z = 26 mm`. Because the gate depends strictly on head-local 3D geometry rather than semantic labels, upper-forehead `PART_SKIN` splats near the hairline stay locked during eye blinks while the brow stays 100% live.
2. **4-Joint FK + LBS (`GNMRig.forward`):**
   Evaluates exact differentiable Rodrigues rotations (`rodrigues` / `so3_log`) over the 4-joint chain `[-1, 0, 1, 1]` (`neck`, `head`, `left_eye`, `right_eye`) with conjugate `(2,)` or independent `(2, 2)` eye gaze angles.
3. **Rigid SE(3) dental arches (`rigidify_arch` & `ExpressionResponse`):**
   Pins `upper_teeth_and_gums` (maxilla) strictly rigidly to `V_rest + bounded_offset` (eliminating graph-smoothing gum drift) and projects `lower_teeth_and_gums` (mandible) onto its closest proper rigid motion ($\det(R) = +1$) via branchless scaled Higham Newton-Schulz polar decomposition (`polar_decompose_3x3`, zero `cuSOLVER` calls → CUDAGraph-safe) with an exact-zero-at-neutral $C^\infty$ overbite ceiling.
4. **Two-sphere corneal-bulge eyelid sliding & `5×19` `sticky_lips`:**
   Uses the official Apache-2.0 `google/GNM` anatomical eyeball markers (`SCLERA_SIDE_INDICES`, `CORNEAL_APEX_INDEX`, `LIMBUS_POINT_INDEX`) to compute the continuous sclera-plus-corneal-bulge surface radius and prevent lid/eyeball interpenetration (`eyeball_collision_loss`, smooth `slide_lids`), paired with the `5×19` interior lip-contact grids (`sticky_lips_loss`, `sticky_lips_seal`).
5. **Closed-form 2D surface polar decomposition (`surface_polar_factors`):**
   Maps canonical unit tangent frames $T_0$ to deformed tangents $L = (E_d E_c^{-1}) T_0$, solves $P = \sqrt{L^\top L}$ in closed form without dividing by near-zero eigenvalue gaps, applies $C^\infty$ softplus singular-stretch bounds (`[0.48, 2.05]`) via `bounded_stretch`, and blends across same-part neighbors (`blend_polar_frames`).
   Every volumetric Gaussian is transported with full 3×3 covariance:
   $$x_i' = T_i' + J_i (x_i - T_i), \qquad L_i = (J_i R_i)\operatorname{diag}(s_i), \qquad \Sigma_i' = L_i L_i^\top$$
   and view directions are rotated into each splat's material frame before evaluating degree-3 Spherical Harmonics (`eval_sh_degree3`).
6. **Adjoint-visibility volumetric subdivision (`contribution_map`, `subdivide_volumetric`):**
   Injects a 4-channel zero probe into `rasterize_gaussians(..., extra_features=v)` and takes exact `torch.autograd.grad` against pixel error and luminance high-pass contrast to rank splats by visibility-weighted merit. Selected splats split along their longest axis with offset $\sqrt{1 - \gamma^2}\, s_{\max}$ and child opacity $1 - (1 - o)^{1/(2\gamma)}$, preserving first moment, axial variance, and optical depth.

## 3. Stage 2 Articulated Expression Response & Corneal Optics

- **4-Region Exact-Zero-at-Neutral Charts (`ExpressionResponse`):**
  Smooth anatomical partition over `[left_orbit, right_orbit, midface, oral]` driven by normalized expression slices + sparse geometric displacements. Every branch uses `_ZeroAtNeutralMap` ($f(e) = \text{direct}(e) + h(e) - h(0)$), guaranteeing exact identity at $e = 0$. Vertex offsets undergo 2-pass graph Laplacian smoothing followed by rigid SE(3) dental-arch projection; exterior `PART_SKIN` splat residuals optionally zero out tangential $(du, dv)$ slide (`lock_skin_tangents=True`) so dermal pores never drift across skin.
- **Physical Corneal Refraction (`CornealLens` in `gaussian_head/optics.py`):**
  Operates exclusively on real photographed `PART_EYE_INNER` Gaussians behind the curved anterior limbus cap:
  1. `backproject_in_cornea` maps observed rest iris positions through the anterior corneal sphere ($\eta = 1.336$) into physical anterior-chamber coordinates together with exact analytical Jacobian $J_{\text{back}}$.
  2. `trace_corneal_bundle` solves stationary optical path length in the meridional plane to the finite-distance camera pinhole via 6 damped Newton iterations (`< 1e-7` Snell residual) and outputs the virtual refracted position plus analytical spatial Jacobian $J_{\text{fwd}}$.
  3. Transports ocular covariance via $E = \operatorname{lerp}(I, J_{\text{fwd}} J_{\text{back}}, m)$ and $\Sigma' = E \Sigma E^\top$, alongside bounded view/gaze-conditioned iris illumination (zero frame-ID overfitting).
- **Optional Surface Finish & Brow Strain (`SkinSurfaceFinish`, `BrowStrainField`):**
  - `SkinSurfaceFinish`: material-frame color/opacity/micro-displacement residual conditioned on displacement, tangent stretch/compression, and local view angle.
  - `BrowStrainField`: smooth `5×7` normalized Gaussian spline over the frontalis brow region with analytical spatial Jacobian covariance transport (strictly zero at neutral).
- **CUDA Graph Replay (`InferenceEngine`):**
  On CUDA devices, captures the complete deformation + response + optics evaluation graph (using branchless cofactor inverses and zero GPU-CPU syncs) and asserts tight eager parity (`< 1e-3`) before enabling low-latency replay.

## 4. Whole-Head Verification (`gaussian_head/verify.py`)

`gaussian-head-actor verify` fails closed (`exit 2`) unless every contract gate passes:

1. **Uncropped full-head multi-camera sweeps:** At least one frontal (`0°`) and two oblique (`-30°`, `+30°`) fixed cameras keeping crown, hairline, ears, and neck inside the frame.
2. **Part-label-independent cranial-band motion gates (`audit_anatomical_band_motion`):** Evaluates max and p99 3D displacement (`mm`) and projected pixel displacement (`px`) across **every** splat inside the geometric cranial/hairline band regardless of `part_id` for BOTH pure eye blink (`cranial_blink_band`) AND blink on top of raised brows (`raised_brow_blink_band`; default limits: `<= 0.10 mm` and `<= 0.25 px`).
3. **Dental-arch SE(3) rigidity gate (`audit_arch_rigidity`):** Measures max non-rigid Procrustes residual (`mm`) across teeth + gums under wide jaw opening (default limit: `<= 0.05 mm`).
4. **Rendered uncropped `6×` difference plates (`verify --render`):** Renders actual frontal & oblique rest/blink/jaw PNGs plus `6×` amplified rest-vs-peak difference strips (`reports/verify_plates/`) and writes a machine-readable `reports/verify_receipt.json`.

## 5. Full Volumetric Production Runtime (`gaussian_head.volumetric`)

For full-scale (~725k-Gaussian) production reconstructions, `gaussian_head.volumetric` provides the complete modular runtime and NVRTC/CUDA-Graph acceleration stack configured strictly through external JSON (`AssetContext.from_json`):

1. **External Asset Resolution (`volumetric/context.py`):** Resolves `checkpoint`, `actions`, `rest_field`, `stage2`, `gnm_model`, `subject`, `rest_mesh`, `landmarks`, `openxr_map`, `vertex_groups_dir`, `gsplat_cuda_dir`, and all calibration `.npz` archives strictly outside Git, verifying SHA-256 data digests when `verify_data_hashes = true`.
2. **Transport & Presentation (`volumetric/material.py`):** Full 3×3 covariance polar transport + 24-NN ridge-affine `Footprint` integration (with optional leverage conditioning), luminance-neutral static `PART_HAIR` SH3 overrides, and bust pedestal fade (`portrait(mode=1..3)`).
3. **Articulated Subsystem Stack (`response.py`, `optics.py`, `eyelids.py`, `oral.py`, `skin_neck.py`, `hooks.py`):**
   - `Response -> Refined -> Articulate(Frontalis + Reflection) -> Dental + Aperture`.
   - Ocular refraction & factored directional reflection: `Lens`, `Oculus`, `Window`, `Pigment`, `Incident` (`angular_integral`), `Scatter`, `PupilLight`, `Sky`, `Prism`, `Stroma`, `RestLight`.
   - Eyelid mechanics: `LidField`, `Rim`, multi-sheet `Tension` (`Sheets -> Envelope -> Fold -> Independent -> Span -> Flow -> Local -> Tension`), `Fringe -> Pin`, `Arch -> Strand`, `Lamina`.
   - Oral interior & enamel: `Cavity`, `EnamelFinish -> ColorFinish -> ContactFinish -> OpticFinish -> IrradianceFinish -> VermilionFinish -> OcclusalFinish -> SublingualFinish`.
   - Skin, brow, jaw & neck: `Surface`, `Strain`, `Limit`, `Mentalis`, `Jowl`, `Cervical`, unified `Collar` (`bind_body('unified')`), `Recovery`, `Cast`, `install_auricle`.
   - Calibrated stage hooks: `MidPressure`, `PressureTransport`, `bind_lip_pressure`, `Arc`, `Fibers`, `Brow`/`Elevation`, `Canthus`, `Cranial`, `BrowGlint`.
4. **In-Process NVRTC + CUDA Graph Buffer Reuse (`volumetric/accel/`):**
   - Compiles `material.cu` (`orient_field`, `skin`, `parent_delta`, `face_properties`) directly into PyTorch's active CUDA context via NVRTC with `--std=c++17 --fmad=true`.
   - `Audit`/`Reuse` TorchDispatch liveness pass converts dead functional `index_copy` allocations inside the captured CUDA Graph into in-place updates while enforcing bit-exact equality against eager execution.
5. **Executable Parity & Unmasked Band Audit (`volumetric/parity.py`):**
   - Compares intermediate tensors (`V`, `x`, `cov`, `o`, `c`, directional reflection packet) and rendered pixels (`float_mae`, `float_max`, `u8_mae`, `u8_max`, `pixels_gt1`, `pixels_gt5`).
   - Audits unmasked displacement across the union of rest and posed nonzero-transmittance Gaussians across **all** `part_id`s in `y ∈ [-61, -36] mm`, explicitly reporting total Gaussian count, `PART_HAIR` count, and visible splat count in the anatomical band so missing hair/fringe geometry can never pass.

## 6. Project Manifest (`gaussian_head.json`)

Supported format IDs: `gaussian-head.project/1` (canonical) and `workbench.gaussian-head-actor/1` (compatible). All relative paths fail closed on traversal outside the project root and validate optional SHA-256 checkpoint digests.

### Native Mode

```json
{
  "format": "gaussian-head.project/1",
  "name": "Head Study 01",
  "mode": "native",
  "rig": {
    "family": "google-gnm-v4",
    "gnm_model": null,
    "forehead_cutoff_y_mm": -36.0,
    "forehead_band_mm": 17.0,
    "cranial_cutoff_z_mm": -12.0,
    "cranial_band_mm": 26.0,
    "dental_rigid_kabsch": true,
    "corneal_refraction": true,
    "two_sphere_lid_collision": true,
    "sticky_lips_grid": "5x19"
  },
  "checkpoints": {
    "response": { "path": "checkpoints/response.pt" }
  },
  "default_checkpoint": "response",
  "controls": "controls/actions.npz",
  "verify": {
    "camera_yaws_deg": [0.0, -30.0, 30.0],
    "uncropped_full_head": true,
    "all_splat_anatomical_band": true,
    "max_cranial_blink_px": 0.25,
    "max_cranial_blink_mm": 0.1,
    "max_dental_nonrigid_mm": 0.05,
    "diff_gain": 6.0
  }
}
```

### External-Stage Adapter Mode

Existing private volumetric 3DGS research bundles can register `mode: "external-stage"` locally so `gaussian-head-actor inspect`, `gaussian-head-actor verify`, and `gaussian-head-actor studio` invoke them (including optional GPU lease wrappers and custom checkpoint arguments) without storing any private code or assets in this repository.
