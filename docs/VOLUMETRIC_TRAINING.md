# Training a volumetric head from registered captures

Use a private working directory outside the source tree. Install the package with the
CUDA extras and a compatible CUDA build of PyTorch and gsplat for fitting. The
`inspect` command runs on CPU. Keep the calibrated actor, captures, training reports,
checkpoints and any derived renders outside the repository.

## Register fitted performances

Use `python -m gaussian_head.volumetric.train register` to refine a calibrated 383-D driver. This stage takes five dynamic takes and four held view sets. Its output is a new `tracks.npz` containing expressions, gaze and cameras. The intermediate passes also store projected feature tracks. To evaluate the result, set `driver` in a **copy** of the capture descriptor to the new archive path.

~~~sh
gaussian-head-actor fit project --capture take5 --subject-basis neutral.npz
python -m gaussian_head.volumetric.train register actor.json capture.json --render-driver mobile/driver.npz --flow mobile-residual.npy --prediction 5 take5/gnm_v4_fits.npz --out registered
~~~

The first line uses [GNM Prediction](DATASET_AND_TRAINING.md) with a calibrated subject and cameras. The second line starts optimization for take 5 with its deployed `expr` and `gaze_deg`. Specify `--prediction` once per replacement take using one-based numbering. Omit it to start from the input driver. Check subject, lens, camera coordinates, frame order and take boundaries before swapping seeds. A matching frame count alone cannot establish alignment.

The descriptor must supply the aligned GLR, eye, lip and iris observations and temporal flow described below. `--flow` is an additional floating-point array of shape `[N,180,180,C]` for the dynamic and held observations in driver order. The first three channels are horizontal and vertical pixel displacements from the **input driver render** toward the captured image, and confidence in [0,1]. Keep this flow paired with the driver that generated it. Changing a seed preserves the original flow reference. This step masks the rendered-to-capture residual on regression frames. Landmark observations remain available for tracking.

### Calibrating a registered actor

The capture driver holds the fitted seed tracks. When flow comes from a different reference render, specify that render's own driver with `--render-driver`. Keep it paired with its residual flow for both passes. Make sure each take's GLR array uses the same landmarks and correspondence order as the fit.

The calibrated path expects a neutral lead-in of five frames per take, aligned subject expressions in `aligned_npz` and subject pose vectors in the held fits. It removes static offsets from the first 350 fitted coefficients and blends their changes with the subject track. Tongue and eye channels have their own handling. It then runs two 360-step passes. One uses render correspondence where eligible, the other uses tracking measurements alone. The final temporal calibration estimates expression, gaze and camera corrections from eligible frames separately per take. The original timing of the measured motion remains in the reference pass.

`--preliminary` runs the earlier single 280-step pass for diagnosis. The raw fitted pose can be far outside a finished actor's trained expression range even with good landmark reprojection. Evaluate the calibrated output against footage before selecting a new driver. A legacy actor may also use later actor-specific corrections.

## Continue a complete actor

```sh
python -m gaussian_head.volumetric.train inspect capture.json
python -m gaussian_head.volumetric.train fit actor.json capture.json --out candidate
```

`actor.json` is the same external `AssetContext` used for playback. It needs the
deployed checkpoint, its matching rest field, attached parent, subject, GNM model,
vertex groups, landmarks and all calibrations used by the checkpoint.
A cervical actor also requires the tracked torso array in `capture.json`.

The default fit takes one shuffled pass over every training image. RGB, local
contrast, edges and high-frequency residuals supervise a live 720 × 720 Gaussian
render. Dynamic clips also supply confidence-weighted residuals transported by
forward flow inside contiguous windows of up to five frames. Each window ends
before a split boundary or take change. Still views have no temporal neighbours.

The full field renders through the live rig, including its integrated directional
eye lighting and unified collar. Eager evaluation allows differentiation.
Only `finish.shading` and `finish.lobes` change, with elementwise changes bounded
to ±0.15 in parameter space. Geometry, opacity, hair, eyelid motion, dental motion,
calibrated optical branches and all remaining checkpoint weights stay fixed.
This is a surface appearance experiment. Motion and geometry defects need separate work.

The output directory must be new or empty. The result is `candidate/response.pt`.
`fit.json` records the source and output digests, sample order, number of temporal
pairs and largest parameter changes. To evaluate, load the new checkpoint against
the original assets and controls. Keep the original actor available for A/B playback.
A hash-verified deployable bundle needs to be packaged again if a candidate is accepted.
Optional `--steps`, `--seed` and `--rate` change the schedule. Extending the step
count beyond one pass reshuffles training windows.

## Fit a new motion response

An initial four-region response can be learned directly from an existing dense
rest field. Both stages below ignore the configured deployed response weights.
The first starts with fresh parameters. The second transfers them to the
Refined model on the same topology and adds rigid dental arches and motion
continuity. The default schedules are 4,600 and 7,200 optimizer steps.

```sh
python -m gaussian_head.volumetric.train response actor.json capture.json --out initial
python -m gaussian_head.volumetric.train refine actor.json capture.json --parent initial/response.pt --out refined
```

These are intermediate models. Inspect them with `restore_volumetric_model`
and the registered pose, gaze and camera. They do not include the later optics,
dental detail, surface or controller calibrations of a deployed actor.

## Build the rest field and grow density

For an earlier starting point, supply an attached stage-two checkpoint and
the original free-space archive in `actor.json` under `stage2` and `rest_mesh`.
The archive needs `rest` plus the ordered `x, q, s, o, c, H` field arrays.
Its `count` is the first index of the measured hair tail. Its order and population
must match the attached parent. Canonical extraction uses
`load_base_state(ctx, training=True)` to retain local frames, scale limits,
opacity and full SH coefficients. This option is also required when calling
`seed_canonical`, `train_canonical_rest` or `recombine_mobile_rest` directly.

```sh
python -m gaussian_head.volumetric.train rest actor.json capture.json --out neutral
python -m gaussian_head.volumetric.train response actor.json capture.json --rest neutral/mobile/rest.pt --rest-tag mobile --out mobile-fit
python -m gaussian_head.volumetric.train density actor.json capture.json --rest neutral/mobile/rest.pt --parent mobile-fit/response.pt --out grown
python -m gaussian_head.volumetric.train refine actor.json capture.json --rest neutral/mobile/rest.pt --parent mobile-fit/response.pt --dense-dir grown --out dense-fit
```

1. `rest` fits the canonical field on neutral training views, uses compositing
   gradients to subdivide visible detail, then restores the moving regions of
   the parent. Both passes default to nine epochs. Adjust with `--epochs` and
   `--detail-epochs`.
2. `response` fits dynamic geometry, appearance and contact on the mobile field.
3. `density` measures visible residuals on registered poses and neutral views.
   It splits eligible Gaussians along one or two principal axes. `--skip`
   sets the sampling stride within dynamic takes and held views, with twice
   that stride for the neutral orbit. Use the default of one for a full run.
4. `refine` loads the parent against its original rest field. The dense directory
   supplies the new `rest.pt`, a child-to-source `origin.pt` and `fit.json`
   containing the source and destination digests. The output checkpoint in
   `dense-fit` must be paired with **grown/rest.pt**. The final Gaussian count
   depends on the measured coverage and source topology.

## Registered capture manifest

Paths are absolute or relative to `asset_root`, which defaults to the JSON
directory. This example uses the standard five dynamic clips, four independent
held-view sets and a neutral orbit. Each held matte needs its corresponding fit.

```json
{
  "asset_root": "registered",
  "training_frames": "rgb.npy",
  "scene_npz": "neutral.npz",
  "aligned_npz": "aligned.npz",
  "features_npz": "features.npz",
  "glr_landmarks_npz": "landmarks.npz",
  "measure_dir": "measure",
  "tracks_dir": "tracks",
  "motion_dir": "motion",
  "held_mattes": ["h1.npy", "h2.npy", "h3.npy", "h4.npy"],
  "held_fits": ["h1.npz", "h2.npz", "h3.npz", "h4.npz"],
  "driver": "tracks/registered/poses.npz",
  "torso": "torso.npy"
}
```

These stage commands take calibrated observations. The [raw video
builder](RAW_VIDEO.md) generates the observations, geometry and training
parents directly from the prescribed footage. The repository contains no
actor data.

| Input | Layout |
| --- | --- |
| RGB | Memory-mapped uint8 `(D + O, 720, 720, 3)` in RGB order. Dynamic frames first, then neutral orbit. Each held set has its own uint8 RGB array. |
| Cameras | Orbit `W` and `K` arrays in `scene_npz`. Dynamic `W` in `aligned_npz`. Each held fit stores `W` indexed by the held measurement rows. |
| Driver | Row order is dynamic then selected held observations. For N such rows, `e[N,383]`, `g[N,2]`, `W[N,4,4]`, `K[N,3,3]`. The optional separate torso file is a finite `[N,6]` NumPy array. Orbit pose and gaze are neutral. |
| Features | `features_npz` contains dynamic image-space `xy`. The landmark archive contains `landmark_indices`, `dyn_xy`, `dyn_sig`, and matching `stereo1_xy`, `stereo1_sig` through the last held set. |
| Measurements | `measure_dir/observations.npz` and `held1.npz` through the last held set contain `camera`, `K`, boolean `check`, `eye_xy`, `eye_closed`, `eye_gap`, `eye_span`, `eye_conf`, `iris_xy`, `iris_conf`, `glint_xy`, `glint_conf`, `lip_xy`, `lip_gap`, `lip_conf`, `lip_closed`. Held sets also need `index` and `hints`. |
| Motion | `motion_dir/timing.npy` contains consecutive forward flows in full-resolution pixel units and confidence on a 180 × 180 grid starting at pixel (2, 2) with spacing four. |

The default split is defined in `train/data.py`. Dynamic exclusions are
clip-local half-open intervals. Held sets exclude positions 3, 11, 19 and so
on within their selected observations. Neutral exclusions are orbit-local.
The training order in reports enumerates dynamic frames, held frames, then
the orbit. Optional `split` fields are `segments`, `blocks`, `neutral_count`
and `neutral_check`. The response, density and refine schedules assume five
takes, four held sets, the original anatomical take order and 383-D tracks.

## Further training and validation

The Python API exposes experimental stage-specific objectives for
`train_articulate` (forehead `valid` and `gain` archive), `train_dental`,
`train_ocular_cornea`, `train_surface_skin`, `train_strain`, `train_jowl`
and `train_cervical`. Use intermediate parents in that order.
The full optics stage needs calibrated `ocular_pigment` (ordered `ids` and
`measured`), `ocular_beam` (`coeff`), `ocular_beam_trust` (`factor`) and
`ocular_irradiance` (scleral network state, `index`, `confidence`) along
with the other optics dependencies. `mentalis_surface` is mounted for jaw
training when available. Pass `torso=cap.torso` to `train_cervical` or provide
its calibrated torso and shoulder archives. The standalone
`calibrate_actor_controls` utility supplies the initial control vectors.
`gaussian_head.raw.controls` adds the actor's learned brow, eyelid,
cheek, jaw and lip interactions. Use the resulting archives only with the
matching trained checkpoint.

Keep trained stages and calibration archives paired with their own topology.
Review complete synchronized uncropped clips and fixed-camera rest, intermediate
and peak poses from multiple angles. Check blink travel, hairline, temple,
gaze, lip seal, teeth, jaw, neck and silhouette against the capture and prior
render. Include pixel differences and displacement across **all** splats in
anatomical regions, independent of labels and rigid masks. If the seed model
or its calibration already saw the withheld frames, those frames measure
regression only. A lower training loss does not establish better motion or
visual fidelity.
