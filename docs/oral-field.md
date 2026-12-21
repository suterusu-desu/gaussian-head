# Optional oral field

For a completed full-head build with separate smile and open-vowel holds, the [measured oral field](measured-oral.md) keeps the actor's existing jaw controls and fits the material on CPU.

An oral fit adds measured crown surfaces, aperture-dependent light, local gingival colour and a jaw correction to an existing volumetric actor. The surfaces use the actor's original rigid Gaussian slots. Upper crowns stay in the head frame and lower crowns follow the measured jaw transform. The runtime uses current anatomy and keeps no image, frame index or camera lookup.

## Inputs

Use a trained actor with its independent controls, existing enamel finish, checkpoint, subject and registered rest mesh. Start with an actor that has no `oral_field` entry. The capture JSON must point to the 383-channel GNM registration before playback refinement. The raw footage manifest must correspond to the same capture, including the explicit frame numbers for dynamic clips and held poses.

The solver needs an exposed arch from several angles, a repeated held expression and enough other open-mouth poses to constrain the jaw. It checks the nonreserved split before fitting. The neutral orbit clips contribute to the upstream reconstruction. Only registered raw RGB enters the oral loss. A matte can lower confidence near the silhouette. Portrait views keep their original pixel grid.

When a capture has a source registry, the solver checks all raw clip hashes in acquisition order. If the main held pose hides the lower teeth, the solver measures other repeated apertures. It estimates one rigid offset per aperture from the lower edge across all supporting cameras. It rejects weak parallax, ambiguous overlapping rows and unsupported central incisors. Only the calibration uses this offset. Inspect `anatomy.log` and `work/projected_charts.npz` for measured support and the selected registration.

Install the project's raw and CUDA extras in the rendering environment. The volumetric loader imports gsplat even for the CPU fit. A local g++ compatible C++17 compiler builds the packaged optical reference into the fit directory. Set `CXX` to the compiler path if necessary. The live actor uses the torch runtime without the compiler or the raw video dependencies.

## Fit

Choose a fresh private output directory outside the repository. This PowerShell example uses explicit inputs, the optional held study and a separate evaluation pass.

```powershell
$env:CUDA_VISIBLE_DEVICES = '-1'
$env:OMP_NUM_THREADS = '2'
$env:OPENBLAS_NUM_THREADS = '2'
python -B -m gaussian_head.volumetric.oral_field `
    --actor D:\work\final\actor.json `
    --capture D:\work\capture.json `
    --footage D:\work\raw.json `
    --out D:\work\oral-fit `
    --sweeps D:\work\sweeps `
    --evaluate
```

Omit `--sweeps` to use the original capture alone. Omit `--evaluate` to skip evaluation. The default `--views 192` limits the diverse training observations. The evaluator uses all reserved rows. Each stage runs in an isolated CPU process. Allow several GB of memory and space for private ray caches. Keep the source files, measurements, checkpoint, calibration dependencies and solver code unchanged throughout the run.

The optional study reads the declared `laugh` entry in `sweeps/inputs.json` and its `laugh/registration.npz`. It verifies video and rest mesh SHA-256 values and the subject hash when available. The registration needs ordered raw frame indices `f`, native pixel-edge world-to-camera matrices `W[N,4,4]`, intrinsics `K[N,3,3]`, angles `yaw[N]` in degrees, landmarks `xy[N,478,2]`, complementary boolean `train` and `hold` masks and scalar hexadecimal `source_sha256` and `rest_sha256`. Only the permitted training views contribute to the measured arch contours and aperture constraint. The original capture supplies all colour.

## Use the fit

Use a result only after `run.json` reports `complete`. It contains input hashes, commands, exit codes, elapsed times and output hashes. `tissue.npz` contains the complete field. `field.npz`, `projected.npz` and `exposure.npz` are intermediate ablations. Choose one package per actor.

Add the following key inside the existing `calibration` object of a new actor manifest. Preserve its other entries and keep paths relative to the manifest's asset root or absolute.

```json
{
  "oral_field": "D:/work/oral-fit/tissue.npz"
}
```

Build a fresh bundle from the updated source manifest if distributing a hash-locked actor. The normal bundler includes explicit calibration files in its inventory.

```powershell
python -m gaussian_head.volumetric.bundle D:\work\final\actor-with-oral.json --out D:\work\bundle-with-oral
```

`VolumetricStage` installs the field before live acceleration and graph capture. An omitted key keeps the previous behaviour. The material hook outputs the same native position, covariance, opacity and RGB tensor shapes. The jaw correction affects independent controls. Direct registered expressions retain their original GNM vectors. For an isolated comparison on an unconfigured stage constructed with `graph=False`, call `gaussian_head.volumetric.oral_field.install(stage, path, jaw=False)` for material only or pass `material=False` for jaw only. Install once before capturing the stage.

## Review

With `--evaluate`, read `comparison/paired.csv`, `comparison/report.json` and the per-take best, median and worst examples. The CPU evaluator approximates small metric shifts with a fixed projection Jacobian. Its pixel and edge measurements are conditional on the registered poses. Lower optical contribution measures attribution to the rigid lower arch. `study.json` reports triangulation error for the optional study. That error measures the contours before rendering.

Review full-head renders under multiple cameras, including partial contact, wide jaw reversals, closed mouth, brow and cheek coactivation and independent tongue or pucker poses. Compare the positions of all Gaussians in anatomical bands across the face, including outside the mouth. Inspect native graph output, timing and visual stability separately. A changed rest field, carrier ordering, jaw model, matte or registration requires a new fit.
