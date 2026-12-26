# Measured gaze on a full-head actor

Use this optional CPU calibration when a steep diagonal look loses part of the iris, shows a bright layer under the lid or drops a catchlight during the turn. It needs the registered primary takes and a separate, complete gaze recording of the same subject. Keep both outside Git.

## Prepare one independent recording

Use a fixed frontal camera and the same focal length, identity, exposure and broad studio source as the original frontal take. Record the entire head, all loose hair and the base of the neck on the light background. Leave visible margins at all four edges for the full recording. The admission test assumes dark hair and a neutral, light studio. Review every exposure for clipping and unstable identity.

Start looking straight ahead, with a neutral expression. Hold, then look up and to one side while keeping the head still. Hold that gaze without closing the lids or raising the brow. Continue the hold, look up toward the opposite side, blink, and return to neutral. Keep enough still time on each side of the reversal to assess the eye through motion. Avoid reusing a frame extracted from an earlier compressed video.

**Set the split before calibration.** On a 24 fps clip with the first 2.5 seconds reserved for fitting, set `--train-end 60`. Only frames 0 through 59 can enter the fit. The open-eyed hold needs at least six qualified frames and the neutral start needs at least six. Leave the rest of the first hold, the reversal, and the entire other direction for evaluation. Pick a split suited to your own timing.

## Fit a separate actor

Start with the [full-head motion pass](FULL_HEAD.md#motion) and its `--blink` option. You can use a later variant from the same run that retained those controls. Use the unpackaged actor before adding another `calibration.ocular`. Keep the input actor and its entire build tree in place. The [other ocular workflow](ocular.md) produces a separate calibration for the same slot.

The [render environment](WALKTHROUGH.md#2-set-up-the-two-python-environments) needs the raw dependencies, gsplat and a local C++17 compiler accepting GCC flags. The CPU optical integrator uses `g++` by default. Set `CXX` to the full path of a compatible compiler if necessary. Choose a new private output directory each time.

```powershell
$work = "D:\head-work"
$run = "$work\run-01"
$py = "$work\render\Scripts\python.exe"
$gh = "$work\render\Scripts\gaussian-head-actor.exe"
$actor = "$run\motion\actor.json"
$capture = "$run\capture.json"
$recording = "$work\recordings\up-diagonal.mp4"
$model = "$work\face_landmarks_detector.tflite"
$out = "$run\measured-gaze"

& $py -m gaussian_head.volumetric.ocular.gaze `
    --actor $actor --capture $capture --recording $recording `
    --mesh-tflite $model --train-end 60 --chief-ray --output $out
if ($LASTEXITCODE) { throw "Gaze fit failed" }

$result = "$out\actor.json"
$receipt = Get-Content -Raw "$out\receipt.json" | ConvertFrom-Json
$receipt | Select-Object version, recording_frames, train_end_exclusive, camera_error_px, measured_glints, pigment_rays, fit_rays
$receipt.color_samples
```

The output actor references `ocular.npz` under `calibration.ocular`. Keep the files together. The actor can run without the additional video. `receipt.json` records the input hashes, admitted rows, calibration witnesses and the fitted archive hash. `cache` contains a local compiler output needed only during fitting.

- Version 3 uses the calibrated corneal radius and chamber depth to follow the apparent iris at oblique angles. It adjusts the diffuse material coordinates once the oblique projection error exceeds the measured transition width at the iris edge. The existing lens still carries the geometry. The highlight source follows the separate reflection model.
- Omit `--chief-ray` and choose a fresh output directory to compare version 2 with the original material coordinates. Both versions estimate a common response from the two eyes, transport the calibrated emitter, and adjust the moving lid support in the existing Gaussian field. The archive selects the corresponding runtime.
- `prefix_error` describes validation folds **inside the training interval**. A reduction cannot establish improved motion, contact, or generalization. All direct-training sample indices should precede `train_end_exclusive`. The independently numbered `primary_train` and `camera_references` refer to the registered primary sequence.

## Optional brow response for diagonal gaze

Use the version 3 result above if the brow lifts excessively or bright flecks appear in the ridge during the lateral hold. This second CPU pass requires the elevated brow controls from the full-head motion pass. Reuse the original recording, landmark model, camera references, and **the same exclusive training end**. The admitted prefix must contain one neutral hold and one elevated lateral direction. Reserve the return and opposite direction for review.

```powershell
$priorEyes = $result
$brow = "$run\measured-brow"
& $py -m gaussian_head.volumetric.ocular.brow `
    --actor $priorEyes --capture $capture --recording $recording `
    --mesh-tflite $model --train-end 60 --output $brow
if ($LASTEXITCODE) { throw "Brow fit failed" }

$result = "$brow\actor.json"
$report = Get-Content -Raw "$brow\receipt.json" | ConvertFrom-Json
$report | Select-Object train_end_exclusive, brow_fit_rays, brow_light_rays, brow_response_mm
$report.color_samples
```

The actor adds `calibration.measured_brow`, referencing `brow.npz`. The brow archive is bound to the exact `ocular.npz` from the preceding fit. Keep both. Repeat the brow fit after replacing the optics. Use `$priorEyes` to compare the same optics without this pass.

Each arch is measured at five stations using facial landmarks and forward and backward optical flow relative to the nasal bridge. The live field transports skin Gaussians and their covariance using that measured lift. A bounded material correction comes from the visible skin along the original camera rays. The response fades out near the central gaze and under strong independent muscle effort. The reverse direction uses the measured motion reflected across the face. Natural left-right asymmetry and fast blink timing still need visual review.

To isolate this pass, set `$actor = $priorEyes` in the verification below. Use a new witness directory for each comparison. Include the diagonal hold, reversal, a blink during release, an intentional brow lift, and a smile while looking up. In the held direction check brow contrast, any one-frame flashes at the ridge and the amount of eye white. For replay across gaps in the registered captures, see [missing gaze transitions](performance-controls.md#replay-missing-gaze-transitions).

## Verify both camera paths

Use the render environment on a CUDA machine. Test the same input actor and the candidate on identical pose and camera streams. Run each GPU command separately when sharing a device.

```powershell
& $gh volumetric-studio $actor --tracks $capture --whole-head
& $gh volumetric-studio $result --tracks $capture --whole-head
& $gh volumetric-verify $result --resolution 960 --out "$out\blink"

foreach ($pair in @(@($actor, "before"), @($result, "after"))) {
    $folder = "$out\witness-$($pair[1])"
    & $py -m gaussian_head.volumetric.witness render $pair[0] $capture $folder
    if ($LASTEXITCODE) { throw "Witness render failed" }
    & $py -m gaussian_head.volumetric.witness film $folder "$run\raw.json" "$folder.mp4"
    if ($LASTEXITCODE) { throw "Witness film failed" }
}
```

The witness renders include the original registered takes. Allow about 13 GiB per variant for the uncompressed buffers. Watch each complete movie at native speed. Check both eyes through the blink, the glint at the turn, upper-lid contact, the far corner of the iris, and hairline and collar stability. Separate estimated poses from measured exposures. The extra recording has its own clock and does not appear in the primary witness movie.

In **Live**, repeat the additional recording's entire motion, including the withheld direction, slow and fast closures, and the return. Repeat at fixed frontal and both three-quarter views. Compare against the held recording for glint travel, iris diameter, lid motion and visible sclera. A manual replay only approximates the recording's controls.

Inspect full-head rest, mid and peak frames and difference plates in `blink`. Check the complete forehead band across all visible splats for less than 0.01 pixel of pure-blink travel and verify that an intentional brow lift still moves. A static view, a tight crop, a part label or an aggregate color error can all miss visible defects. Keep the source actor available until motion and silhouette checks pass.
