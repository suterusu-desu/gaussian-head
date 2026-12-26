# Optional performance controls

The expression fit changes how **Live** jaw, smile, frown and blink commands drive a particular head. The chin and throat controls add four independent displacements. [Source-driven replay](#replay-missing-gaze-transitions) can recover blinks between registered fixations in the gaze study. These options leave the source videos, training split and saved performances unchanged.

Start from a completed [full-head reconstruction](FULL_HEAD.md#optional-multiview-skin-calibration). The commands use the [render environment](WALKTHROUGH.md#2-set-up-the-two-python-environments), `$run` for the run directory and `$gh` for the CLI. Use a new output directory for each pass, keep the original files in place and pass the latest `actor.json` to the next step. Finish these steps before packaging.

## Drive a head from another performer's GNM fit

Use this path when you have all 383 GNM v4 coefficients and measured eye openings. Several coefficient combinations can give almost the same mesh. The head's learned color and displacement responses can still differ across those combinations. A slider approximation can also lose a simultaneous wink, cheek lift and jaw twist.

Fit one map on the registered destination run. It uses the core training split and the admitted training rows from each study. It needs the original run's actor, registration, closure track, landmarks and subject basis. Keep the map private with that head.

```python
from pathlib import Path
from gaussian_head.volumetric.direct import DirectDrive

root = Path("my-run")
adapter = DirectDrive.fit(root)
adapter.save(root / "direct.npz")
```

For a live stage, load the adapter once. Supply the performer's absolute fit and resting coefficients in the same coordinate convention. Omit `rest` if the fit is already relative to rest. The measured opening ratios are **subject right, subject left**, normalized to zero at closure and one at rest. Supply gaze separately. Use the destination subject's cameras.

```python
adapter = DirectDrive.load(root / "direct.npz", stage.ctx)
rgb = stage.render_direct(adapter, expression, opening, gaze, W, K, rest=source_rest)
```

For an intermediate refine checkpoint, calculate `poses = adapter.map(expressions, openings, rest=source_rest)` and feed those poses directly to the field with their corresponding gaze and camera rows. Filter invalid source frames first and keep cuts explicit. Do not map twice. Leave native capture replay, OpenXR and sliders on their original paths.

The adapter uses the subject's measured blink direction near closure and a weighted least-squares projection toward familiar coefficients. The 2.8 mm overlap is an empirical GNM target for this training convention. Check it on each new subject. It is applied in coefficient space before learned deformation. Confirm closure on held squeezes, independent winks and releases from the front and both sides. Verify open-eye shape, lip travel, chin shading and the full hairline in motion before changing the rig.

## Fit the live expression controls

Run this on CPU after fitting multiview skin support. The actor and `capture.json` must come from the same run. The fitter checks that the stored laugh matches the training observations.

```powershell
$registered = "$run\capture.json"
$variant = "$run\skin-calibrated"
$motion = "$run\motion"
& $py -m gaussian_head.raw.signed_motion "$variant\actor.json" $registered --out $motion --grin --release --blink --cheek
if ($LASTEXITCODE) { throw "Motion calibration failed" }
& $gh volumetric-studio "$motion\actor.json" --tracks $registered --whole-head
```

To isolate an effect, select only the desired switches and start again from `$variant`. Keep `actor.json`, `actions.npz` and `fit.json` together. The report lists source hashes and the selected training frames. Inspect the source frames for tracking failures.

| Switch | What the fitter does | What to review in Live |
| --- | --- | --- |
| `--grin` | Fits the interaction between smile and jaw opening using the measured laugh. It extends the jaw along the subject's own opening direction and constrains the gap between the wet lip margins. | Hold a broad smile, open through a natural laugh to full jaw, hold and reverse. Check the incisors and chin from the side. |
| `--release` | Eases a negative smile through zero and fades the manual frown as the jaw opens. Independent OpenXR lip depressors remain available. | Sweep through zero at several jaw openings. Check a unilateral frown separately. |
| `--blink` | Interpolates the learned lid response along each eye's calibrated stroke, blending back to the existing near-contact response between 52% and 72% closure. | Check fast release, slow closure, high gaze and an asymmetric wink during a smile. An incorrect full seal or missing tracked blink needs separate work. |
| `--cheek` | Uses a moving, open-eyed grin between a quiet held smile and a laugh to fit cheek curl, smile folds and lower-lid pressure. It constrains lip, dental and upper-face motion. | Compare quiet and active smiles, including both three-quarter views. Watch the lower lids and shadows under the eyes. |

The grin and cheek fits each reject a wet-lip gap change over 0.5 mm on their own sampled poses. Check `peak_aperture_change_mm` in each selected section of `fit.json`. The cheek fit also records `opening_mm` for the held smile, moving grin and laugh. It needs the original aligned eight-pose canthus bank, regular jaw and smile knots, and at least two eligible near-frontal training views. The blink option requires independent lid controls and a valid stroke without a previous blink correction. If these prerequisites fail, inspect the source run or omit the affected option.

Run the expression fit before `joint_effort`, which binds the entire action file. Fit it before a legacy version 1 `oral_field` correction if changing a jaw table or companion that correction binds. Version 2 measured oral material is independent of the jaw table. Continue with [teeth, inner cheek and lower chin](FULL_HEAD.md#teeth-and-inner-cheek) using the new actor.

## Drive the chin and throat

A wide vowel and a smile can reach the same jaw angle with different chin retraction. The extra controls move the local Gaussian centers and covariances with the underlying tissue. Moving the chin back compresses the adjacent throat. Moving it forward releases that pressure. Independent lower-neck travel can add a second movement. The controls leave appearance parameters, head pose and torso pose alone.

Finish the [lower chin fit](FULL_HEAD.md#lower-chin) first. If matched performance views show the original rig already lifting the chin and the contour fit shortening it twice, test the optional strain fit before adding the travel controls.

```powershell
$inputActor = "$run\chin\actor.json"
$doubleLift = $false  # Change only after checking matched views.
if ($doubleLift) {
    & $py -m gaussian_head.raw.mandible.strain $inputActor --capture $registered --out "$run\chin-strain"
    if ($LASTEXITCODE) { throw "Chin strain fit failed" }
    $inputActor = "$run\chin-strain\actor.json"
}
```

Set `$inputActor` to the latest actor after any further passes. Install the controls on CPU once the checkpoint, rest field and mandible calibration are final. Changing any of these files requires a fresh installation. The small `sagittal.npz` records their hashes.

```powershell
$travel = "$run\sagittal"
& $py -m gaussian_head.raw.sagittal install $inputActor --out $travel
if ($LASTEXITCODE) { throw "Chin and throat setup failed" }
& $gh volumetric-studio "$travel\actor.json" --tracks $registered --whole-head
```

In **Live**, use **Chin and throat**. Values are millimetres in the neutral head frame. Positive values move down or toward the back of the head. Zero preserves the original performance, including at full jaw. For a first check hold the jaw open, add 3 mm of chin retraction and return to zero in profile.

| Studio | Python command | Range in mm |
| --- | --- | --- |
| Chin down | `chin_down_mm` | −4 to 5 |
| Chin back | `chin_back_mm` | −6 to 9 |
| Throat down | `neck_down_mm` | −5 to 9 |
| Throat back | `neck_back_mm` | −6 to 11 |

`VolumetricStage.draw` and `picture` forward these commands. Omitted channels default to zero. Out-of-range and nonfinite inputs are rejected. The stage clears the previous travel packet on every frame without an input.

```python
from gaussian_head.volumetric.stage import VolumetricStage

stage = VolumetricStage(actor_path)  # The actor.json written by install.
rgb = stage.picture(dict(jaw=0.7, yaw=65, chin_back_mm=3.0), n=1152)
```

With OpenXR alone, start with the existing controller. Jaw thrust, drop and chin raising already contribute to the pose. The four displacements describe motion left over after that pose. Supply them only when authored or measured. For example, `stage.draw(dict(weights, chin_back_mm=3.0), xr=True)` accepts a dictionary of OpenXR weights. The lower-level `stage.prepare` returns only `e, g, W, K`. When calling `stage.render` or `stage.field` directly, pass the displacement packet separately using `sagittal=stage.net.sagittal.controls(q)`.

### Extract a performance from registered landmarks

This offline CPU solver consumes one continuous, already registered shot. A stable side view with visible chin, a neutral hold and a jaw reversal is useful. The solver estimates extra chin travel after accounting for the rig and the fitted mandibular surface. It suppresses retraction when the camera cannot resolve depth. A frontal recording alone often has very little evidence for this channel.

Prepare two NPZ files with the same `N` frames in the same order. Use one sensor grid for landmarks, uncertainty and intrinsics. Remove any render padding from the principal point. The solver expects GNM vertices and camera translations in millimetres and uses the projection `f * (x, y) / z + principal_point - 0.5` in camera coordinates.

| File | Arrays |
| --- | --- |
| `glr.npz` | `lm` with 729 distinct GNM v4 vertex indices, `xy` of shape `(N,729,2)` in pixels, `sigma` of shape `(N,729)` in pixels, scalar `preset="vit_large"` and integer scalar `refinement_steps=1`. |
| `poses.npz` | `e` with the first 383 GNM coefficients of each actual driven pose, `W` of shape `(N,4,4)` from head to camera, `K` of shape `(N,3,3)` for an unskewed pinhole camera and boolean `neutral` of shape `(N,)` marking at least three verified neutral frames. Extra columns of `e` are ignored. |
| Optional in `poses.npz` | `neck_tracking` of shape `(N,2)` with independently tracked down and back displacements of the lower neck relative to the skull, in mm from neutral. Omit it for chin motion and contact alone. |

For a dynamic take already registered by the raw pipeline, the following maps a contiguous row range from `capture/glr729_landmarks.npz`. These rows share the reconstruction's 720-pixel registration grid. Select one take, verify the neutral frames and provide matching poses and cameras. Do not join separate shots or smooth across gaps.

```python
from pathlib import Path
import numpy as np

def write_shot(archive, out, rows, e, W, K, neutral):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with np.load(archive, allow_pickle=False) as a:
        np.savez(out / "glr.npz", lm=a["landmark_indices"],
                 xy=a["dyn_xy"][rows], sigma=a["dyn_sig"][rows],
                 preset=a["preset"], refinement_steps=a["refinement_steps"])
    np.savez(out / "poses.npz", e=e, W=W, K=K, neutral=neutral)
```

Set `$shot` to that directory. Replace the sample sensor dimensions with your own. `--smoothing` is a Gaussian standard deviation in samples and defaults to zero. The example uses 1.35 samples on a continuous 24 Hz performance.

```powershell
$shot = "$run\side"
& $py -m gaussian_head.raw.sagittal extract "$travel\actor.json" --glr "$shot\glr.npz" --poses "$shot\poses.npz" --size 720 720 --smoothing 1.35 --out "$shot\drive.npz"
if ($LASTEXITCODE) { throw "Travel extraction failed" }
```

The output records the actor and input hashes, unbounded chin estimate, fitted surface contribution, channel order and clipping flags. Check `clipped` for saturation, especially during wide opening. Re-extract if the actor, registration or underlying pose sequence changes. This command does not detect landmarks, solve cameras, track the lower neck or import a clip into Studio.

Replay the packet with the matching expression `e` and gaze `g` from the underlying performance. The output camera may change. Supply `torso=` separately if the original performance has a torso track.

```python
from gaussian_head.volumetric.sagittal import CHANNELS

with np.load(drive_path, allow_pickle=False) as trace:
    assert tuple(trace["channels"]) == CHANNELS
    print("Clipped frames per channel", trace["clipped"].sum(axis=0))
    travel = trace["sagittal"]

rgb = stage.render(e[i], g[i], W[i], K[i], n=720, sagittal=travel[i])
```

### Verify the result

Use **Live** to compare the expression controls. Registered playback supplies its own GNM poses and bypasses manual jaw and smile synthesis. Keep driven replay separate from the official validation driver. A performance extracted from a shot tests how the head reproduces that motion. It cannot establish how well a controller would have predicted the motion without observations.

```powershell
& $gh volumetric-verify "$travel\actor.json" --resolution 1152 --out "$run\travel-audit"
if ($LASTEXITCODE) { throw "Full-head motion audit failed" }
```

For motion-only testing substitute the actor under `$motion`. Review the complete original and candidate at speed on the same clock and lens. Keep the crown, ears, hair, chin and collar visible. Compare fixed-camera rest, midpoint, peak and return with full-frame difference maps. Verify pure-blink travel below 0.01 pixel for all visible splats in the anatomical fringe, regardless of material label. Confirm that a deliberate brow lift still moves the brow.

For chin travel, compare zero input, chin alone and chin plus measured neck motion. Include both profiles, an oblique view and the transition from a wide vowel into a held smile. Check that the throat moves without dragging the collar. In two independent 240-frame profile recordings of one head, mean chin outline distance to the registered source fell from 4.60 to 3.43 pixels and from 4.18 to 3.05 pixels with the driven controls. During one held smile the chin-to-throat bend got worse, from 2.80 to 4.29 pixels. These measurements include camera and landmark error. Check that transition on your subject before retaining the extra drive.

## Replay missing gaze transitions

A blink between two measured fixations can disappear from ordinary interpolated playback. Use this optional replay to see the same actor follow the recorded movement at 24 fps. **Keep validation on the original registered driver.** The replay uses the recorded performance to estimate motion and cannot measure how well Live would predict the same performance.

Use a completed full-head run with a **720 × 720, 240-frame fourth held study**, `measure_gaze_holds` enabled, a first and last fixation, and the final `capture.json` including torso tracking. The actor must have [independent blink response](#fit-the-live-expression-controls) enabled with `--blink`. [Measured eye appearance](measured-gaze.md) is a separate option. The first command uses the GNM Prediction environment. The second uses the render environment on CPU. Only the last command needs CUDA.

```powershell
$actor = "$motion\actor.json"  # Or the later calibrated actor from this run
$obs = "$run\gaze-observations.npz"
$drive = "$run\gaze-replay.npz"
& $pred -m gaussian_head.raw.gaze_replay observe "$run\raw.json" --out $obs
if ($LASTEXITCODE) { throw "Gaze observation failed" }
& $py -m gaussian_head.raw.gaze_replay fit $actor --capture "$run\capture.json" --observations $obs --out $drive
if ($LASTEXITCODE) { throw "Gaze replay fit failed" }
& $py -m gaussian_head.raw.gaze_replay render $actor --drive $drive --compare --out "$run\gaze-comparison.mp4"
if ($LASTEXITCODE) { throw "Gaze replay render failed" }
```

`observe` reuses all 81 existing GLR observations and measures the other 159 frames with ViT-Large and one refinement. It verifies the original video against the run's full-head source record. Reuse this archive for a new fit from the same registration. `fit` matches each eyelid to the observed margins, estimates gaze timing from visible ocular landmarks and fits head motion with fixed endpoints. When the pupil is hidden, its path follows a monotone arc between observations. A hidden gaze reversal cannot be recovered this way.

`render` needs only the actor assets and motion sidecar. With `--compare`, the left panel uses the ordinary registered clock. The right panel changes only the interiors of transitions that skipped one or more fixation samples. Ordinary interpolations, direct samples and reserved observations remain identical. Both panels keep the original lens and add 40 pixels on every edge. Increase `--padding` if the head reaches a border. Omit `--compare` for the driven head alone. Each output must use a new path.

Watch the whole shot against the original gaze study. Check the head's speed on entry and return, both lid seams, white flashes and reopening at the actual gaze angle. On one subject, 58 frames changed across five transitions. Mean error of the two upper and two lower visible lid margins fell in every transition, from 1.36–3.12 to 0.85–1.50 pixels. One interval still showed higher frame-to-frame margin error and one eye reopened late after the final closure. Treat these as subject-specific observations.
