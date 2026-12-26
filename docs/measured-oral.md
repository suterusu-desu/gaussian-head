# Measured oral field for full-head actors

This optional CPU fit keeps the upper teeth in the skull frame and the lower teeth in the jaw frame throughout opening and closure. The lips naturally hide the teeth. Measured wet tissue, light through the opening and support on the inner cheek triangles help with wide smiles in profile. The Gaussian count, live controls and trained checkpoint stay unchanged.

## Prepare the inputs

Use the rendering Python environment from a completed [full-head run](FULL_HEAD.md). It needs the raw dependencies and the volumetric loader. Keep the original videos, registered capture, dense survey and trained actor in place. Use an unpackaged actor with its original enamel and wet tissue calibration. If you fitted multiview skin or expression controls, you can start from that actor. Only one `oral_field` can be active.

The fit requires distinct held views of a smile exposing the upper teeth and an open vowel exposing the lower teeth. Each hold needs a stable expression across several cameras. The defaults select entries 2 and 3 in `held_raw`, counting from 1. Use `--upper-hold` and `--lower-hold` if you recorded them in another order. Moving takes must show both arches through changes of aperture.

## Fit and load

Set `$run` to the existing training directory. Use `capture.json` with the original 383-channel registration. Choose a fresh output folder outside the repository.

```powershell
$work = "D:\work"
$run = "$work\run-01"
$actor = "$run\final\actor.json"
$out = "$run\measured-oral"
$py = "$work\render\Scripts\python.exe"
$gh = "$work\render\Scripts\gaussian-head-actor.exe"
& $py -m gaussian_head.raw.measured_oral `
    --actor $actor --capture "$run\capture.json" `
    --footage "$run\raw.json" --dense "$run\dense" --out $out
if ($LASTEXITCODE) { throw "Oral calibration failed" }
& $gh volumetric-studio "$out\actor.json" --tracks "$run\capture.json" --whole-head
```

The new `actor.json` references `rigid.npz` through `calibration.oral_field`. The default version 2 archive contains material and attachment data only. The [earlier oral solver](oral-field.md) also fits jaw controls. To compare or revert, open the source actor. Repeat the fit after changing the field, registration or footage.

## Fit the posterior teeth and the bite

Use `--opposed` for an actor with oblique opening and closing performances. This optional version 3 fit keeps the same jaw controls. It estimates where the visible lower teeth sit relative to the jaw, extends an upper tooth only when independent views support it and constrains stretched inner-cheek sites on their original triangles. The live result depends on the current posed anatomy. It stores no captured images or camera poses.

Start from the same trained `$actor` as above, before adding `oral_field`, silhouette changes or any calibration that binds the oral archive. Use a fresh directory. The optical probes compile the repository's CPU integrator with a C++17 compiler compatible with `g++`. Set `CXX` to its executable path if needed. The compiler is only required during fitting.

```powershell
$bite = "$run\opposed-oral"
& $py -m gaussian_head.raw.measured_oral `
    --actor $actor --capture "$run\capture.json" `
    --footage "$run\raw.json" --dense "$run\dense" `
    --opposed --out $bite
if ($LASTEXITCODE) { throw "Opposed calibration failed" }
& $gh volumetric-studio "$bite\actor.json" --tracks "$run\capture.json" --whole-head
```

The additional observations need to cover three kinds of motion.

- Keep a steady smile through both oblique views. A camera turn at a fixed expression helps distinguish a poorly covered tooth from a lip crossing the arch.
- Open broadly and return to a partial smile from the front and both sides. The fitter needs at least seven usable frontal views within 8 degrees and seven per side beyond 14 degrees in the open performances. The smile hold also needs seven usable views per side beyond 14 degrees.
- Show both arches as the jaw approaches contact. The fitter needs at least 41 registered training observations with resolved margins and enough movement across three source groups for at least 12 optical probes. Preserve several views of each inner cheek during a broad opening. If the observations do not support the solve, the default measured fit remains available.

Each probe renders the full actor at four candidate offsets on the original camera. This can take several minutes on CPU. The fit estimates one response for the complete lower arch. It also checks opposing crown centers over the entire training trajectory. The estimated center separation cannot rule out overlapping Gaussian footprints.

## Check the result

- `fit.json` records source hashes, training rows, hold indices, rigid offsets and the number of reassigned sites. `measurements.csv` lists only exposed training views. The fit checks the registered split and the full-head source registry before using a raw pixel.
- With `--opposed`, `fit.json` also lists the posterior, wet-rim and pressure training rows. `pressure.npz` contains the measured force costs and fitted coefficients. The runtime uses only `rigid.npz` from this step. The `probe-build` directory is local compiler output.
- A smile hold can project lower teeth onto the upper arch. The fit uses open jaws from distinct camera angles to check the upper edge before assigning rigid supports. `clearance.npz` records the training rows and the correction in millimetres along that edge. Zero indicates that the original edge was retained.
- Play complete reserved views and live controls separately. Watch the upper incisors through a smile reversal, the dark opening between the arches at partial contact, and both cheek walls at wide jaw from both sides. A bright second row or a vertical bridge across the opening merits another review even when registration statistics improve.
- Compare fixed-camera full-head rest, mid and peak frames plus differences and anatomical-band motion. Check mouth closure, tongue movement, blinks and silhouette separately. The calibration does not reconstruct tooth surfaces that were never visible in the capture.

## Protect the inner fold in an open smile

When a wide smile suddenly hides the upper incisors, first compare the full source and registered motion. If the lip rolls inward despite visible enamel, an optional CPU pass can fit a local correction to the existing opposed actor. Run it at the end of calibration, before packaging. Set `$before` to your latest actor if you added other calibrations after `--opposed`.

```powershell
$before = "$bite\actor.json"
$fold = "$run\upper-fold"
& $py -m gaussian_head.raw.measured_oral.fold `
    --actor $before --capture "$run\capture.json" `
    --footage "$run\raw.json" --out $fold
if ($LASTEXITCODE) { throw "Upper fold fit failed" }
& $gh volumetric-studio "$fold\actor.json" --tracks "$run\capture.json" --whole-head
```

Keep the original `fit.json` beside `rigid.npz`. Use the same registered capture, footage manifest and motion files (`parent.npz`, `start.npy` and `timing.npy`) used for registration. The fit checks the archive, training split and input hashes, measures the exposed upper edge on moving training views and estimates a single shared direction in the subject's GNM basis. It rejects weak or inconsistent measurements, unsupported releases on the moving training poses and inverted or severely distorted lip triangles.

The output actor adds `calibration.oral_fold` pointing to `oral-fold.npz`. All previous calibration files, pose tracks and cameras remain intact. At playback the correction depends on the opening and exposure relative to the central incisors, upper lip stretch and the remaining depth of the inner fold. The direction excludes the rigid arches, tongue and lower lip. Neither a source frame number nor a recorded pose is used in playback.

The new `fit.json` lists active training rows, peak lift in millimetres and the range of triangle area ratios. `upper-rim.npz` is a private measurement record. Compare the new and previous actors with identical drives, including the transition back to partial closure, unseen oblique smiles, lip press, rounding and speech. Check for a one-frame darkening or excessive exposure at release. If the fit rejects the data or motion worsens, continue with `$before`.

## Diagnose an upper lip that drops across the teeth

If upper incisors disappear suddenly during a sustained smile, check the original full-head footage and the registered motion together. A dark edge below the incisors can attract the upper lip tracker. The experimental `register --upper-rim` option checks for exposed enamel directly below the GNM lip landmarks and corrects the affected vertical targets before fitting. It leaves unsupported frames alone. This experiment is independent of the oral field and does not change an existing actor.

Use the same `$py` and `$run` as above, with the files produced through the raw pipeline's motion stage. Run this GPU registration into a new directory and keep the standard tracks for comparison.

```powershell
$poses = "$run\poses-upper"
& $py -m gaussian_head.volumetric.train register "$run\actor.json" "$run\predicted.json" `
    --flow "$run\capture\motion\start.npy" --render-driver "$run\capture\motion\parent.npz" `
    --upper-rim "$run\raw.json" --out $poses
if ($LASTEXITCODE) { throw "Upper lip registration failed" }
& $py -m gaussian_head.raw.registration "$run\capture" `
    --driver "$poses\tracks.npz" --output "$run\registered-upper.json"
if ($LASTEXITCODE) { throw "Registration manifest failed" }
```

`upper-rim.npz` in the new directory records training rows, source take and frame, video hashes, direct and final confidence, and original and corrected upper lip heights in pixels. An empty row list means there was insufficient evidence to adjust any targets. The detector excludes check rows and held views. The registration solver can still propagate changes into nearby poses and cameras.

Compare both tracks across complete takes, especially smile release and rounded vowels. A correction that works on one angle can expose too much enamel on another. To test a separate training run, explicitly use `registered-upper.json` as the capture for response, density and refinement and keep all derived files separate. The automated pipeline continues to use its standard registration.
