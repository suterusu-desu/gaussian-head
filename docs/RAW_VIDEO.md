# Reconstruct a volumetric head from video

For new captures, see the [full-head variant](FULL_HEAD.md) with measured expression cues, optional neutral geometry and additional registered studies. The timing examples below describe the original protocol.

The raw command builds a new actor for one specific acquisition protocol.
It uses eleven videos plus generic vision and anatomy models. Supply all
eleven clips of the same person, in order, with the same timing, framing
and neutral lead-ins. Arbitrary phone footage, a still portrait or a
different expression sequence would require changes to calibration and
the control training windows.

## Inputs

Use 24 fps RGB video with a pale neutral backdrop. Both orbits and the
five performances require 720 × 720. Each held study accepts 720 × 720 or
720 × 960 (width × height). Frame numbers start at zero. Leave margin
around the crown, loose hair and neckline in every full-head view, including
the most oblique angles. Maintain consistent focus, lighting and hair.

| Manifest entry | Frames | Content |
|---|---:|---|
| `horizontal` | 240 | Level full orbit, starting frontally |
| `vertical` | 240 | Crown through under-chin, overlapping the level orbit |
| `dynamic_raw[0]` | 192 | Frontal quiet blink, smile, purse |
| `dynamic_raw[1]` | 240 | Frontal jaw, speech, grin, snarl, wink and gaze |
| `dynamic_raw[2:4]` | 240 each | Right and left three-quarter expression takes |
| `dynamic_raw[4]` | 240 | Close-up eyes, lips, teeth and gaze |
| `held_raw[0:3]` | 240 each | Moving viewpoints of sustained closure, toothy grin, open vowel |
| `held_raw[3]` | 240 | Frontal gaze study with direct fixation first and stable holds between eye movements |

In a portrait study the entire exposure maps into the middle 540 columns of
a 720-square tracking grid. The left and right padding carry no measurement
weight. The fitter stores the original images in `capture/native1.npy` through
`native4.npy` for the corresponding portrait takes. It runs GLR on the
original sensor, rescales its uncertainty and samples fine appearance by
rendering through the native camera.

During attachment the fitter uses paired, open neutral eyes to place
the iris and corneal layers around each GNM pivot. Keep the eyes visible
and the fixation point steady through the frontal portion of the neutral
sweeps. The layer scales are calibration priors. The translations are
recovered per actor. The fitter distributes lid Gaussians across both
the external fold and a narrow strip of socket lining, and seeds the
lining from measured lid color on the same side.

The mouth needs a relaxed, closed neutral pose. The solver triangulates
the lip seam from frontal neutral views, restores contact order on the
inner surfaces, and samples the outer lip roll using the unmodified rim
as the reference. Each jaw carries both enamel and gum tissue. The
open-mouth studies supply the color evidence for teeth, lining and tongue.

Start each performance with at least five neutral frames. The standard
raw run keeps all 383 GNM expression coefficients in the same subject
space across open eyes, closures and held studies. A legacy driver or
external replacement prediction uses the first five frames of each
performance as a neutral reference. Take 1 needs a still blink with open frames 17–20,
closure through 34–53 and release. The brow lift uses take 2 frames 38–45.
See `volumetric/train/calibrate_controls.py` and the modules under
`raw/` for the remaining pose windows. Inspect these before filming
another subject. Each hold uses every third frame and the final frame.
Registration retains the source indices that pass camera checks.

Install the package into an environment with CUDA-capable PyTorch,
gsplat and its compiler dependencies. For example, with a working CUDA
PyTorch installation and the matching gsplat build available, run

```powershell
uv pip install -e ".[raw,cuda,ui,review]"
```

Provide [GNM v4 and GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction)
including its head model, landmarks, vertex groups, OpenXR converter, GLR
and GMR. Install Gaussian Head in the Prediction environment as well if
using a separate interpreter. Install LiteRT in each environment for its
own Python version. Avoid putting native dependencies from one interpreter
on a shared `PYTHONPATH`. Prediction uses its official loader and
cache. Allow the model downloads or populate that cache beforehand.
Use the same v4 head in both environments. The face landmark LiteRT model
must take float32 RGB crops of shape `[1,256,256,3]` and return 478 XYZ
landmarks. The weights and all actor data stay external.

Create a private `footage.json`. Relative paths resolve against the
manifest directory or an optional `asset_root`. The optional
`gsplat_cuda_dir` points to a matching precompiled gsplat extension.

```json
{
  "horizontal": "video/orbit.mp4",
  "vertical": "video/vertical.mp4",
  "dynamic_raw": [
    "video/quiet.mp4", "video/front.mp4", "video/right.mp4",
    "video/left.mp4", "video/macro.mp4"
  ],
  "held_raw": [
    "video/closed.mp4", "video/grin.mp4",
    "video/vowel.mp4", "video/gaze.mp4"
  ],
  "gnm_model": "models/v4_0/gnm_head.npz",
  "landmarks": "gnm/shape/data/landmarks/head_sparse_68.txt",
  "vertex_groups_dir": "gnm/prediction/data/fitter/vertex_groups",
  "mesh_tflite": "models/mesh.tflite",
  "normalize_head_frame": true,
  "measure_gaze_holds": true
}
```

The two switches above apply to the current capture protocol. The first
expresses the reconstructed head and cameras in the rig's coordinate system,
preserving projection. The second detects the timing of steady gaze from
both eyes. Omit both to retain the older orbit scale and fixed gaze windows.
Keep their values unchanged for the duration of a run.

Cameras come from sparse features and bundle adjustment on the CPU by default.
Set `"dense_registration": true` to register on the GPU instead. That route
follows a regular grid of pixels through every clip and adjusts all cameras,
lenses and depths together, so the expression sweeps and the orbits are tied
to each other. It uses no learned weights. Clips that show the face in
different shapes can only agree on what stays rigid. Compare the error between
clips before replacing the cameras of an existing actor.

`orbits --dense --features` and `tracking --dense --features` also compare
DINOv2 features when they match one clip with another. Features recognize a
place on smooth skin or from a steep angle, and patches then place it to a
fraction of a pixel. They cannot remove a real difference between two takes.
Install `.[features]`; timm downloads the Apache-2.0 weights at the first use.
Without them the command says so and matches patches alone.

Clouds of one neutral head from the CPU cameras and from the dense ones scored
36.78 and 36.71 dB on held-out views. All of that gap lies along the cut edge of
the neck, which each orbit frames differently. Without that edge the dense
cameras were ahead by 0.06 dB. More seeds there, dropping the matches along the
edge, and `cloud --hull` did not close it.

## Build and inspect

Run outside the output directory. Choose an empty location with space for
multiple copies of decoded video, dense fields and training checkpoints.
Allow hours for the full optimization. Training runs on the local machine.

```powershell
python -m gaussian_head.raw ../private/footage.json --out ../private/build --gnm-python ../prediction/Scripts/python.exe
python -m gaussian_head.volumetric.train inspect ../private/build/capture.json
gaussian-head-actor volumetric-studio ../private/build/final/actor.json --tracks ../private/build/playback/playback.json
```

Omit `--gnm-python` for a single environment. The initial manifest rejects
subject files, calibration tables, drivers and actor checkpoints as inputs.
The build writes source hashes in `inputs.json`, local paths in
`raw.json` and `actor.json`, and stage commands and exit codes in
`history.jsonl`. All three kinds of file belong outside Git.

| Stages in order | Result |
|---|---|
| prepare, cameras, detect, stereo, subject, solve | Decoded RGB, fractional mattes, joint orbit bundle, identity, expression cameras and held-view indices |
| cloud | Free-space SH3 cloud of the neutral head |
| lens | Focal length and distance of the cameras of the performances and the gaze clip, measured by rendering the cloud on resting frames |
| landmarks, timing, observations | GLR v4 landmarks with uncertainty, forward motion, eyelid and lip contours, reflected highlights |
| attach | Resampled moving regions, anisotropic hair and neck attachment |
| prediction | Camera-conditioned GMR at regular and high-speed keyframes, multiview and temporal fits relative to the measured resting face, OpenXR mapping |
| supplement (optional) | Register the additional native exposures against this subject and field, with separate training and evaluation rows |
| contact | Eyelid contact at the measured lid margins |
| parent, tables, rest | Articulated parent initialized by these tracks, camera and pose tables, canonical rest field |
| motion, register, registered | Matched full-resolution renders, render-to-image flow and corrected tracks |
| response, density, refine | Temporal response fitting, measured coverage and transfer to the dense field |
| torso, capture, appearance, controls | Tracked shoulder poses, articulated mouth and optics, skin, neck and actor-specific controls |
| oral, wet, likeness | Measured enamel and tongue, eyelid contact sheets, iris and corneal illumination, view-dependent hair, skin and neck response |
| combine | Hash-checked calibration archives and strict reload of `combined/actor.json` |
| refine_eyes | Joint temporal fit of the native lid, lens and illumination parameters. Writes `fitted-eyes/actor.json` for full-head runs and `final/actor.json` for the original protocol. |
| actuation (full-head only) | Fit the live control bank on CPU against the trained response. Writes `final/actor.json` and `final/controls.json`. |
| playback | Camera-matched render and optical-flow check for measured eyelid speed, yielding `playback/playback.json` |

`cloud` and `parent` add a VGG-19 feature loss over the last quarter of their
steps. It uses the ImageNet weights of torchvision, downloaded once, and is
skipped when they are missing. `--perceptual 0` turns it off. Three more terms
are off by default because they made held-out views worse on a full-head
capture: `--view-ratio` limits how many splats may change color with the view,
`--random-backdrop` fits soft mattes over changing colors, and `--normal-axis`
aligns the normals of neighboring surface splats in `parent`.

`cloud --hull` carves the visual hull of the mattes. Its surface seeds the
crown, nape and neck where the sparse points are thin, and splats more than
3 mm outside it move to where they are needed. A voxel falls only when 12% of
its views show backdrop there, so a few bad mattes cannot cut anything away and
loose strands survive. Where the orbits cut the neck off at different heights,
the longer neck counts. The option is off by default. On a full-head capture
with 72,673 sparse points it changed held-out views no more than a second run
does. With 5% of those points it raised them from 35.73 to 36.67 dB and closed
the ragged cut edge, mostly because the cloud then starts with enough splats to
grow from. Use it when the camera solve returns few points.

There is no fast mode for the head. The same trainer on a schedule of 1,500
steps took 229 s and reached 35.35 dB on held-out views (LPIPS 0.084). With 600
steps it took 90 s and reached 31.96 dB. The full schedule reaches 36.70 dB
(0.067). InstantGS (arXiv:2612.29510) trains general scenes in under a second,
mostly through rewritten GPU kernels that this project does not have. It was
read and not run, so nothing here says how it would do on a head. The cloud is
a small part of the hours that an actor takes, so a faster one would not pay for
the loss.

`lens` exists because the performances are separate clips. `solve` can only
give them the focal length of the level orbit, and a clip filmed from nearer
then gets ears, neck and hair that are too large and a jaw that is too wide.
The gaze clip is treated the same way. The step prints the measured focal length
and the value each take gives alone. Takes that disagree by much more than 0.1
were not filmed with one lens. Compare the result with the focal lengths that
`cameras` printed for the vertical orbit and the sweeps, which move the camera
and so measure their own. The step replaces the cameras in `capture/aligned.npz`
and `capture/fit4.npz`, keeps the solved ones there as `solved_W` and
`solved_K`, and can be repeated. To give the measured lens to a run from before
this step existed, start it at `lens` and rebuild every later stage.

The gaze of the performances comes from the irises in the photographs, measured
against the corners of the eyes. The landmark fit alone turned the eyes by about
8 degrees at rest and ran to the end of their travel in one take. Training then
paints a second iris on the white of the eye, and it shows as soon as the eyes
turn. Zero is the look of the neutral orbit. In far sideways looks the bound actor
still shows a grey eye white, because a splat keeps the one color that it has
beside the lids.

The binding pass of `parent` ends by hiding splats of the mouth lining that come
through the cheek in one of the takes. A wide open jaw stretches the skin over
them, and each one shows as a dark dot beside the mouth. The log says how many.

The upper end of the jaw control is calibrated on the articulated head.
When a broad smile closes the lower arch excessively at full opening, the
fit aims to retain 72% of the measured incisor excursion. This is a soft
design target with a 6 mm correction cap. It also constrains wet opening,
corner position, tongue, tooth intersections and chin movement. The
additional axis is inactive at jaw values up to 79%, nonpositive smiles,
strong puckers and full tongue extension.

The three material fits work independently from `ready/actor.json`.
The combiner checks that each uses the same actor, field, controls and driver.
Retain the build tree. The actor manifest refers to files in several stage
directories. Use `capture.json` for registered training and evaluation.
Playback adjusts only the upper-face coefficients of recorded dynamic takes
when measured motion, projected motion and rendered motion disagree. It sees
all recorded frames and stays separate from actor training and live controls.
Report its effect separately from registered evaluation.

The final eye pass trains on single poses and adjacent exposures from the
same take, including rapid gaze changes and lid motion. It matches changes
in rendered RGB to the actual change in the recording. At observed points
inside the open lids, it measures globe coverage through the full 3D field
and penalizes occluding tissue. Only the existing lens, reflected light and
lid parameters are updated. No extra per-frame input or new inference pass
is needed. `final/used.json` records each training window. Keep the combined
actor as a control and inspect closure, wet margins and reflections at
oblique views. To test a previous combined actor, run in its build directory

```sh
python -m gaussian_head.raw.eye_motion final/actor.json capture.json --out trial
python -m gaussian_head.raw.playback trial/actor.json capture.json --out trial-playback
```

This requires the matching combination receipt alongside the input actor.
Never fit from the playback track.

Use `--through STAGE` to stop after a stage. Resume with `--start NEXT`
against the same manifest and output. Input hashes must still match.
A partial stage may already have written files. Inspect its log and
preserve or relocate incomplete outputs before rerunning that stage.
For shorter GPU windows, split `parent` at `field/stage1.pt`. Run the
first command in place of the regular parent stage and the second once
binding has completed. Continue at `tables`.

```powershell
& $py -m gaussian_head.raw $manifest --gnm-python $pred --out $run --start parent --through parent --parent-pass binding
& $py -m gaussian_head.raw $manifest --gnm-python $pred --out $run --start parent --through parent --parent-pass expression
```

Check that the parent still shows the same person before training further.
PSNR, SSIM and LPIPS do not notice a jaw that is 3% too wide.

```powershell
& $py -m gaussian_head.raw.identity "$run\actor.json" "$run\capture" "$run\field\stage2.pt" --mesh-tflite "$work\face_landmarks_detector.tflite" --out "$run\identity"
```

It fails when calm frames move the face by more than 1 mm on average, when
the jaw width differs by more than 2% from the photographs, or when more than
4% of the frames have dark specks on the skin. `identity.json` holds the
measurements and `identity.jpg` shows whole photographs next to the renders.
Look at the picture even when the numbers pass.

The appearance stage can likewise run one pass at a time. With the
[walkthrough variables](WALKTHROUGH.md#2-set-up-the-two-python-environments),
use the following loop in place of the ordinary appearance stage. Resume
at the first unfinished name, preserving each preceding checkpoint.
Continue at `controls` after `cervical`.

```powershell
foreach ($pass in 'articulate','dental','lens','light','surface','strain','jaw','cervical') {
    & $py -m gaussian_head.raw $manifest --gnm-python $pred --out $run --start appearance --through appearance --appearance-pass $pass
    if ($LASTEXITCODE) { throw "Appearance failed during $pass" }
}
```

Use the matching actor and capture for [motion review](RETENTION.md).
A successful build alone provides no visual qualification.

## Additional camera and expression studies

These experiments leave the eleven-video build intact. Use the
[walkthrough variables](WALKTHROUGH.md#2-set-up-the-two-python-environments).
After the primary build, fit oral and ocular detail using only its footage.
The oral and [ocular calibration](ocular.md) steps use the CPU on the primary eleven videos.
Adding high or lateral gaze studies uses CUDA for the additional camera renders.

```powershell
& $py -m gaussian_head.raw.specialize $run
& $gh volumetric-studio "$run\specialized\actor.json" --tracks "$run\capture.json"
```

To test extra observations, supply one or more of the following **separate**
240-frame, 24 fps, 720 × 960 videos of the same head. Frame the entire
silhouette, including individual loose hairs. Keep the hair, identity,
lighting, background and focal length consistent. Reject takes with changes
of identity or jaw pose during a static sweep. Choose source images directly
from the original high-resolution art when generating studies.

| Flag | Motion and coverage |
| --- | --- |
| `--laugh` | Hold a broad, open laugh and keep both arches visible. Move the camera across the face through both three-quarter views. |
| `--high` | Fixate a point high above the head, showing sclera beneath both irises, as the camera moves. |
| `--temple` | Fixate horizontally toward the subject's right temple. Keep the gaze fixed relative to the head during the sweep. |
| `--corners` | Use a fixed frontal camera. Start neutral, lower the corners strongly, reverse into a closed-mouth smile, lower them again and release. |
| `--joy` | Use a fixed frontal camera. Start neutral and move from smile to a fully open laugh and back in frames 0–130. Repeat in frames 131–239 for evaluation. |
| `--arch` | Hold a wide laugh, with tongue low, chin lifted and premolars visible. Look up from about 30° below the eyes and move across the face. |
| `--arch-side` | Hold the same expression in a separate low arc. Start near a 50° three-quarter view and move toward the front. Return through the same angles in the last 60 frames. |

Registration can start once `prediction` finishes. Run the calibration itself
after the final primary actor is available. Omit flags for missing studies.
For the optional upper arch, include `--joy` and **both** dental videos.
Keep the original set of flags and paths on resumption.

```powershell
$extra = Join-Path $work 'studies'
& $py -m gaussian_head.raw.sweeps $run --gnm-python $pred `
    --laugh "$extra\laugh.mp4" --high "$extra\high.mp4" --temple "$extra\temple.mp4" `
    --corners "$extra\corners.mp4" --joy "$extra\joy.mp4" `
    --arch "$extra\arch.mp4" --arch-side "$extra\arch-side.mp4"
& $py -m gaussian_head.raw.specialize $run --sweeps
& $gh volumetric-studio "$run\specialized-sweeps\actor.json"
```

The sweeps command has three stages, `decode`, `predict` and `register`.
The second command runs `oral`, `ocular`, then `corners`, `joy` and `maxilla`
for the corresponding studies. Both commands accept `--start` and `--through`. The
three manifests under `final`, `specialized` and `specialized-sweeps` always
refer back to the primary build. Keep their directories and source footage.

The dental pair has a separate `dental/` directory. If you registered the
other studies first, run the sweeps command with only the two dental flags
and the same runner and prediction environment. Do that **before** the
first `specialize --sweeps`. Adding the pair changes the recorded inputs.
Use a clean output directory when changing those inputs.

For the upper arch, the solver registers each scan independently and uses
only admitted low-angle views. It excludes selected angles and frames
180–239 of both videos. The actor carries fixed upper-tooth Gaussians.
The live opening between the lips changes the light reaching each crown.
Review the underside, first opening, peak and slow release at eye level
and from below. Watch for detached white edges at the lower lip, bright
rear teeth in a nearly closed mouth and gaps behind the canines.

Compare a matched pose across all variants, then check Live controls
separately. Use negative smile and test [laugh effort](joint-effort.md)
with jaw and smile at full travel, including the return path. The recorded
383-dimensional GNM tracks do not exercise these two additional controls.
An improved recorded replay cannot validate their range or continuity.

## Evidence

Check `capture/glr729_landmarks.npz` after the landmark stage. Expect
`preset=vit_large`, `refinement_steps=1`, 1,152 moving observations
and four groups of 81 held observations, plus one neutral reference.
The early 478-point track supplies a face box. Both held and moving
GNM fits weight the same 76 lid and 33 distinct brow samples by their
reported uncertainty. The 76 points belong to `eyelid_keepabove`.
The three v4 brow groups overlap, so each brow sample gets its boost
only once. Supplemental sweeps use the same landmark detector and
exclude all 76 lid samples from the rigid camera anchors. Old Edge
landmark archives require fresh detection and downstream fitting.

Lid landmarks follow tissue, so they cannot certify lid contact. Check the visible
slit and the corresponding 3D margin on fast blinks and on the reverse
part of the closed-eye sweep. The [full video review](WALKTHROUGH.md#review-every-original-frame)
retains all 2,592 source times, including gaps between registered poses.

Compare consecutive frames at native timing against the capture and a
previously accepted head. Review all transitions and holds, with special
attention to contact, speech, expression release and changes of viewpoint.
Exercise a sustained jaw and a smile sweep independently of the recorded
tracks. Repeat blinks with fixed frontal and oblique cameras, using
uncropped images and pixel differences. Audit all visible splats crossing
the forehead and fringe, regardless of their binding labels.

Camera and landmark estimation see the clips. The blocked frames test
rendering and motion regression within this sequence. They do not
establish generalization to an unseen person or an unseen capture.
