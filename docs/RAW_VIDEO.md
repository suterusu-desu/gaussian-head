# Reconstruct a volumetric head from video

The raw command builds a new actor for one specific acquisition protocol.
It uses eleven videos plus generic vision and anatomy models. Supply all
eleven clips of the same person, in order, with the same timing, framing
and neutral lead-ins. Arbitrary phone footage, a still portrait or a
different expression sequence would require changes to calibration and
the control training windows.

## Inputs

Use 720 by 720 RGB video at 24 fps with a pale neutral backdrop. Frame
numbers start at zero. Keep the full silhouette visible in the orbit
and full-head takes. Maintain consistent focus, lighting and hair.

| Manifest entry | Frames | Content |
|---|---:|---|
| `horizontal` | 240 | Level full orbit, starting frontally |
| `vertical` | 240 | Crown through under-chin, overlapping the level orbit |
| `dynamic_raw[0]` | 192 | Frontal quiet blink, smile, purse |
| `dynamic_raw[1]` | 240 | Frontal jaw, speech, grin, snarl, wink and gaze |
| `dynamic_raw[2:4]` | 240 each | Right and left three-quarter expression takes |
| `dynamic_raw[4]` | 240 | Close-up eyes, lips, teeth and gaze |
| `held_raw[0:3]` | 240 each | Moving viewpoints of sustained closure, toothy grin, open vowel |
| `held_raw[3]` | 240 | Close gaze study with time-varying gaze |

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

The temporal registration uses the first five frames of each performance
as a neutral reference. Take 1 needs a still blink with open frames 17–20,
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
  "mesh_tflite": "models/mesh.tflite"
}
```

## Build and inspect

Run outside the output directory. Choose an empty location with space for
multiple copies of decoded video, dense fields and training checkpoints.
Allow hours for the full optimization. Training runs on the local machine.

```powershell
python -m gaussian_head.raw ../private/footage.json --out ../private/build --gnm-python ../prediction/Scripts/python.exe
python -m gaussian_head.volumetric.train inspect ../private/build/capture.json
gaussian-head volumetric-studio ../private/build/final/actor.json --tracks ../private/build/playback/playback.json
```

Omit `--gnm-python` for a single environment. The initial manifest rejects
subject files, calibration tables, drivers and actor checkpoints as inputs.
The build writes source hashes in `inputs.json`, local paths in
`raw.json` and `actor.json`, and stage commands and exit codes in
`history.jsonl`. All three kinds of file belong outside Git.

| Stages in order | Result |
|---|---|
| prepare, cameras, detect, stereo, subject, solve | Decoded RGB, fractional mattes, joint orbit bundle, identity, expression cameras and held-view indices |
| landmarks, timing, observations | GLR v4 landmarks with uncertainty, forward motion, eyelid and lip contours, reflected highlights |
| cloud, attach, parent | Free-space SH3 cloud, resampled moving regions, anisotropic hair and an articulated parent |
| prediction, tables, rest | Camera-conditioned GMR at regular and high-speed keyframes, multiview fits, overlapping temporal fits, OpenXR mapping and canonical rest field |
| motion, register, registered | Matched full-resolution renders, render-to-image flow and corrected tracks |
| response, density, refine | Temporal response fitting, measured coverage and transfer to the dense field |
| torso, capture, appearance, controls | Tracked shoulder poses, articulated mouth and optics, skin, neck and actor-specific controls |
| oral, wet, likeness | Measured enamel and tongue, eyelid contact sheets, iris and corneal illumination, view-dependent hair, skin and neck response |
| combine | Hash-checked calibration archives and strict reload of `combined/actor.json` |
| refine_eyes | Joint temporal fit of the native lid, lens and illumination parameters, producing `final/actor.json` |
| playback | Camera-matched render and optical-flow check for measured eyelid speed, yielding `playback/playback.json` |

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
The parent trainer also supports `--resume` at a completed `stage1.pt`.
Use the matching actor and capture for [motion review](RETENTION.md).
A successful build alone provides no visual qualification.

## Evidence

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
