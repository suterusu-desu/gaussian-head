# From video to a finished head

This guide takes you from eleven video clips to a head you can open in the live viewer, pose, and compare with the original footage. It assumes nothing from an earlier build. You bring the clips, and the steps below fetch the public models.

Plan for a day: making the clips, about an hour of setup, then several hours of unattended fitting.

| Step | What happens |
| --- | --- |
| [1. Check your footage](#1-check-your-footage-before-training) | Eleven clips with fixed lengths and content |
| [2. Set up Python](#2-set-up-the-two-python-environments) | Two environments, one for training and one for Google's face tracker |
| [3. Describe your capture](#3-create-the-private-input-manifest) | One small file that lists the clips and models |
| [4. Reconstruct](#4-reconstruct-the-actor) | One command, with checkpoints you can inspect and resume from |
| [5. Open and check the head](#5-open-and-validate-the-head) | The viewer, test renders and a side-by-side film |

You need `gaussian-capture` checked out **next to** `gaussian-head-actor`, as in the [README](../README.md#quick-cpu-install-check). To see the software run before you make any clips, do that first.

The commands use the `full_head` protocol, which keeps the whole head in frame in every clip. [Full-head reconstruction](FULL_HEAD.md) explains how to film for it and lists optional extras, such as a neutral guide mesh and additional expression clips. [Raw video](RAW_VIDEO.md) documents the original protocol and every build stage.

## 1. Check your footage before training

We generated our clips with a video model, from pictures of an invented character. The requirements below apply to generated and filmed clips alike, but we have not tested filmed ones. Check every generated clip in full. Hair that moves, a head that changes size or a crop at the edge makes a clip unusable.

Use one subject, a pale neutral background, consistent lighting and **24 fps** with exactly the frame counts below. Record the two orbits and five performances at **720 × 720**. The last four studies also accept **720 × 960 portrait**. Keep the entire crown, loose hair, ears, chin and base of the neck in view during each sweep. Keep a relaxed closed mouth, open eyes and a fixed expression through the neutral sweeps. Start each performance with five neutral frames.

| Files under `video/`, in capture order | Frames per file | What to record |
| --- | ---: | --- |
| `orbit.mp4` | 240 | Full level orbit, starting face-on |
| `vertical.mp4` | 240 | Crown to under-chin sweep overlapping the level orbit |
| `quiet.mp4` | 192 | Frontal blink, closed-mouth smile, lip purse and round mouth |
| `front.mp4` | 240 | Frontal jaw opening, brow lift, speech, grin, snarl, wink and gaze |
| `right.mp4`, `left.mp4` | 240 | Right and left three-quarter expression performances |
| `macro.mp4` | 240 | For `full_head`, record frontal gaze changes, blinks and a smile with the entire head in frame. The original protocol used a close-up here. |
| `closed.mp4`, `grin.mp4`, `vowel.mp4` | 240 | Move the camera around each sustained pose. Hold closed eyes, a toothy grin and an open vowel in separate clips. |
| `gaze.mp4` | 240 | Frontal eye study. Look straight ahead first, then hold each new gaze steady between saccades. |

For a held pose, move the camera around a still face. Keep the teeth, eyelids and nostrils sharp through the turn. Portrait framing gives the moving face more vertical samples while keeping the whole head in view. Retain the original exposures. The fitter builds its own tracking proxy and uses native pixels for the final measurements and appearance fit.

**Timing matters as much as length in the original protocol.** Without `full_head`, the fitter samples the quiet smile at frames 96–113 and the lip purse at 154–166, counting from zero. The frontal brow lift uses frames 38–45. A different performance at those times teaches the wrong controls even if all files decode. The full-head path selects calibration examples from measured expressions within the prescribed takes.

Before capturing another person, review the [capture protocol](RAW_VIDEO.md#inputs), [pose windows](../gaussian_head/volumetric/train/calibrate_controls.py) and [tracking crop assumptions](../gaussian_head/raw/tracking.py). For existing footage with other timing or framing, adapt the calibration and tracking code first. This release targets this specific sequence.

## 2. Set up the two Python environments

The commands below use **PowerShell on Windows** from the root of your `gaussian-head-actor` checkout, [uv](https://docs.astral.sh/uv/), Git and an NVIDIA GPU. Use a fresh shell and a short, private working path outside the checkout. The example puts the clips, environments and results beside the repository. Run the setup blocks in order. If a command fails, fix it before continuing.

The reference machine had a 16 GB RTX 5080. Budget several hours for fitting and tens of GiB of free space for the environments, model cache, intermediate fields and review arrays. On one mixed square and portrait capture, the first nine stages through `observations` took about 71 minutes. The 729-point GLR ViT-Large landmark pass with one refinement took 55 of those minutes. The subsequent GMR and tracking solve took a further 41 minutes. Both run on CPU. We haven't measured a minimum VRAM requirement.

```powershell
$work = Join-Path (Split-Path -Parent (Get-Location).Path) "head-work"
New-Item -ItemType Directory -Force -Path "$work\video" | Out-Null
$py = "$work\render\Scripts\python.exe"
$gh = "$work\render\Scripts\gaussian-head-actor.exe"
$pred = "$work\predict\Scripts\python.exe"
$manifest = "$work\footage.json"
$run = "$work\run-01"
```

Place the eleven files in `$work\video` using the filenames in step 1. Use fresh environment directories. The first environment runs tracking, training and Studio. The second runs the `landmarks` and `prediction` stages. The [pinned GNM revision](https://github.com/google/GNM/tree/6b06df1cf3d49e4fb506f16d58158643acb2f737) matches the source and fitter data used for the reference build.

```powershell
uv venv --no-project --python 3.12 "$work\render"
uv pip install --python $py --index-url https://download.pytorch.org/whl/cu130 "torch==2.10.0+cu130"
uv pip install --python $py -e "../gaussian-capture" -e ".[raw,cuda,ui,review]" "gsplat==1.5.3" "pycolmap==4.2.1" "ai-edge-litert==2.4.1" "setuptools<81" packaging "backports.strenum==1.2.8"

uv venv --no-project --python 3.13 "$work\predict"
$google = "google-gnm[predict] @ git+https://github.com/google/GNM.git@6b06df1cf3d49e4fb506f16d58158643acb2f737"
uv pip install --python $pred -e "../gaussian-capture" -e ".[gnm-fit]" $google "ai-edge-litert==2.5.0" "backports.strenum==1.2.8"
uv pip check --python $py
uv pip check --python $pred
& $pred -c "from gaussian_head.raw import prediction_fit; from gnm.prediction.predictors import landmarks, gmr; print('Prediction imports OK')"
```

Each Python version needs its own LiteRT binary. Keep native packages from either environment off the other's `PYTHONPATH`. The `backports.strenum` pin avoids an incompatible Python version constraint in 1.3.1.

### Verify the CUDA backend

The example uses [CUDA 13.0 PyTorch wheels](https://pytorch.org/get-started/previous-versions/) and [gsplat 1.5.3](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3). Installing the Python packages alone can leave the CUDA extension unbuilt. **For the Windows configuration above, follow the [tested MSVC build](WINDOWS_GSPLAT.md) before continuing** unless you already have a matching binary. The reference system used Visual Studio 2022 Build Tools, the Windows SDK and CUDA Toolkit 13.3.

If you have a compatible `gsplat_cuda.pyd`, set `$env:GSPLAT_CUDA_DIR` to its containing directory. A working gsplat install with its own native backend needs no override. The following check rasterizes a Gaussian and computes a gradient with respect to its color.

<details>
<summary>Run the CUDA check before a long reconstruction</summary>

```powershell
@'
import torch
from gaussian_head.volumetric.raster import ensure_gsplat
if not torch.cuda.is_available():
    raise RuntimeError("Install a CUDA build of PyTorch and check the NVIDIA driver")
rasterize, _ = ensure_gsplat()
def gpu(data):
    return torch.tensor(data, dtype=torch.float32, device="cuda")
color = gpu([[1, 0, 0]]).requires_grad_()
rgb, alpha, _ = rasterize(
    means=gpu([[0, 0, 2]]), quats=gpu([[1, 0, 0, 0]]),
    scales=gpu([[0.1, 0.1, 0.1]]), opacities=gpu([0.8]), colors=color,
    viewmats=torch.eye(4, device="cuda")[None],
    Ks=gpu([[[32, 0, 16], [0, 32, 16], [0, 0, 1]]]), width=32, height=32)
rgb.sum().backward()
assert alpha.max() > 0 and color.grad.abs().sum() > 0
print("gsplat forward and backward OK on", torch.cuda.get_device_name())
'@ | & $py -
```

</details>

## 3. Create the private input manifest

This block downloads or reuses the official GNM v4 head, locates the 68-point landmark file and fitter vertex groups, and extracts the [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) model used for initial tracking. The 478-point detector and GNM's 729-point GLR model do different jobs. Keep both. GNM Prediction fetches additional model weights on first use.

Run this once. It writes `footage.json` without overwriting an existing manifest. To keep your own filenames, edit its video paths before starting. Paths are relative to the manifest unless absolute. For the older, fixed-timing protocol, remove `full_head` and follow the [original capture windows](RAW_VIDEO.md#inputs).

<details>
<summary>PowerShell · resolve model paths and write footage.json</summary>

```powershell
@'
from pathlib import Path
import hashlib, io, json, os, sys, urllib.request, zipfile
from gnm import gnm_specs
from gnm.prediction import gnm_loader
from gnm.shape import gnm_data_loader, gnm_numpy

work = Path(sys.argv[1])
root = Path(gnm_numpy.__file__).resolve().parents[1]
gnm_loader.load_gnm_from_remote(gnm_numpy.GNM,
    version=gnm_specs.GNMMajorVersion.V4, variant=gnm_numpy.GNMVariant.HEAD)
head = Path(str(gnm_data_loader.get_default_gnm_cache_dir())) / "v4_0/gnm_head.npz"
groups = root / "prediction/data/fitter/vertex_groups"
sparse = root / "shape/data/landmarks/head_sparse_68.txt"
for path in (head, sparse, groups / "eyelid_keepabove.npz"):
    if not path.is_file():
        raise FileNotFoundError(path)

url = "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
with urllib.request.urlopen(url, timeout=60) as response:
    with zipfile.ZipFile(io.BytesIO(response.read())) as bundle:
        mesh = bundle.read("face_landmarks_detector.tflite")
if hashlib.sha256(mesh).hexdigest() != "c7d54204ce0448474c7f3fa9af494787c0965cbdd6f20fc72867e43046bd43d5":
    raise ValueError("Unexpected landmark model")
model = work / "face_landmarks_detector.tflite"
if model.exists() and model.read_bytes() != mesh:
    raise FileExistsError(model)
if not model.exists():
    model.write_bytes(mesh)

config = dict(
    horizontal="video/orbit.mp4", vertical="video/vertical.mp4",
    dynamic_raw=["video/" + name + ".mp4" for name in ("quiet","front","right","left","macro")],
    held_raw=["video/" + name + ".mp4" for name in ("closed","grin","vowel","gaze")],
    gnm_model=str(head), landmarks=str(sparse), vertex_groups_dir=str(groups),
    mesh_tflite=model.name, normalize_head_frame=True, measure_gaze_holds=True, full_head=True,
)
if os.environ.get("GSPLAT_CUDA_DIR"):
    config["gsplat_cuda_dir"] = str(Path(os.environ["GSPLAT_CUDA_DIR"]).resolve(strict=True))
with (work / "footage.json").open("x", encoding="utf-8") as f:
    json.dump(config, f, indent=2)
'@ | & $pred - $work
```

</details>

## 4. Reconstruct the actor

Run from the repository root. Choose an empty output folder. Start by decoding all eleven clips and checking their format.

```powershell
& $py -m gaussian_head.raw $manifest --out $run --gnm-python $pred --through prepare
```

Expect 361 neutral views, five takes totaling 1,152 frames, and four held studies sampled at 81 frames each. Check `capture/sources.json` against the intended order. Camera registration later filters the held views. If a clip, its timing or the manifest changes, start in a new output directory.

```powershell
& $py -m gaussian_head.raw $manifest --out $run --gnm-python $pred --start cameras
```

For a single invocation in a **new** folder, use this command instead of the two above.

```powershell
& $py -m gaussian_head.raw $manifest --out $run --gnm-python $pred
```

### Progress and recovery

The [raw runner](../gaussian_head/raw/pipeline.py) records completed subprocesses, elapsed seconds and exit codes in `history.jsonl`. The last line describes the last **finished** subprocess. Look for `begin` and `complete` in the console to identify the current stage.

| Stages, in execution order | What to inspect |
| --- | --- |
| `prepare` → `solve` | Check `capture/scene.json` for recovered views and reprojection error. Inspect the footage if cameras fail or tracking loses the face. |
| `cloud` → `rest` | Fit the free Gaussian cloud, use it to measure the lens of the performances, and bind it to the subject. GNM Prediction and visible lid contact initialize the articulated parent. Train the parent and build the rest field. |
| `motion` → `refine` | Register motion, train the response, measure where new Gaussians are needed and refine the denser field. |
| `torso` → `controls` | Fit shoulder motion, appearance and independent controls. `capture.json` now describes the registered sequence. |
| `oral` → `combine` | Calibrate the mouth, eyes, skin and hair. Reload `combined/actor.json` as the comparison point for the eye fit. |
| `refine_eyes` → `playback` | Fit lid, lens and reflection motion. In full-head mode, `actuation` then fits live blink, gaze and smile controls. Open `final/actor.json`. Playback has a separate track. |

For a second checkpoint after decoding, add `--through solve` to the `--start cameras` command. Continue with `--start cloud` after inspecting the camera solve.

- **Camera registration fails.** Check the orbit for cuts, repeated views, changes in expression or missing overlap. The solver needs all 240 level views before adding the vertical sweep.
- **LiteRT fails to load.** Check which Python ran the failed stage in `history.jsonl`. Confirm that it can import `ai_edge_litert.interpreter` without borrowing packages from the other environment.
- **An interrupted stage left files behind.** Preserve partial output before retrying that stage with `--start STAGE`. To continue past a successful stage, start at the next one. Keep the original paths and input hashes. Use the names in the [stage list](RAW_VIDEO.md#build-and-inspect) for recovery. `gaussian-head-actor volumetric-stages` prints ten broader research categories.

## 5. Open and validate the head

Keep the build tree, model files and environments together. `final/actor.json` points to assets across the run. The top-level `actor.json` is an intermediate configuration. To reopen a build in a new shell, restore the path variables in step 2 and set `$run` to the existing directory.

```powershell
$actor = "$run\final\actor.json"
$registered = "$run\capture.json"
$playback = "$run\playback\playback.json"
& $py -m gaussian_head.volumetric.train inspect $registered
& $gh volumetric-studio $actor --tracks $registered --whole-head
```

1. **Compare against the capture.** Select a take and press **Space**. The original frames and the rendered pose share a camera. Use **D** for the difference view and the arrow keys to step through blinks, turns, speech and releases. Drag to orbit the fitted pose. Double-click to restore the matched camera.
2. **Test independent motion.** Choose **Live** or launch `& $gh volumetric-studio $actor --whole-head`. Press **B** to blink. Use **H** to toggle the wide inspection lens and see the entire field without portrait falloff. Try a smile reversal with the jaw held open, then change gaze with the mouth held still. Inspect eyelid contact, catchlights, teeth, cheek motion and the silhouette from several angles.
3. **Check corrected playback separately.** Run `& $gh volumetric-studio $actor --tracks $playback`. This track can adjust upper-face controls using the recorded images. Use `capture.json` for training and registered evaluation. Live controls work without either track.

### Save evidence

```powershell
& $gh volumetric-render $actor --preset grin --yaw 30 --resolution 800 --out "$run\grin.png"
& $gh volumetric-verify $actor --resolution 800 --out "$run\blink"
& $gh volumetric-replay $actor $registered --out "$run\replay"
```

- Open the full-head blink and difference plates at 0° and ±30°. `blink/volumetric_verify.json` measures all visible Gaussians in the forehead band regardless of label. A deliberate brow lift checks that the measurement can detect real movement.
- Replay writes `rgb.npy` and `report.json` in a fresh output folder. Allow about 2.54 GiB for 1,752 RGB frames. Use [lossless reference comparison](RETENTION.md) only when the source rows, poses and cameras match.

### Review every original frame

For the full 108 seconds of video, use a new cache directory. Allow about 13 GiB for the uncompressed render arrays. The first command needs the GPU. The second uses the CPU and checks the original video hashes.

```powershell
& $py -m gaussian_head.volumetric.witness render $actor $registered "$run\witness"
& $py -m gaussian_head.volumetric.witness film "$run\witness" "$run\raw.json" "$run\full-head.mp4"
```

Watch at 24 fps. Each frame shows the original exposure, the rendered head through the recorded lens on a pale backing, and the full head with one wider lens per take. All three panels use the original time. When the camera or control samples are sparse, the reviewer interpolates the **pose** and renders the 3D head again. It labels those frames `estimated pose`. Exclude them from measured comparisons. The wide view also reveals regions outside a close-up's sensor. Only the photographed area supplies evidence for those pixels.

### Take the head to an engine

[Export the bound head](ENGINE_EXPORT.md) as one glTF file with its splats, the mesh that carries them and a contract for posing and ray tracing them. A [relightable material](relighting.md) can go along with it.

### Test extra capture coverage

Keep `final/actor.json` as the primary result. The optional [eye and mouth calibration](RAW_VIDEO.md#additional-camera-and-expression-studies) fits a second actor from the same eleven videos. A separate command lets you add upward or sideways gaze evidence, mouth corners and a laughing jaw study when available. Both variants load the original actor and keep their own measurements. Compare them in the same camera before choosing one.

For a completed full-head run, try the [multiview skin calibration](FULL_HEAD.md#optional-multiview-skin-calibration) if turning during a smile produces streaks along the jaw. It builds a separate actor using the original photographs and checkpoint, and also refits joint jaw and smile motion and missing downward gaze diagonals. Test it with the live controls as well as registered playback.

To calibrate how the head moves from a frown through an open grin, how the eyelids approach contact, and how the teeth move inside the mouth, follow [the motion and material passes](FULL_HEAD.md#optional-motion-and-material-passes). The gaze pass also uses an independent diagonal eye movement recording. Each pass keeps the previous actor loadable.
