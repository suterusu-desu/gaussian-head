# Gaussian Head

Build controllable **GNM v4 heads** — both **relightable volumetric 3DGS faces** (`gaussian_head.volumetric`) and **fitted GNM v4 meshes with optical skin/eye/lip lookdev and refitted expressions** (`gaussian_head.mesh`) — on top of [`gaussian-capture`](https://github.com/suterusu-desu/gaussian-capture) calibrated multi-view `splat-bundle` reconstructions. [Google GNM Head v4 and GNM Prediction](https://github.com/google/GNM) supply anatomy and offline motion estimates. The native CUDA renderer drives the trained head from controls or a registered performance.

**Start here for raw video.** This walkthrough ends with a head you can orbit, pose and compare with the original footage in [Gaussian Studio](docs/VOLUMETRIC_STUDIO.md). The repository includes the pipeline and synthetic tests. Supply your own clips and the public models below. No previous actor, fitted cameras or subject checkpoint is required.

Already have a build? [Open and validate it](#5-open-and-validate-the-head). For a CPU-only software check, [run the synthetic example](#cpu-smoke-test).

**Recording new footage?** Follow the [full-head protocol](docs/FULL_HEAD.md). Keep the crown, fringe, ears and neck visible in all eleven takes. The example below enables this mode. To follow the guided R29 build, also supply a corresponding GNM neutral surface and extra expression sweeps. Either option works independently.

## 1. Check your footage before training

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

Before capturing another person, review the [capture protocol](docs/RAW_VIDEO.md#inputs), [pose windows](gaussian_head/volumetric/train/calibrate_controls.py) and [tracking crop assumptions](gaussian_head/raw/tracking.py). For existing footage with other timing or framing, adapt the calibration and tracking code first. This release targets this specific sequence.

## 2. Set up the two Python environments

The commands below use **PowerShell on Windows** from the repository root, [uv](https://docs.astral.sh/uv/), Git and an NVIDIA GPU. Use a fresh shell and a short, private working path outside the checkout. The example puts the clips, environments and results beside the repository. Run the setup blocks in order. If a command fails, fix it before continuing.

The reference machine had a 16 GB RTX 5080. Budget several hours for fitting and tens of GiB of free space for the environments, model cache, intermediate fields and review arrays. On one mixed square and portrait capture, the first nine stages through `observations` took about 71 minutes. The 729-point GLR ViT-Large landmark pass with one refinement took 55 of those minutes. The subsequent GMR and tracking solve took a further 41 minutes. Both run on CPU. We haven't measured a minimum VRAM requirement.

```powershell
$work = Join-Path (Split-Path -Parent (Get-Location).Path) "head-work"
New-Item -ItemType Directory -Force -Path "$work\video" | Out-Null
$py = "$work\render\Scripts\python.exe"
$gh = "$work\render\Scripts\gaussian-head.exe"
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

The example uses [CUDA 13.0 PyTorch wheels](https://pytorch.org/get-started/previous-versions/) and [gsplat 1.5.3](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3). Installing the Python packages alone can leave the CUDA extension unbuilt. **For the Windows configuration above, follow the [tested MSVC build](docs/WINDOWS_GSPLAT.md) before continuing** unless you already have a matching binary. The reference system used Visual Studio 2022 Build Tools, the Windows SDK and CUDA Toolkit 13.3.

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

Run this once. It writes `footage.json` without overwriting an existing manifest. To keep your own filenames, edit its video paths before starting. Paths are relative to the manifest unless absolute. For the older, fixed-timing protocol, remove `full_head` and follow the [original capture windows](docs/RAW_VIDEO.md#inputs).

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

The [raw runner](gaussian_head/raw/pipeline.py) records completed subprocesses, elapsed seconds and exit codes in `history.jsonl`. The last line describes the last **finished** subprocess. Look for `begin` and `complete` in the console to identify the current stage.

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
- **An interrupted stage left files behind.** Preserve partial output before retrying that stage with `--start STAGE`. To continue past a successful stage, start at the next one. Keep the original paths and input hashes. Use the names in the [stage list](docs/RAW_VIDEO.md#build-and-inspect) for recovery. `gaussian-head volumetric-stages` prints ten broader research categories.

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
- Replay writes `rgb.npy` and `report.json` in a fresh output folder. Allow about 2.54 GiB for 1,752 RGB frames. Use [lossless reference comparison](docs/RETENTION.md) only when the source rows, poses and cameras match.

### Review every original frame

For the full 108 seconds of video, use a new cache directory. Allow about 13 GiB for the uncompressed render arrays. The first command needs the GPU. The second uses the CPU and checks the original video hashes.

```powershell
& $py -m gaussian_head.volumetric.witness render $actor $registered "$run\witness"
& $py -m gaussian_head.volumetric.witness film "$run\witness" "$run\raw.json" "$run\full-head.mp4"
```

Watch at 24 fps. Each frame shows the original exposure, the rendered head through the recorded lens on a pale backing, and the full head with one wider lens per take. All three panels use the original time. When the camera or control samples are sparse, the reviewer interpolates the **pose** and renders the 3D head again. It labels those frames `estimated pose`. Exclude them from measured comparisons. The wide view also reveals regions outside a close-up's sensor. Only the photographed area supplies evidence for those pixels.

### Take the head to an engine

[Export the bound head](docs/ENGINE_EXPORT.md) as one glTF file with its splats, the mesh that carries them and a contract for posing and ray tracing them. A [relightable material](docs/relighting.md) can go along with it.

### Test extra capture coverage

Keep `final/actor.json` as the primary result. The optional [eye and mouth calibration](docs/RAW_VIDEO.md#additional-camera-and-expression-studies) fits a second actor from the same eleven videos. A separate command lets you add upward or sideways gaze evidence, mouth corners and a laughing jaw study when available. Both variants load the original actor and keep their own measurements. Compare them in the same camera before choosing one.

For a completed full-head run, try the [multiview skin calibration](docs/FULL_HEAD.md#optional-multiview-skin-calibration) if turning during a smile produces streaks along the jaw. It builds a separate actor using the original photographs and checkpoint, and also refits joint jaw and smile motion and missing downward gaze diagonals. Test it with the live controls as well as registered playback.

To calibrate how the head moves from a frown through an open grin, how the eyelids approach contact, and how the teeth move inside the mouth, follow [the motion and material passes](docs/FULL_HEAD.md#optional-motion-and-material-passes). The gaze pass also uses an independent diagonal eye movement recording. Each pass keeps the previous actor loadable.

## What has been reproduced

**R32 upper-face motion.** A separate 12-second full-head take calibrated brow lift, frown, lid opening, cheek motion and expression creases on the R31 actor. We repeated the calibration and verified all 35 asset hashes. The paired full-head comparison spans all 288 source frames. At matched cameras the raised-brow eyes stay clearer, and 2,760 frames of three control sequences without brow or widening input matched the previous renders byte for byte. A pure blink produced zero measured motion in the visible hairline band. Crease brightness, extreme gaze and side views still need visual review. This is an optional live control pass. Existing raw PCA replays keep their original behaviour. See [how to record and fit the extra take](docs/FULL_HEAD.md#measure-brow-lid-and-cheek-motion) and [export the actual evaluated motion](docs/FULL_HEAD.md#export-matched-controls-for-a-mesh-fit).

**R31 motion and surface calibration.** Starting from the multiview refinement of the guided R29 build, we ran the motion and material passes through the upper lip fold, bundled the actor and replayed 2,592 full-head frames at their original sensor scale. With a fixed camera, visible hairline displacement during an isolated blink stayed below 0.01 pixel. A separate brow lift moved the same area by 2.09 pixels. These results cover a staged calibration of an existing reconstruction. The extra profile controls need their own input signals. Check the far eye, wide-eyed brow raises, the jaw-to-throat transition and the open collar from both sides. See [the capture requirements](docs/FULL_HEAD.md#record-the-core-takes) and [how to export matched poses](docs/FULL_HEAD.md#export-matched-controls-for-a-mesh-fit).

**R29 guided full-head build.** A staged reconstruction used eleven complete videos, a fixed neutral guide derived from earlier work and 21 additional studies. It produced a live 728,366-Gaussian actor. The run registered 361 neutral views, 1,152 performance frames and 266 views of held poses. All 815 accepted extra training views contributed to the response fit or refinement. None of the 277 reserved extra views entered those draws. See the [R29 inputs and verification limits](docs/FULL_HEAD.md#guided-r29-run).

**Core-only evidence.** The earlier eleven-video ViT-Large run reached a 730,719-Gaussian intermediate field. It used different footage. The eleven core takes of R29 provide the required expression examples, but the guided result does not establish the quality of an eleven-video-only rebuild. To recover the R28r code and its matching instructions, use revision `3f070d2`.

**R28r reference.** The following results describe the earlier pipeline and its original capture set.

One private eleven-clip build recovered 361 neutral views, 1,152 performance frames and 239 held views. It produced a 769,456-Gaussian actor with live controls. The build ran in stages during development. Later fits reused verified intermediate outputs from those clips. A separate installed-package run reached `observations` in one invocation. We have yet to verify all 31 stages in a single uninterrupted run from a clean install.

In a fresh setup using the instructions above, the decoded training, neutral and held arrays matched the previous run byte for byte. The new Windows extension rendered the existing actor, passed the blink audit and replayed all 1,752 registered views.

Treat the counts as reference points. Camera solutions, accepted held views and GPU training can vary. The reference build still showed softer eyelids, oversized reflections at high gaze, uneven tooth edges and a strip below the neck in some matched views. A passing blink check or a low average image error cannot establish visual parity.

## CPU smoke test

<details>
<summary>Exercise a small synthetic project without footage, a GPU or GNM downloads</summary>

Use a fresh `../demo-project` path. This checks the basic CLI, a small fitting and training loop, verification and headless Studio startup. `doctor` can report that CUDA or the interactive UI is unavailable in this environment. The demo checkpoints use the synthetic project format. Use the raw runner above for a full volumetric actor.

```powershell
uv venv --no-project --python 3.12 ..\head-demo-env
$demo = "..\head-demo-env\Scripts\gaussian-head.exe"
uv pip install --python ..\head-demo-env\Scripts\python.exe -e "..\gaussian-capture" -e ".[dev]"
& $demo doctor
& $demo init-synthetic ../demo-project --resolution 32
& $demo fit ../demo-project --capture ../demo-project/data/capture --backend torch --steps 60
& $demo train-canonical ../demo-project --capture ../demo-project/data/capture --epochs 6 --device cpu
& $demo train-response ../demo-project --capture ../demo-project/data/capture --canonical ../demo-project/checkpoints/canonical.pt --steps 40 --with-cornea --with-finish --with-strain --device cpu
& $demo calibrate-controls ../demo-project --fits ../demo-project/data/capture/gnm_v4_fits.npz --capture ../demo-project/data/capture
& $demo verify ../demo-project --checkpoint response --render --resolution 64 --device cpu
& $demo studio ../demo-project --checkpoint response --test
```

</details>

## Development

For the repository tests, use a development environment at the repository root. Restore GPU visibility before returning to training.

```powershell
uv venv --no-project --python 3.12 ..\head-tests
$testPy = "..\head-tests\Scripts\python.exe"
uv pip install --python $testPy -e "..\gaussian-capture" -e ".[dev,ui,review]"
$previous = $env:CUDA_VISIBLE_DEVICES
try {
    $env:CUDA_VISIBLE_DEVICES = "-1"
    & $testPy -m pytest -q
} finally {
    $env:CUDA_VISIBLE_DEVICES = $previous
}
uv build
```

## Further reading

- [Raw video and model inputs](docs/RAW_VIDEO.md) · [Raw reconstruction source](gaussian_head/raw/)
- [Studio controls](docs/VOLUMETRIC_STUDIO.md) · [Replay and packaging](docs/RETENTION.md)
- [Training from registered observations](docs/VOLUMETRIC_TRAINING.md) · [Basic dataset and standalone fitting](docs/DATASET_AND_TRAINING.md)
- [Architecture](docs/ARCHITECTURE.md) · [Volumetric runtime](gaussian_head/volumetric/) · [Tests](tests/)

Research references include [GNM Head](https://arxiv.org/abs/2607.23687), [GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction), [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079), [GaussianAvatars](https://arxiv.org/abs/2312.02069), [SurFhead](https://arxiv.org/abs/2410.11682) and [gsplat](https://www.jmlr.org/papers/v26/24-1476.html).

The source is [MIT licensed](LICENSE). See [third-party notices](THIRD_PARTY_NOTICES.md) for external dependencies. Keep footage, model weights, generated actors and review media outside Git.
