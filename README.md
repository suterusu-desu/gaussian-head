# gaussian-head

Build controllable **GNM v4 heads** from multi-view video on top of [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture). Both tracks share [Google's GNM Head v4](https://github.com/google/GNM) anatomy, controls, and joint hierarchy.

| Track | What it builds | How you run it | Code & guide |
| --- | --- | --- | --- |
| **Volumetric 3DGS head** | Relightable, animatable 3DGS head driven by OpenXR/PCA controls or recorded takes, with live Studio viewer and glTF export | End-to-end video pipeline | [`raw`](gaussian_head/raw), [`volumetric`](gaussian_head/volumetric) · [Walkthrough](docs/WALKTHROUGH.md) |
| **GNM v4 mesh & lookdev suite** | Fitted neutral & posed GNM v4 mesh with SH albedo/take-light separation, optical skin/eye/lip shading, brows/lashes, and Blender assembly | Modular CLI & Python workshop (stage-by-stage) | [`mesh`](gaussian_head/mesh) · [Mesh tools](docs/MESH.md) |

Companion repositories: [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) (cameras & free-space splats) · [gaussian-hair](https://github.com/suterusu-desu/gaussian-hair) (head-agnostic 3DGS-to-strands hair). Export any run's calibrated neutral cameras, splats, and frames for downstream consumers with `gaussian-head export-bundle <run_dir> --out <bundle_dir> --save-frames`.

## Install

Requires Git, [uv](https://docs.astral.sh/uv/), Python 3.12 or newer, and about 1 GB of disk space for the base install. Clone [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) alongside this repository:

```sh
git clone https://github.com/suterusu-desu/gaussian-capture
git clone https://github.com/suterusu-desu/gaussian-head
cd gaussian-head
uv venv --python 3.12
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere), then install:

```sh
uv pip install -e ../gaussian-capture -e ".[dev]"
```

## Building a Head from Video

Follow [the walkthrough](docs/WALKTHROUGH.md). The pipeline takes eleven 24 fps clips of one subject: two resting orbits, five expression/speech performances, and four held poses.

- **How we validated it:** our own builds started from turnaround images of an invented character turned into multi-view turntable and performance video clips with a video model. Real filmed footage has not yet been tested end-to-end. Because control calibration depends on the [length and content of each clip](docs/WALKTHROUGH.md#1-check-your-footage-before-training), footage with different timing needs calibration adjustments.
- **Hardware & OS:** requires an NVIDIA GPU (tested on a 16 GB RTX 5080; minimum VRAM unmeasured), several hours of unattended fitting, and tens of gigabytes of scratch space. Commands in the walkthrough are tested on Windows PowerShell.

## Limits

Full-head builds produce roughly 730,000 Gaussians with zero hairline drift on isolated blinks and live replay in Gaussian Studio. Known limitations: eyelids remain softer than reference frames, eye catchlights grow oversized at extreme upward gaze, tooth edges can soften, and some angles show a thin strip below the neck. We have not yet run all 31 stages in a single uninterrupted clean-install pass. See [docs/RESULTS.md](docs/RESULTS.md) for measured numbers.

## How It Works

1. **Camera registration:** orbit and performance clips are solved into one metric capture frame via [`gaussian-capture`](https://github.com/suterusu-desu/gaussian-capture).
2. **Free-space splat fit:** an unconstrained 3DGS cloud recovers the resting head directly from the photographs.
3. **Surface attachment:** each splat binds to the GNM v4 surface and transports its full 3D covariance with local skin stretch and rotation ([`rig.py`](gaussian_head/rig.py)).
4. **Residual expression response:** a zero-initialized network learns person-specific motion that the generic GNM basis misses without disturbing neutral ([`model.py`](gaussian_head/model.py)).
5. **Eye & dental mechanics:** corneal refraction and rigid upper/lower dental arches preserve optical and anatomical structure ([`optics.py`](gaussian_head/optics.py), `rigidify_arch` in [`rig.py`](gaussian_head/rig.py)).
6. **Disentangled controls:** blink, jaw, smile, and gaze sliders are calibrated from the subject's own takes ([`controls.py`](gaussian_head/controls.py)).
7. **Whole-head verification:** multi-angle uncropped checks audit cranial/hairline stillness and rigid teeth across expressions ([`verify.py`](gaussian_head/verify.py)).

The top-level files above implement the compact core exercised by the CPU smoke test below; full builds run through [`raw`](gaussian_head/raw) and [`volumetric`](gaussian_head/volumetric). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the math.

## Documentation

- **Building:** [walkthrough](docs/WALKTHROUGH.md), [clip protocol](docs/FULL_HEAD.md), [raw pipeline stages](docs/RAW_VIDEO.md), [building gsplat on Windows](docs/WINDOWS_GSPLAT.md)
- **Using:** [Gaussian Studio viewer](docs/VOLUMETRIC_STUDIO.md), [glTF/engine export](docs/ENGINE_EXPORT.md), [relighting](docs/relighting.md), [packaging & replay](docs/RETENTION.md)
- **Refining:** [expressions & throat](docs/performance-controls.md), [wide laughs](docs/joint-effort.md), [teeth & gums](docs/measured-oral.md), [mouth interior](docs/oral-field.md), [eyes](docs/ocular.md), [extreme gaze](docs/measured-gaze.md)
- **Mesh & reference:** [mesh & lookdev tools](docs/MESH.md), [architecture](docs/ARCHITECTURE.md), [results & limits](docs/RESULTS.md), [dataset format](docs/DATASET_AND_TRAINING.md), [volumetric training](docs/VOLUMETRIC_TRAINING.md)

## Quick CPU Install Check

Runs each core step on a small synthetic head on CPU in under two minutes to verify your environment (not representative of real capture quality):

```sh
gaussian-head init-synthetic ../demo --resolution 32
gaussian-head fit ../demo --capture ../demo/data/capture --backend torch --steps 60
gaussian-head train-canonical ../demo --capture ../demo/data/capture --epochs 6 --device cpu
gaussian-head train-response ../demo --capture ../demo/data/capture --canonical ../demo/checkpoints/canonical.pt --steps 40 --with-cornea --with-finish --with-strain --device cpu
gaussian-head calibrate-controls ../demo --fits ../demo/data/capture/gnm_v4_fits.npz --capture ../demo/data/capture
gaussian-head verify ../demo --checkpoint response --render --resolution 64 --device cpu
```

Outputs and verification reports are written to `../demo/reports`.

## Tests

```sh
uv pip install -e ../gaussian-capture -e ".[dev,mesh,ui,review]"
python -m pytest -q
```

Set `CUDA_VISIBLE_DEVICES=-1` to force CPU execution. Keep footage, trained actors, and model weights outside Git.

## Credits

Built on [GNM Head](https://arxiv.org/abs/2607.23687), [GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction), [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079), and [gsplat](https://www.jmlr.org/papers/v26/24-1476.html). Parts of `gaussian_head/mesh` are MIT ports from [Humanoit](https://github.com/azakhary/humanoit).

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
