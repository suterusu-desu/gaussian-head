# gaussian-head-actor

Build a constrained, relightable, animatable **3D Gaussian head actor** bound onto a [Google GNM v4](https://github.com/google/GNM) head, with live Studio playback and `KHR_gaussian_splatting` glTF / 3DGRUT PLY export.

`gaussian-head-actor` is the volumetric 3DGS head actor layer in our modular four-repository stack:

```text
gaussian-capture    ──►  calibrated cameras + unconstrained 3DGS splat (`splat-bundle`)
                                │
                                ▼
gaussian-gnm-fit    ──►  shaped GNM v4 mesh + unbroken rig + lookdev
                         ├──► gaussian-head-actor  (this repo: constrained, relightable 3DGS head actor)
                         └──► gaussian-hair-groom  (head-agnostic 3DGS-to-strands hair groom)
```

Companion repositories: [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) · [gaussian-gnm-fit](https://github.com/suterusu-desu/gaussian-gnm-fit) · [gaussian-hair-groom](https://github.com/suterusu-desu/gaussian-hair-groom). Export any run's calibrated neutral cameras, splats, and frames as a `splat-bundle` with `gaussian-head-actor export-bundle <run_dir> --out <bundle_dir> --save-frames`.

## Install

Requires Git, [uv](https://docs.astral.sh/uv/), Python 3.12 or newer, and about 1 GB of disk space for the base install. Clone [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture) alongside this repository:

```sh
git clone https://github.com/suterusu-desu/gaussian-capture
git clone https://github.com/suterusu-desu/gaussian-head-actor
cd gaussian-head-actor
uv venv --python 3.12
```

Activate the environment (`.venv\Scripts\activate` on Windows or `source .venv/bin/activate` elsewhere), then install:

```sh
uv pip install -e ../gaussian-capture -e ".[dev]"
```

*(Legacy `gaussian_head` imports and the `gaussian-head` CLI name are kept as zero-warning compatibility aliases.)*

## Building a Head Actor from Video

Follow [the walkthrough](docs/WALKTHROUGH.md). The pipeline takes eleven 24 fps clips of one subject: two resting orbits, five expression/speech performances, and four held poses.

- **How we validated it:** our own builds started from turnaround images of an invented character turned into multi-view turntable and performance video clips with a video model. Real filmed footage has not yet been tested end-to-end. Because control calibration depends on the [length and content of each clip](docs/WALKTHROUGH.md#1-check-your-footage-before-training), footage with different timing needs calibration adjustments.
- **Hardware & OS:** requires an NVIDIA GPU (tested on a 16 GB RTX 5080 and cloud A100; minimum VRAM unmeasured), several hours of unattended fitting, and tens of gigabytes of scratch space. Commands in the walkthrough are tested on Windows PowerShell.

## Limits

Full-head builds produce roughly 500k–730k Gaussians with zero hairline drift on isolated blinks and live replay in Gaussian Studio. Known limitations: eyelids remain softer than reference frames, eye catchlights grow oversized at extreme upward gaze, tooth edges can soften, and some angles show a thin strip below the neck. We have not yet run all stages in a single uninterrupted clean-install pass. See [docs/RESULTS.md](docs/RESULTS.md) for measured numbers.

## How It Works

1. **Camera registration:** orbit and performance clips are solved into one metric capture frame via [`gaussian-capture`](https://github.com/suterusu-desu/gaussian-capture).
2. **Free-space splat fit:** an unconstrained 3DGS cloud recovers the resting head directly from the photographs.
3. **Surface attachment:** each splat binds to the shaped GNM v4 surface and transports its full 3D covariance with local skin stretch and rotation ([`rig.py`](gaussian_head_actor/rig.py)).
4. **Residual expression response:** a zero-initialized network learns person-specific motion that the generic GNM basis misses without disturbing neutral ([`model.py`](gaussian_head_actor/model.py)).
5. **Eye & dental mechanics:** corneal refraction and rigid upper/lower dental arches preserve optical and anatomical structure ([`optics.py`](gaussian_head_actor/optics.py), `rigidify_arch` in [`rig.py`](gaussian_head_actor/rig.py)).
6. **Relighting & material separation:** separates linear albedo, roughness, coat, scatter, and normals from studio light ([`relight`](gaussian_head_actor/volumetric/relight/fit.py)).
7. **Disentangled controls & verification:** blink, jaw, smile, and gaze sliders are calibrated from takes and audited across uncropped whole-head frames ([`controls.py`](gaussian_head_actor/controls.py), [`verify.py`](gaussian_head_actor/verify.py)).

The top-level files above implement the compact core exercised by the CPU smoke test below; full builds run through [`raw`](gaussian_head_actor/raw) and [`volumetric`](gaussian_head_actor/volumetric). See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the math.

## Documentation

- **Building:** [walkthrough](docs/WALKTHROUGH.md), [clip protocol](docs/FULL_HEAD.md), [raw pipeline stages](docs/RAW_VIDEO.md), [building gsplat on Windows](docs/WINDOWS_GSPLAT.md)
- **Using:** [Gaussian Studio viewer](docs/VOLUMETRIC_STUDIO.md), [glTF/engine export](docs/ENGINE_EXPORT.md), [relighting](docs/relighting.md), [packaging & replay](docs/RETENTION.md)
- **Refining:** [expressions & throat](docs/performance-controls.md), [wide laughs](docs/joint-effort.md), [teeth & gums](docs/measured-oral.md), [mouth interior](docs/oral-field.md), [eyes](docs/ocular.md), [extreme gaze](docs/measured-gaze.md)
- **Reference:** [architecture](docs/ARCHITECTURE.md), [results & limits](docs/RESULTS.md), [dataset format](docs/DATASET_AND_TRAINING.md), [volumetric training](docs/VOLUMETRIC_TRAINING.md)

## Quick CPU Install Check

Runs each core step on a small synthetic head on CPU in under two minutes to verify your environment (not representative of real capture quality):

```sh
gaussian-head-actor init-synthetic ../demo --resolution 32
gaussian-head-actor fit ../demo --capture ../demo/data/capture --backend torch --steps 60
gaussian-head-actor train-canonical ../demo --capture ../demo/data/capture --epochs 6 --device cpu
gaussian-head-actor train-response ../demo --capture ../demo/data/capture --canonical ../demo/checkpoints/canonical.pt --steps 40 --with-cornea --with-finish --with-strain --device cpu
gaussian-head-actor calibrate-controls ../demo --fits ../demo/data/capture/gnm_v4_fits.npz --capture ../demo/data/capture
gaussian-head-actor verify ../demo --checkpoint response --render --resolution 64 --device cpu
```

Outputs and verification reports are written to `../demo/reports`.

## Tests

```sh
uv pip install -e ../gaussian-capture -e ".[dev,ui,review]"
python -m pytest -q
```

Set `CUDA_VISIBLE_DEVICES=-1` to force CPU execution. Keep footage, trained actors, and model weights outside Git.

## Credits

Built on [GNM Head](https://arxiv.org/abs/2607.23687), [GNM Prediction](https://github.com/google/GNM/tree/main/gnm/prediction), [3D Gaussian Splatting](https://arxiv.org/abs/2308.04079), [gsplat](https://www.jmlr.org/papers/v26/24-1476.html), and [gaussian-capture](https://github.com/suterusu-desu/gaussian-capture).

[MIT license](LICENSE) · [Third-party notices](THIRD_PARTY_NOTICES.md)
