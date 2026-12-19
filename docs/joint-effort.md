# Extended laugh effort

**Laugh effort** adds an optional manual control to an open smile. Set **Jaw opening** and **Smile** high, then ease **Laugh effort** from zero to one. Blink, squint, nose and gaze remain separate. A negative smile, a closed jaw or an opposing mouth gesture suppresses the extension. Reset the slider to keep the usual smile and speech range.

## Calibrate

Use a directional volumetric actor with its fitted rigid dental arches and coverage profile in `calibration.oral_field`. Finish the other control calibrations first. Run on the same machine and assets as the raw reconstruction with the `raw` and `cuda` extras installed. This calibration uses the CPU implementation of spherical harmonics and an offline NumPy rasterizer.

```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
python -m gaussian_head.raw.joy --actor actor.json --capture capture.json --sweep sweeps/joy --landmarks face_landmarks_detector.tflite --output effort.npz
```

The registered capture supplies the existing actor's jaw poses. Its check rows stay out of the solve. The supplemental sweep needs a neutral hold followed by a broad open laugh, with visible upper and lower teeth. Save a second repetition for evaluation. Use the same landmark topology, pinhole convention and face detector as in the original calibration.

| Sweep file | Required measurements |
| --- | --- |
| `raw.npy` | RGB uint8, shape `(N, 960, 720, 3)` |
| `tracked.npz` | `xy` with 478 two-dimensional landmarks per frame |
| `glr.npz` | `lm` with 729 vertex indices, per-frame `xy`, `sigma` and boolean `ok` |
| `gmr.npz` | Ordered `keyframes`, `gmr` with 383 values per keyframe and one 3×3 `K` |

The fitter reads C-order arrays and defaults to the first half of the sweep. To record another split **before fitting**, put the partition in `scope.json` beside the arrays. For a 240-frame sweep with the first 131 frames admitted, use the following declaration.

```json
{"partition":"0..130 development, 131..239 reserve"}
```

An optional `--stop 131` specifies the exclusive end of the development prefix. It cannot extend the declared split. A malformed split, insufficient holds, missing tooth bands, incompatible anatomy or an existing output path stops the fit.

## Enable on a copy of the actor

Add `"joint_effort": "effort.npz"` to the existing `calibration` object. Relative paths resolve under `asset_root`. Package a fresh bundle if using asset hashes. Keep the actor, observations and archive private. Repeat the calibration after changing the rest field, actions or oral archive.

```python
from gaussian_head.volumetric.stage import VolumetricStage

stage = VolumetricStage("actor-with-effort.json")
rgb = stage.draw(dict(jaw=1.0, smile=1.0, joy=0.9, squint=0.7, nose=0.55))
```

The ordinary stage keeps its original packet and slider set. With calibration enabled, `joy` defaults to zero. Legacy pose vectors and OpenXR reset the extra gains. Use `stage.control` or `stage.prepare` to generate the extended pose.

## What the fit estimates

- A joint solve adjusts the existing expression and jaw variables against the registered lips, chin, cheeks, nose, tongue and relative movement of the two arches. It also checks mesh strain and crown contact.
- Separate corrections guide travel past the incisors and interactions with smile, nose, lateral motion and partial effort. The mixing curves are fixed. The fitted directions belong to this actor.
- A sparse skin correction transports positions and covariances. Local shade and upper-rim color corrections estimate appearance from the exposed holds. The oral field retains ownership of tooth geometry. No source frames are needed for playback.

Compare the reserved take and uncropped renders from multiple views, including the return to rest. Check tooth attachment, residual lip contact, eye closure, side views and displacement over the whole forehead and hair. A frontal aperture match alone cannot validate hidden anatomy, visibility at steep angles or the accuracy of the inferred lighting.
