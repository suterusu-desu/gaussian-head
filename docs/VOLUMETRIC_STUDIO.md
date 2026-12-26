# Gaussian Studio

Open the retained volumetric actor in the native Qt viewer. It calls `VolumetricStage` directly for every independent pose and registered camera. It uses the complete field, integrated footprints, the unified torso and the configured semantic controls. The free camera uses portrait presentation mode 3. Matched cameras render the unattenuated field at the capture resolution.

## Launch

Install the `ui` and `cuda` extras in a CUDA-capable environment with the runtime's rasterizer and compiler dependencies. Keep actor files, captures and outputs in a private directory outside the repository.

~~~powershell
gaussian-head-actor volumetric-studio ../private/actor.json
gaussian-head-actor volumetric-studio ../private/actor.json --whole-head
gaussian-head-actor volumetric-studio ../private/actor.json --tracks ../private/capture.json --out ../private/stills
~~~

The first command runs the pose controls and six independent motion studies without opening any capture data. The second adds source comparisons. Choose `--size` from 720, 800, 960 (default), 1080, 1280, 1440, 1600 or 1920 for the square free-camera render. `--no-reuse` disables buffer reuse. `--no-live` disables the accelerated deformation kernels and reuse while keeping the CUDA graph.

## Inspect a pose

- Drag the portrait to orbit. Scroll to zoom. Double-click to recenter or restore the scheduled camera.
- Click a pose to ease into it. The **Face** tab controls both sides. Use **Eyes** for separate left and right controls, relative to the actor. Right-click a slider to restore its default.
- Actors with [extended laugh calibration](joint-effort.md) also show **Laugh effort**. Open the jaw and smile, then raise this slider to add range. The separate **Laugh effort** track holds that expression through a blink, a turn, an opposing gesture and release.
- Press **B** to blink, **R** to reset and **F** to hide the controls. **Save frame** records the last completed Gaussian image at native resolution and its pose as a JSON file. The JSON includes the actor path, checkpoint, actions, source track and hashes of the configuration and explicitly listed calibration files at launch. Keep it private.
- Choose a study at the bottom and press **Space** to play or pause. Use the arrow keys to step or brackets to jump between chapters. Playback requests the most recent pose to keep up with the source clock. Inspect individual frames using single-step or reduce the playback rate.

**ALMA study** runs a 39-second independent performance with a sustained jaw, smile reversal, pucker and gaze sequence. Compare Moving and Fixed to separate facial motion from camera motion. Drag to override the camera while the gesture continues. Double-click to follow the score again. **Jaw held open** isolates jaw and smile articulation.

**Blink sweep** holds each camera through rest, half, peak and release. Press **D** for the open-eye reference, current render and 6× absolute pixel differences. Both views use the same camera and all other controls. Use the independent anatomical displacement checks for 3D motion.

## Inspect registered captures

Press **H** or choose **Inspect whole head** under Camera to see the field without portrait falloff. One wide lens covers the rest volume throughout a turn. **Edge contact** flags measurable opacity in any of the outer four rows or columns. This is also recorded as `edge_alpha` in a saved pose. The lens stays fixed through blinks and expressions. Scrolling returns to portrait framing. A matched camera keeps its original framing until you detach it.

Open a captured take for the square training image on the left and a newly rendered actor on the right. The training image includes background processing. Portrait views also include side padding. **D** shows the 4× absolute RGB difference. Drag during playback to leave the source camera and orbit the fitted 3D pose. The reference and residual hide until you double-click or choose **Match capture**. Use **Live** to return to independent controls.

Studio steps through registered views. The neutral and stereo tracks can skip video exposures. The label and saved `source_video_frame` give the original zero-based frame number when available. `source_index` is the row in the training image array. For all original pixels and times, use the [raw video witness](RAW_VIDEO.md).

A replay or training manifest can also serve as the track descriptor if it includes the take ranges and orbit offset. The viewer can use a smaller descriptor with just the fields below. Paths resolve from the JSON file's directory or its optional `asset_root`.

~~~json
{
  "training_frames": "frames.npy",
  "driver": "tracks.npz",
  "torso": "torso.npy",
  "fps": 24,
  "takes": [
    {"name": "Frontal", "start": 0, "count": 96},
    {"name": "Three-quarter", "start": 96, "count": 120}
  ],
  "scene_npz": "neutral_cameras.npz",
  "orbit_start": 216
}
~~~

- `training_frames` contains square uint8 RGB frames in NHWC order. Take offsets are zero-based. The optional neutral orbit follows the dynamic takes in this array.
- `driver` holds one row per dynamic frame and then any registered stereo views. It supplies expression `e`, gaze `g` (two columns), world-to-camera `W` (4×4) and intrinsics `K` (3×3). Optional `torso` contains six values per driver row.
- Set `orbit_start` and `scene_npz` together to display the neutral orbit. Its cameras use separate `W` and `K` arrays and zero expression and gaze. Neutral frames never consume trailing stereo driver rows.
- For sampled stereo groups, use the training manifest's `held_mattes` array of RGB files and `measure_dir`. The `index` vector in each `held1.npz`, `held2.npz`, etc. selects original image rows in driver order. Stereo views are independent samples. Playback steps through views and conveys no timing between them.

## Offscreen check

~~~powershell
gaussian-head-actor volumetric-studio ../private/actor.json --tracks ../private/capture.json --test --out ../private/window-check
~~~

This exercises the same render thread with real CUDA output, pose interpolation, independent eyes, orbit controls, held jaw, blink references, source selection, frame wrapping, camera detach and relock, difference panels and native export. Each enabled track receives a UI check. The command saves window snapshots in the chosen directory, including source comparisons. Use a fresh directory per run. The default output directory beside the runtime JSON is `studio-test` for tests and `stills` otherwise.

Each `capture-K-frame-I.png` preserves a native, unscaled Gaussian render from the middle of one track. K is the zero-based menu slot, with six independent studies before the source tracks. I is the zero-based position within that track. Run `volumetric-replay` separately to compare every registered frame at native resolution. Passing the window check alone says nothing about whether an actor's motion or appearance is convincing.
