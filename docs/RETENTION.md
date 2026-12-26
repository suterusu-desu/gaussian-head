# Retaining a calibrated volumetric actor

Use a CUDA build of PyTorch and a compatible gsplat installation. Install the `cuda`, `ui`, and `review` extras for GPU rendering, the [native viewer](VOLUMETRIC_STUDIO.md) and H.264 output. Keep licensed GNM assets, private model weights and all capture data outside version control. Use trusted local inputs.

## Start from the working model

The native commands take a runtime JSON file. Its paths resolve relative to `asset_root` or, if omitted, the manifest directory. Use the actual compatible rest field, parent, subject and calibrated control table. A synthetic fixture or a shorter fit produces a different actor. The example lists the calibration keys supported for a fully configured field. Only supply files corresponding to modules in the checkpoint.

~~~json
{
  "checkpoint": "actor/response.pt",
  "actions": "controller/actions.npz",
  "rest_field": "dense/rest.pt",
  "stage2": "parent/stage2.pt",
  "subject": "parent/subject.npz",
  "rest_mesh": "parent/field.npz",
  "landmarks": "parent/landmarks.npz",
  "openxr_map": "parent/openxr.npz",
  "gnm_model": "dependencies/gnm_head.npz",
  "vertex_groups_dir": "dependencies/vertex_groups",
  "verify_data_hashes": true,
  "calibration": {
    "specular_init": "tables/specular.npz",
    "ocular_rest_light": "tables/light.npz",
    "ocular_sheets": "tables/sheets.npz",
    "ocular_contact": "tables/contact.npz",
    "ocular_domain": "tables/domain.npz",
    "ocular_novelty": "tables/novelty.npz",
    "ocular_pitch": "tables/pitch.npz",
    "enamel_plate": "tables/plate.npz",
    "enamel_dye": "tables/dye.npz",
    "oral_calibration": "tables/oral.npz",
    "skin_recovery": "tables/skin.npz",
    "neck_cast": "tables/cast.npz",
    "mentalis_surface": "tables/surface.npz",
    "torso_refined": "tables/throat.npz",
    "shoulder_refined": "tables/shoulder.npz",
    "skin_relief": "tables/relief.npz"
  }
}
~~~

Optional finishes depend on the same part ordering, units and reference geometry used for calibration. Support for conditioned scleral radiance, tension, mucosa, cheek contact and skin relief is checkpoint driven. A missing required table or incompatible weight layout stops restoration.

## Freeze the approved actor

List the calibration files explicitly before bundling. The command copies data archives to a new private folder, checks the copies, and records hashes for the local GNM model and fitter vertex groups. Licensed model files, compiled CUDA extensions, code, source RGB and track sequences stay separate. A bundle can still contain identifiable likeness data. Keep it private.

~~~powershell
python -m gaussian_head.volumetric.bundle ../private/runtime.json --out ../private/approved
$env:GAUSSIAN_HEAD_GNM_MODEL = "D:/models/v4_0/gnm_head.npz"
$env:GAUSSIAN_HEAD_VERTEX_GROUPS = "D:/models/v4_0/vertex_groups"
gaussian-head-actor volumetric-studio ../private/approved/actor.json --test --out ../private/qt-check
~~~

The destination runtime verifies data hashes on load. Use the same external dependencies. If your gsplat build needs a separate extension directory, set `GSPLAT_CUDA_DIR`. Qualify the copy in a clean process with the original private project absent from the import path.

## Compare a complete capture

Use the registered [capture descriptor](VOLUMETRIC_TRAINING.md). A matched view uses its recorded lens, pose and body motion without the portrait fade. A neutral view has zero expression, centered gaze and no shoulder drive. RGB observations enter the comparison after rendering. A disjoint training split within a previously fitted actor is a regression test. The source may have influenced the original weights or tracking solution.

~~~powershell
gaussian-head-actor volumetric-replay ../private/approved/actor.json ../private/capture.json --out ../private/native --reference ../private/reference.npy
python -m gaussian_head.volumetric.review compare ../private/capture.json ../private/native --out ../private/movies
gaussian-head-actor volumetric-verify ../private/approved/actor.json --out ../private/fixed
python -m gaussian_head.volumetric.review controls ../private/approved/actor.json --out ../private/free
~~~

- The optional reference is an independently rendered uint8 array of shape `(N,720,720,3)`, in the order dynamic takes, sampled stereo sets, neutral orbit. Replay writes `rgb.npy` and `report.json` in a new directory. The default tolerance is zero and failed parity returns status 2. Inspect the camera and drive inputs before changing tolerance.
- Error against source is mean absolute RGB code error over the full raster. Different backgrounds, crops and collar boundaries affect it. Motion error compares signed adjacent-frame changes within each continuous take. Sampled stereo and orbit views have no temporal score. A match to the old renderer cannot establish likeness to the capture.
- Add another replay folder after the first to show candidates alongside the same source frames. Each column keeps the full raster. Stereo sets show samples at the viewing rate, without implying continuous motion.
- The separate fixed-camera audit checks all visible centers in the anatomical band at rest or at the tested pose. It measures compositing contribution, includes entering points, and saves open, half, peak and amplified difference views. Inspect hair coverage, actual lid contact and intentional brow motion visually.
- Independent control films exercise jaw reversal, gaze and orbit without a performance file. Inspect the entire silhouette through the rear and underneath views. Review oral contact, eye highlights and the timing of releases at normal and reduced speed.

For a newly fitted actor keep the original manifest intact. Create a second manifest referencing the new response and the same compatible dependencies, then repeat the replay and control tests. For a base or refined intermediate use `--intermediate path/to/response.pt` with the matching rest field. Intermediates render through their own eager training model without final stage controllers.
