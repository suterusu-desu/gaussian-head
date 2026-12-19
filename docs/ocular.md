# Ocular calibration

The [raw workflow](RAW_VIDEO.md) calls this stage after fitting the oral field. Run it
directly to compare primary capture evidence with extra gaze studies on the same actor.
Use the Python environment containing the volumetric runtime, gsplat and raw dependencies.
The actor can already contain an oral calibration. It must have integrated ocular
radiance and no existing ocular calibration.

## Primary captures

From the reconstruction directory, set `$actor` to the pre-ocular actor JSON and
choose a new private output directory.

```powershell
$actor = ".\specialized\after-oral.json"
python -m gaussian_head.volumetric.ocular --actor $actor --capture .\capture.json --output .\eyes-primary --device cpu
```

The CPU fits corneal photometry and lid support using the registered training rows.
This path never launches the CUDA renderer, including when `--device` is omitted.

## Additional gaze studies

Use a registered `high` or `temple` sweep from the same reconstruction. Leave a
CUDA device visible to the renderer.

```powershell
python -m gaussian_head.volumetric.ocular --actor $actor --capture .\capture.json --output .\eyes-angular --sweeps .\sweeps
```

The CPU checks registration, excludes duplicate and reserved views, fits primary
support and estimates gaze and lid following. It selects up to `--limit` training
cameras per study (default 28). A single CUDA subprocess renders the full native
sensor for each camera and returns sparse eye measurements. The CPU then computes
visibility, fits angular appearance and validates the archive. The renderer reads
the same actor and fitted primary calibration, with the complete commanded pose.
It receives no training or held photographs.

Use `--extract-device cuda:1` to choose a different visible device. With sweeps,
`--device cpu` requires an explicit CUDA `--extract-device`. Fitting always runs on CPU.

## Shared GPU

Both this command and `python -m gaussian_head.raw.specialize` accept
`--extract-wrapper-json` followed by a JSON array of command arguments. For example,
`["gpu-run","--"]` launches the following command only for the render step.

```text
gpu-run -- <python> -m gaussian_head.volumetric.ocular.extract --request <private request.json>
```

Supply your own wrapper that forwards the appended argument list, waits for the child,
releases the device on success or failure, and returns the child's exit status.
No shell expansion is performed. Without the option the same renderer runs directly.

The output directory appears only after validation and contains `ocular.npz` and
`receipt.json`. The latter records the rows used for fitting and the final archive
and rest mesh digests. Temporary render files are discarded. A direct run leaves the
input actor untouched. The raw specialization command attaches the archive to a new
actor JSON under `calibration.ocular`.
