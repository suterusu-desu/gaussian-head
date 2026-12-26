"""Reconstruct one head in an isolated working directory.

Raw video and generic dependencies suffice. Optional inputs are a registered
neutral geometry guide and additional raw performances. No saved actor is loaded.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .precision import check_glr_file

PRIOR = ("gnm_model", "landmarks", "mesh_tflite", "vertex_groups_dir")
VIDEO = ("horizontal", "vertical", "dynamic_raw", "held_raw")
OPTIONAL = ("gsplat_cuda_dir", "asset_root", "measure_gaze_holds", "normalize_head_frame",
            "full_head", "surface_guide", "supplement", "dense_registration")
RAW = "gaussian_head_actor.raw."
TRAIN = "gaussian_head_actor.volumetric.train"
APPEARANCE_PASSES = ("articulate", "dental", "lens", "light", "surface", "strain", "jaw", "cervical")


def _write(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    tmp.replace(path)


def input_files(config):
    source = Path(config).resolve()
    values = json.loads(source.read_text(encoding="utf-8-sig"))
    unknown = set(values).difference(PRIOR, VIDEO, OPTIONAL)
    if unknown:
        raise ValueError(f"Unexpected raw inputs {sorted(unknown)}")
    root = source.parent / values.get("asset_root", ".")

    def resolve(item, directory=False):
        if not isinstance(item, str) or not item.strip():
            raise ValueError("Supply paths to raw footage and model dependencies")
        p = (root / Path(item).expanduser()).resolve()
        if not (p.is_dir() if directory else p.is_file()):
            raise FileNotFoundError(p)
        return str(p)

    out = {k: resolve(values[k], k.endswith("_dir")) for k in (*PRIOR, *VIDEO[:2])}
    if values.get("gsplat_cuda_dir"):
        out["gsplat_cuda_dir"] = resolve(values["gsplat_cuda_dir"], True)
    for option in ("full_head", "measure_gaze_holds", "normalize_head_frame", "dense_registration"):
        if option in values:
            if type(values[option]) is not bool:
                raise ValueError(f"{option} must be true or false")
            out[option] = values[option]
    for key in ("surface_guide", "supplement"):
        if key in values:
            out[key] = resolve(values[key])
    for k, n in (("dynamic_raw", 5), ("held_raw", 4)):
        if not isinstance(values[k], list) or len(values[k]) != n:
            raise ValueError(f"Expected {n} {k} clips")
        out[k] = [resolve(p) for p in values[k]]
    if len(set([out["horizontal"], out["vertical"], *out["dynamic_raw"], *out["held_raw"]])) != 11:
        raise ValueError("Use distinct clips for all eleven passes")
    return out


def provenance(data):
    files = [
        data["horizontal"],
        data["vertical"],
        *data["dynamic_raw"],
        *data["held_raw"],
        data["gnm_model"],
        data["mesh_tflite"],
        data["landmarks"],
    ]
    files += [data[key] for key in ("surface_guide", "supplement") if key in data]
    files += [str(p) for p in sorted(Path(data["vertex_groups_dir"]).glob("*.npz"))]

    def sha(p):
        with Path(p).open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    return {p: sha(p) for p in files}


def raw_description(data):
    return dict(data, scene_npz="capture/scene.npz", subject="capture/subject.npz")


def initialize(root, data):
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Choose a new output directory for reconstruction: {root}")
    root.mkdir(parents=True, exist_ok=True)
    _write(root / "inputs.json", dict(source=data, sha256=provenance(data)))
    raw = raw_description(data)
    _write(root / "raw.json", raw)
    actor = {k: data[k] for k in ("gnm_model", "vertex_groups_dir", "gsplat_cuda_dir") if k in data}
    actor.update(
        subject=raw["subject"],
        landmarks="capture/glr729_landmarks.npz",
        openxr_map="capture/openxr68_to_gnm383.npz",
        stage2="field/stage2.pt",
        rest_mesh="field/field.npz",
        rest_field="rest/mobile/rest.pt",
    )
    _write(root / "actor.json", actor)


def steps(d):
    g = d["gnm_model"]
    groups = d["vertex_groups_dir"]
    scene = "capture/scene.npz"
    normalize = d.get("normalize_head_frame", False)
    orbit = "capture/neutral.npy"
    base = ["actor.json", scene, orbit]
    tr = ["actor.json", "registered.json"]
    reg = ["capture", "--driver", "poses/tracks.npz"]
    extra = ["--supplement-root", "."] if "supplement" in d else []
    dense = ["--dense"] if d.get("dense_registration") else []
    return {
        "prepare": [RAW + "prepare", "raw.json", "--out", "capture", "--workers", "5"],
        "cameras": [RAW + "orbits", d["horizontal"], d["vertical"], "--out", "cameras", *dense],
        "detect": [RAW + "tracking", "raw.json", "--out", "capture", "--only", "detect", "--workers", "5"],
        "stereo": [RAW + "tracking", "raw.json", "--out", "capture", "--only", "colmap", "--workers", "5", *dense],
        "subject": [
            RAW + "subject",
            g,
            d["landmarks"],
            "cameras/scene.npz" if normalize else scene,
            *(["--normalize-head-frame"] if normalize else []),
            *(["--surface-guide", d["surface_guide"]] if "surface_guide" in d else []),
            "--frames",
            orbit,
            "--mesh-model",
            d["mesh_tflite"],
            "--out",
            "capture",
        ],
        "solve": [RAW + "tracking", "raw.json", "--out", "capture", "--only", "solve", "--workers", "6"],
        "cloud": [RAW + "field", "cloud", *base, "--matte", "capture/training.npy", "--out", "field"],
        "lens": [RAW + "lens", "raw.json", "--out", "capture", "--cloud", "field/cloud.npz"],
        "landmarks": [RAW + "observations", "capture", "--workers", "2" if d.get("full_head") else "1",
                      "--threads", "4" if d.get("full_head") else "8"],
        "timing": [RAW + "measure", "capture", "--only", "timing", "--workers", "5"],
        "observations": [
            RAW + "measure",
            "capture",
            "--only",
            "observations",
            "--gnm-model",
            g,
            "--vertex-groups-dir",
            groups,
        ],
        "attach": [RAW + "field", "attach", *base, "--out", "field", "--captures", "capture",
                   *(["--guided-surface"] if "surface_guide" in d else []),
                   *(["--surface-contact"] if extra else [])],
        "prediction": [RAW + "prediction", "capture", "field/field.npz", "--vertex-groups-dir", groups],
        **({"supplement": [RAW + "supplement", ".", d["supplement"]]} if extra else {}),
        "contact": [RAW + "closure", "actor.json", "capture"],
        "parent": [
            RAW + "field", "parent", "actor.json", "capture", "--out", "field",
            "--predicted", "--measured-closure", "--volume", *extra,
        ],
        "tables": [RAW + "registration", "capture", "--source", "aligned", "--output", "aligned.json"],
        "rest": [TRAIN, "rest", "actor.json", "aligned.json", "--out", "rest", "--angular-epochs", "4"],
        "motion": [
            RAW + "registration",
            "capture",
            "--source",
            "contact",
            "--output",
            "predicted.json",
            "--residual",
            "actor.json",
        ],
        "register": [
            TRAIN,
            "register",
            "actor.json",
            "predicted.json",
            "--flow",
            "capture/motion/start.npy",
            "--render-driver",
            "capture/motion/parent.npz",
            "--out",
            "poses",
        ],
        "registered": [RAW + "registration", *reg, "--output", "registered.json"],
        "response": [TRAIN, "response", *tr, "--rest-tag", "mobile", "--out", "response", *extra],
        "density": [TRAIN, "density", *tr, "--parent", "response/response.pt", "--out", "dense"],
        "refine": [
            TRAIN,
            "refine",
            *tr,
            "--parent",
            "response/response.pt",
            "--dense-dir",
            "dense",
            "--out",
            "refined",
            *extra,
        ],
        "torso": [RAW + "torso", *tr, "--out", "torso.npy"],
        "capture": [RAW + "registration", *reg, "--torso", "torso.npy", "--output", "capture.json"],
        "appearance": [
            RAW + "appearance",
            "actor.json",
            "capture.json",
            "--rest",
            "dense/rest.pt",
            "--parent",
            "refined/response.pt",
            "--out",
            "finish",
        ],
        "controls": [RAW + "controls", "finish/actor.json", "capture.json", "--out", "ready"],
        **{
            name: [RAW + "finish", name, "ready/actor.json", "capture.json", "--out", "combined"]
            for name in ("oral", "wet", "likeness", "combine")
        },
        "refine_eyes": [
            RAW + "eye_motion", "combined/actor.json", "capture.json", "--out",
            "fitted-eyes" if d.get("full_head") else "final",
        ],
        **({"actuation": [RAW + "actuation", "fitted-eyes/actor.json", "--out", "final"]}
           if d.get("full_head") else {}),
        "playback": [RAW + "playback", "final/actor.json", "capture.json", "--out", "playback"],
    }


def appearance_command(full, name):
    """Use the ordinary appearance CLI at one of its checkpoint boundaries."""
    if name not in APPEARANCE_PASSES:
        raise ValueError("Unknown appearance pass")
    index = APPEARANCE_PASSES.index(name)
    command = full[:full.index("--out")]
    if index:
        previous = APPEARANCE_PASSES[index - 1]
        command = [full[0], f"finish-{previous}/actor.json", full[2]]
    output = "finish" if name == APPEARANCE_PASSES[-1] else f"finish-{name}"
    return [*command, "--out", output, "--start", name, "--through", name]


def run(config, root, *, gnm_python=None, start=None, through=None, parent_pass=None, appearance_pass=None):
    d = input_files(config)
    plan = steps(d)
    names = list(plan)
    first = names.index(start) if start else 0
    end = names.index(through) + 1 if through else len(plan)
    if first >= end:
        raise ValueError("Reversed reconstruction stages")
    if parent_pass is not None:
        if parent_pass not in ("binding", "expression") or start != "parent" or through != "parent":
            raise ValueError("Use binding or expression with --start parent --through parent")
        plan["parent"].append("--binding-only" if parent_pass == "binding" else "--resume")
    if appearance_pass is not None:
        if start != "appearance" or through != "appearance":
            raise ValueError("Use --appearance-pass with --start appearance --through appearance")
        plan["appearance"] = appearance_command(plan["appearance"], appearance_pass)
    root = Path(root).resolve()
    if first == 0:
        initialize(root, d)
    else:
        receipt = json.loads((root / "inputs.json").read_text(encoding="utf-8"))
        if receipt["source"] != d or receipt["sha256"] != provenance(d):
            raise ValueError("Inputs changed since the original reconstruction")
        if json.loads((root / "raw.json").read_text(encoding="utf-8")) != raw_description(d):
            raise ValueError("Raw manifest changed since the original reconstruction")
        if first > names.index("landmarks"):
            check_glr_file(root / "capture/glr729_landmarks.npz")
        if "supplement" in d and first > names.index("response"):
            from .supplement import validate

            validate(root, d["supplement"])
    for name in names[first:end]:
        args = plan[name]
        if name == "supplement" and gnm_python:
            args = [*args, "--gnm-python", str(Path(gnm_python).resolve())]
        predict = name in ("landmarks", "prediction")
        engine = Path(gnm_python).resolve() if predict and gnm_python else sys.executable
        cmd = [str(engine), "-B", "-u", "-m", *args]
        env = os.environ.copy()
        if predict:
            env.update(JAX_PLATFORMS="cpu", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
        else:
            serial = name in ("controls", "supplement", "actuation")
            env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1" if serial else "4")
        print("begin", name, flush=True)
        started = time.time()
        process = subprocess.run(cmd, cwd=root, env=env, check=False)
        record = dict(
            stage=name, command=cmd, started=started, seconds=time.time() - started, exit=process.returncode
        )
        with (root / "history.jsonl").open("a", encoding="utf-8") as log:
            print(json.dumps(record), file=log)
        process.check_returncode()
        if name == "cameras" and not d.get("normalize_head_frame"):
            for ext in ("npz", "json"):
                (root / f"cameras/scene.{ext}").replace(root / f"capture/scene.{ext}")
        print("complete", name, round(record["seconds"], 1), flush=True)
