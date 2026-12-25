"""Build an editable head and render recorded studio cameras in isolated Blender."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from ._support.blender_runtime import _JobDirectory, leased_process, studio_executable
from ._support.strand_bridge import forward_hair_env


def similarity(origin):
    """Capture right/down/in in mm to studio forward/right/up in metres."""
    out = np.eye(4)
    out[:3, :3] = np.array([[0, 0, -1], [1, 0, 0], [0, -1, 0]]) * 0.001
    out[:3, 3] = -out[:3, :3] @ np.asarray(origin)
    return out


def pinhole(extrinsic, intrinsic, origin, pixels):
    """Square, undistorted sensor with +Z forward and millimetre translations.

    Pixel coordinates are measured from the top left image corner. Pass the
    same capture-space origin used for the mesh similarity. Keep principal
    point offsets in fractions of image width so resolution changes preserve
    framing. The target is on the axis at the distance of the mesh origin.
    """
    w, k, o = (np.asarray(a, float) for a in (extrinsic, intrinsic, origin))
    if (
        w.shape != (4, 4)
        or k.shape != (3, 3)
        or o.shape != (3,)
        or not np.isfinite(w).all()
        or not np.isfinite(k).all()
        or not np.isfinite(o).all()
        or not np.allclose(w[3], [0, 0, 0, 1])
        or not np.allclose(k[2], [0, 0, 1])
        or not np.allclose(k[:2, :2], np.eye(2) * k[0, 0], rtol=1e-6)
        or k[0, 0] <= 0
        or not np.isfinite(pixels)
        or pixels <= 0
    ):
        raise ValueError("Invalid square pinhole calibration")
    convention = np.diag([1.0, -1.0, -1.0])
    frame = convention @ w[:3, :3] @ convention
    at_origin = w[:3, :3] @ o + w[:3, 3]
    distance = float(at_origin[2] * 0.001)
    center = -frame.T @ (convention @ [*at_origin[:2], 0.0]) * 0.001
    record = {
        "frame": frame.tolist(),
        "center": center.tolist(),
        "span": float(pixels * distance / k[0, 0]),
        "distance": distance,
        "shift": ((k[:2, 2] / pixels - 0.5) * [-1, 1]).tolist(),
    }
    camera_matrix(record)
    return record


def camera_matrix(projection):
    angle = np.asarray(projection["frame"], float)
    center = np.asarray(projection["center"], float)
    if (
        angle.shape != (3, 3)
        or center.shape != (3,)
        or not np.isfinite(center).all()
        or not np.allclose(angle.T @ angle, np.eye(3), atol=1e-6)
        or np.linalg.det(angle) < 0.999
        or not 0.02 <= projection["span"] <= 3
    ):
        raise ValueError("Invalid camera projection")
    distance = projection.get("distance", 1.0)
    shift = np.asarray(projection.get("shift", [0, 0]))
    if (
        ("distance" in projection) != ("shift" in projection)
        or shift.shape != (2,)
        or shift.dtype.kind not in "fiu"
        or not np.isfinite(shift).all()
        or np.any(np.abs(shift) > 1)
        or not isinstance(distance, (int, float))
        or not 0.01 < distance < 100
        or (
            "distance" in projection
            and not 1 <= 36 * distance / projection["span"] <= 5000
        )
    ):
        raise ValueError("Invalid perspective parameters")
    frame = angle[:, [2, 0, 1]]
    matrix = np.eye(4)
    matrix[:3, :3] = frame.T
    matrix[:3, 3] = center[[2, 0, 1]] + frame[2] * distance
    return matrix


def profile(yaw, span=0.325, center=(0, -0.024, -0.068)):
    a = np.deg2rad(yaw)
    c, s = np.cos(a), np.sin(a)
    return {
        "span": span,
        "center": list(center),
        "frame": [[c, 0, -s], [0.0, 1.0, 0.0], [s, 0.0, c]],
    }


def optical_aperture(local_mm, radius_mm):
    """The transmissive dome ends just outside the measured limbus."""
    from .surface import dome_transmission

    distance = np.linalg.norm(local_mm[:, 1:], axis=1)
    return dome_transmission(distance, local_mm[:, 0], radius_mm)


def run(task, *, gpu=False, timeout=1200):
    """Build/reopen without a GPU claim. Lease only the real OptiX process."""
    dest = Path(task["output"])
    dest.mkdir(exist_ok=True, parents=True)
    with _JobDirectory(prefix="blender-", dir=dest) as tmp:
        env = os.environ.copy()
        for name in (
            "PYTHONPATH",
            "PYTHONHOME",
            "GAUSSIAN_HEAD_LEASED_CHILD",
            "WORKBENCH_LEASED_CHILD",
        ):
            env.pop(name, None)
        for name in ("CONFIG", "DATAFILES", "EXTENSIONS", "RESOURCES", "SCRIPTS"):
            loc = Path(tmp) / name
            loc.mkdir()
            env["BLENDER_USER_" + name] = str(loc)
        forward_hair_env(env)
        env.update(
            GAUSSIAN_HEAD_CYCLES_DEVICE="optix" if gpu else "cpu",
            WORKBENCH_CYCLES_DEVICE="optix" if gpu else "cpu",
            PYTHONNOUSERSITE="1",
            PYTHONDONTWRITEBYTECODE="1",
            TEMP=tmp,
            TMP=tmp,
        )
        if not gpu:
            env["CUDA_VISIBLE_DEVICES"] = "-1"
        job = Path(tmp) / "job.json"
        if task["operation"] == "assemble":
            from ._support.optics import cap_normals
            from .iris import optical_frame
            from .provenance import digest, inputs
            from .surface import wet_markers

            task["inputs"] = inputs(
                task["surface"],
                task["textures"],
                task["fibers"],
                task["groom"],
                task["poses"],
            )

            with np.load(
                Path(task["surface"]) / "neutral.npz", allow_pickle=False
            ) as z:
                pos = z["vertices"]
                tile = np.zeros(len(pos), "i4")
                tile[z["quads"]] = z["quad_udim_tiles"][:, None]
                pupil = z["groups"][list(z["group_names"]).index("pupils")] > 0.6
                cornea = z["groups"][list(z["group_names"]).index("corneas")]
            v = pos @ similarity([0, 0, 0])[:3, :3].T
            ideal = np.zeros_like(v)
            rise = np.zeros(len(v))
            lens = np.ones(len(v))
            chart = json.loads(
                (Path(task["textures"]) / "atlas.json").read_text(encoding="utf8")
            )
            film = chart.get("surface_film")
            if film is not None:
                if (
                    task["inputs"].get("film.npz") != film["sha256"]
                    or task["inputs"]["neutral.npz"] != film["neutral_sha256"]
                ):
                    raise ValueError("Surface film belongs to another atlas or bind")
                task["surface_film"] = True
            elif "film.npz" in task["inputs"]:
                raise ValueError("Undeclared surface film")
            for k in (1003, 1005):
                eye = tile == k
                origin, frame = optical_frame(
                    v[pupil & (tile == k - 1)],
                    v[eye & (cornea < 0.02)],
                    np.array([0, 1, 0]),
                    markers=wet_markers(v, tile, k),
                )
                # cap_normals uses local +X forward. Marker space follows gaze.
                basis = np.array([frame[2], frame[0], -frame[1]])
                local = (v[eye] - origin) @ basis.T
                if chart.get("sclera_coat"):
                    lens[eye] = optical_aperture(
                        local * 1000, chart["eyes"][str(k - 1)]["radius_mm"]
                    )
                direction, rise[eye] = cap_normals(local, [local])
                ideal[eye] = direction @ basis
            film = (tile == 1003) | (tile == 1005)
            np.savez(
                Path(tmp) / "optics.npz", ideal=ideal[film], rise=rise[film], lens=lens
            )
            from .deform import recorded_mix

            task["weights"] = {}
            if "skin-motion.npz" in task["inputs"]:
                from .skin_motion import load

                motion = load(
                    Path(task["surface"]) / "skin-motion.npz",
                    task["inputs"],
                    task["poses"],
                    len(pos),
                )
                task["weights"] = motion.weights
            else:
                for pose in task["poses"]:
                    receipt = Path(task["surface"]) / "poses" / (pose + ".json")
                    meta = {}
                    if pose.startswith("steer_"):
                        meta = json.loads(receipt.read_text(encoding="utf8"))
                        if digest(receipt.with_suffix(".npz")) != meta["sha256"]:
                            raise ValueError("Stale tongue pose")
                    task["weights"][pose] = recorded_mix(pose, meta)
            task["optics"] = str(Path(tmp) / "optics.npz")
        job.write_text(json.dumps(task, allow_nan=False), encoding="utf8")
        cmd = [
            studio_executable(),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-t",
            str(task.get("threads", 6)),
            "--python-exit-code",
            "1",
            "--python",
            str(Path(__file__).with_name("native.py")),
            "--",
            str(job),
        ]
        log = dest / (task["operation"] + "-" + str(time.time_ns()) + ".log")
        print(log, flush=True)
        with log.open("wb") as stream:
            options = {
                "env": env,
                "stdout": stream,
                "stderr": subprocess.STDOUT,
                "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
            }
            with leased_process(cmd, options, gpu=gpu) as proc:
                result = proc.wait(timeout=timeout)
        if result:
            raise RuntimeError(log.read_text(encoding="utf8", errors="replace")[-2800:])


def render(args):
    base = json.loads(args.studio.read_text(encoding="utf8"))
    cameras = base["cameras"]
    cameras["strict-left"] = profile(90)
    cameras["strict-right"] = profile(-90)
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=True)
    plan = {
        "output": str(target),
        "blend": str(args.blend.resolve()),
        "exposure": base["exposure"],
        "cameras": cameras,
        "operation": args.operation,
    }
    if args.operation == "assemble":
        plan.update(
            {
                k: str(getattr(args, k).resolve())
                for k in ("surface", "textures", "fibers", "groom")
            }
        )
        plan["poses"] = sorted(p.stem for p in (args.surface / "poses").glob("*.npz"))
        if args.motion:
            import csv

            with args.motion.open(encoding="utf8", newline="") as stream:
                plan["timeline"] = [
                    (row["clip"], Path(row["cage"]).stem)
                    for row in csv.DictReader(stream)
                ]
            if not plan["timeline"] or any(
                k not in plan["poses"] for _, k in plan["timeline"]
            ):
                raise ValueError("Timeline refers to unqualified pose")
    elif args.operation == "render":
        if not 128 <= args.size <= 8192 or not 1 <= args.samples <= 4096:
            raise ValueError("Invalid sensor size or sample count")
        if not all(v in cameras for v in args.shots) or any(
            not p.replace("_", "").isalnum() for p in args.poses
        ):
            raise ValueError("Invalid view or pose")
        if args.crop:
            x0, y0, x1, y1 = args.crop
            if not (0 <= x0 < x1 <= args.size and 0 <= y0 < y1 <= args.size):
                raise ValueError("Crop must be inside the full sensor")
        plan.update(
            poses=args.poses,
            shots=args.shots,
            size=args.size,
            samples=args.samples,
            seed=args.seed,
            lighting=args.lighting,
            denoise=args.denoise,
            scalp=args.scalp,
            crop=args.crop,
            threads=args.threads,
            passes=args.passes,
        )
    use_gpu = args.operation == "render" and args.device == "optix"
    timeout = getattr(args, "timeout_seconds", None)
    if timeout is not None and timeout < 1:
        raise ValueError("Timeout must be positive")
    if args.operation == "render" and not use_gpu and timeout is None:
        # Full-sensor reference shots can take more than twenty minutes
        # each on CPU. No lease is held for this path.
        timeout = (
            7200
            * len(args.shots)
            * len(args.poses)
            * (2 if args.lighting == "pair" else 1)
        )
    run(plan, gpu=use_gpu, timeout=timeout or 1200)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("studio", type=Path)
    p.add_argument("blend", type=Path)
    p.add_argument("output", type=Path)
    sp = p.add_subparsers(dest="operation", required=True)
    assemble = sp.add_parser("assemble")
    for arg in ("surface", "textures", "fibers", "groom"):
        assemble.add_argument(arg, type=Path)
    assemble.add_argument("--motion", type=Path)
    sp.add_parser("verify")
    shoot = sp.add_parser("render")
    shoot.add_argument("--shots", nargs="+", default=["front"])
    shoot.add_argument("--poses", nargs="+", default=["neutral"])
    shoot.add_argument("--size", type=int, default=4096)
    shoot.add_argument("--samples", type=int, default=192)
    shoot.add_argument("--seed", type=int, default=0)
    shoot.add_argument("--threads", type=int, default=6)
    shoot.add_argument(
        "--timeout-seconds", type=int, help="Worker wall time for this batch"
    )
    shoot.add_argument(
        "--crop", nargs=4, type=int, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM")
    )
    shoot.add_argument("--denoise", action="store_true")
    shoot.add_argument("--scalp", action=argparse.BooleanOptionalAction, default=True)
    shoot.add_argument("--device", choices=("cpu", "optix"), default="cpu")
    shoot.add_argument(
        "--lighting",
        choices=("studio", "portrait", "daylight", "window", "left", "right", "pair"),
        default="studio",
    )
    shoot.add_argument("--passes", action="store_true")
    render(p.parse_args())
