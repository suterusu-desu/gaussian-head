"""Isolated Blender jobs and bounded persistent studio batches."""

import json
import math
import os
import shutil
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory


class _JobDirectory(TemporaryDirectory):
    """Allow Windows to release the child process's working directory on exit."""

    def cleanup(self):
        import time

        for delay in (0.02, 0.05, 0.1, 0.2, 0.4, 0.8):
            try:
                return super().cleanup()
            except PermissionError as exc:
                if getattr(exc, "winerror", None) != 32 or exc.filename != self.name:
                    raise
                time.sleep(delay)
        super().cleanup()


def executable():
    override = os.environ.get("GAUSSIAN_HEAD_BLENDER") or os.environ.get(
        "MODELING_BLENDER"
    )
    if override:
        return str(Path(override).resolve(strict=True))
    found = shutil.which("blender")
    if found:
        return found
    base = (
        Path(os.environ.get("ProgramFiles", "C:/Program Files")) / "Blender Foundation"
    )
    paths = sorted(base.glob("Blender */blender.exe"), reverse=True)
    paths += [Path("/Applications/Blender.app/Contents/MacOS/Blender")]
    for path in paths:
        if path.is_file():
            return str(path)
    raise ValueError("Set GAUSSIAN_HEAD_BLENDER to your Blender executable")


def studio_executable():
    """Prefer the local 5.2 LTS for the studio. Respect explicit version pins."""
    if not (
        os.environ.get("GAUSSIAN_HEAD_BLENDER") or os.environ.get("MODELING_BLENDER")
    ):
        lts = (
            Path(os.environ.get("ProgramFiles", "C:/Program Files"))
            / "Blender Foundation/Blender 5.2/blender.exe"
        )
        if lts.is_file():
            return str(lts)
    return executable()


def device_mode():
    mode = (
        os.environ.get("GAUSSIAN_HEAD_CYCLES_DEVICE")
        or os.environ.get("WORKBENCH_CYCLES_DEVICE")
        or "optix"
    ).lower()
    if mode not in ("cpu", "optix"):
        raise ValueError("Expected optix or explicit cpu")
    return mode


def local_cycles_device(scene):
    """Activate only the requested backend. No silent CPU or CUDA substitution."""
    if device_mode() == "cpu":
        scene.cycles.device = "CPU"
        return ["CPU"]
    if runtime_lease() and not (
        os.environ.get("GAUSSIAN_HEAD_LEASED_CHILD")
        or os.environ.get("WORKBENCH_LEASED_CHILD")
    ):
        raise RuntimeError("Shared OptiX requires a leased process")
    import bpy

    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    requested = (
        os.environ.get("GAUSSIAN_HEAD_OPTIX_GPU")
        or os.environ.get("WORKBENCH_OPTIX_GPU")
        or ""
    )
    for d in prefs.devices:
        d.use = d.type == "OPTIX" and requested.casefold() in d.name.casefold()
    active = [d.name for d in prefs.devices if d.type == "OPTIX" and d.use]
    if not active:
        raise RuntimeError(
            "No matching OptiX device. Request cpu explicitly for reference work."
        )
    scene.cycles.device = "GPU"
    return active


def optix_tile_size():
    """Limit the resident path state without changing the sensor or samples."""
    size = int(
        os.getenv("GAUSSIAN_HEAD_OPTIX_TILE_SIZE")
        or os.getenv("WORKBENCH_OPTIX_TILE_SIZE")
        or "512"
    )
    if size not in (128, 256, 512):
        raise ValueError("Expected 128, 256 or 512 pixels per tile edge")
    return size


def _powershell_executable() -> str:
    found = shutil.which("pwsh")
    if found:
        return found
    for candidate in (
        Path(os.environ.get("ProgramFiles", "C:/Program Files"))
        / "PowerShell/7/pwsh.exe",
    ):
        if candidate.is_file():
            return str(candidate)
    return shutil.which("powershell") or "pwsh"


def runtime_lease():
    """Return an explicitly configured GPU lease script, or None when running standalone."""
    configured = (
        os.environ.get("GAUSSIAN_HEAD_RUNTIME_LEASE")
        or os.environ.get("WORKBENCH_RUNTIME_LEASE")
    )
    return configured or None


def runtime_command(script, action, run_id, *args):
    """Run an opt-in external GPU lease script when configured via environment variable."""
    owner = os.environ.get("GAUSSIAN_HEAD_LEASE_OWNER", "gaussian-head-studio")
    project = os.environ.get("GAUSSIAN_HEAD_LEASE_PROJECT", "gaussian-head")
    cmd = [
        _powershell_executable(),
        "-NoProfile",
        "-NonInteractive",
        "-File",
        str(script),
        "-Action",
        action,
        "-Owner",
        owner,
        "-Project",
        project,
        "-Mode",
        "HeadlessPerformance",
        "-NonInteractive",
        "-SessionId",
        str(os.getpid()),
        "-RunId",
        run_id,
        "-Json",
        *map(str, args),
    ]
    wait = (
        int(
            os.getenv("GAUSSIAN_HEAD_LEASE_WAIT_SECONDS")
            or os.getenv("WORKBENCH_LEASE_WAIT_SECONDS")
            or "0"
        )
        if action == "Acquire"
        else 0
    )
    if not 0 <= wait <= 3600:
        raise ValueError("Expected a lease wait in [0, 3600] seconds")
    deadline = time.monotonic() + wait
    announced = False
    while True:
        p = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        remaining = deadline - time.monotonic()
        if p.returncode != 23 or action != "Acquire" or remaining <= 0:
            break
        try:
            response = json.loads(p.stdout)
        except ValueError:
            break
        if not isinstance(response, dict) or response.get("status") != "busy":
            break
        if not announced:
            print("Waiting for the shared GPU lease", flush=True)
            announced = True
        time.sleep(min(10, remaining))
        if time.monotonic() >= deadline:
            break
    if p.returncode:
        raise RuntimeError(
            "Runtime admission " + action + " failed: " + (p.stdout + p.stderr)[-850:]
        )
    return json.loads(p.stdout)


def leased_process(cmd, options, *, gpu=True):
    """Start, bind and renew a single actual child. Release only after exit."""
    import threading
    import uuid
    from contextlib import contextmanager

    @contextmanager
    def launch():
        script = runtime_lease() if gpu else None
        run_id = str(uuid.uuid4())
        fence = None
        proc = None
        stop = threading.Event()
        failure = []
        thread = None

        def act(action, *args):
            return runtime_command(
                script, action, run_id, "-Fence", fence, "-LeaseSeconds", 180, *args
            )

        def heartbeat():
            while not stop.wait(45):
                try:
                    act("Renew")
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    subprocess.SubprocessError,
                ) as error:
                    failure.append(error)
                    if proc.poll() is None:
                        proc.kill()
                    return

        try:
            if script:
                record = runtime_command(
                    script,
                    "Acquire",
                    run_id,
                    "-Managed",
                    "-OwnerProcessId",
                    os.getpid(),
                    "-Purpose",
                    "Local studio lookdev",
                    "-LeaseSeconds",
                    180,
                )["record"]
                fence = record["coordination"]["fence"]
                act("Begin")
            child_env = dict(options.get("env") or os.environ)
            child_env.pop("GAUSSIAN_HEAD_LEASED_CHILD", None)
            child_env.pop("WORKBENCH_LEASED_CHILD", None)
            if fence:
                child_env["GAUSSIAN_HEAD_LEASED_CHILD"] = run_id
                child_env["WORKBENCH_LEASED_CHILD"] = run_id
            proc = subprocess.Popen(cmd, **{**options, "env": child_env})
            if fence:
                act("Bind", "-WorkloadProcessId", proc.pid)
                thread = threading.Thread(target=heartbeat, daemon=True)
                thread.start()
            yield proc
        finally:
            stop.set()
            if thread:
                thread.join(timeout=17)
            if proc is not None:
                if proc.poll() is None:
                    proc.kill()
                proc.wait(timeout=15)
            if fence:
                result = act("Release")
                if result.get("fence") != fence or result.get("status") != "released":
                    raise RuntimeError("Runtime fence not released")
                print("Released GPU runtime lease", run_id, flush=True)
            if failure:
                raise RuntimeError("Lost runtime admission") from failure[0]

    return launch()


def hair_material(silver=False, *, glossy_black=False, elliptical_black=False, wet_black=False, wet_glints=False):
    import bpy

    label = "Silver" if silver else "Charcoal"
    if glossy_black:
        label = "Gloss black"
    material = bpy.data.materials.new(f"{label} hair - melanin")
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    output = tree.nodes.new("ShaderNodeOutputMaterial")
    hair = tree.nodes.new("ShaderNodeBsdfHairPrincipled")
    hair.model = "CHIANG"
    hair.parametrization = "MELANIN"
    for key, value in {
        "Melanin": 0.22 if silver else 0.82,
        "Melanin Redness": 0.15,
        "Roughness": 0.32,
        "Radial Roughness": 0.34,
        "IOR": 1.55,
        "Offset": math.radians(3),
        "Random Color": 0,
        "Random Roughness": 0,
    }.items():
        hair.inputs[key].default_value = value
    if glossy_black:
        for key, value in {
            "Melanin": 0.99,
            "Melanin Redness": 0.0,
            "Roughness": 0.18,
            "Radial Roughness": 0.24,
        }.items():
            hair.inputs[key].default_value = value
    if elliptical_black:
        hair.model = "HUANG"
        hair.parametrization = "COLOR"
        hair.inputs["Color"].default_value = (0.018, 0.018, 0.018, 1)
        hair.inputs["Aspect Ratio"].default_value = 0.82
        hair.inputs["Roughness"].default_value = 0.125
        hair.inputs["Random Roughness"].default_value = 0.18
        hair.inputs["IOR"].default_value = 1.68
    if wet_black or wet_glints:
        hair.model = "CHIANG"
        hair.parametrization = "MELANIN"
        for name, value in {"Melanin": .99, "Melanin Redness": .02, "Roughness": .15,
                            "Radial Roughness": .22, "Coat": .35}.items():
            hair.inputs[name].default_value = value
    if wet_glints:
        for name, value in {"IOR": 1.63, "Coat": .58, "Roughness": .115,
                            "Radial Roughness": .165, "Random Roughness": .07}.items():
            hair.inputs[name].default_value = value
    tree.links.new(hair.outputs[0], output.inputs["Surface"])
    return material

