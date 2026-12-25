# SPDX-License-Identifier: MIT
"""Blender-side worker: render portrait blends under recovered take SH environment maps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def _attach_env_node(scene):
    import bpy

    if scene.world is None:
        scene.world = bpy.data.worlds.new("Take light")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    bg = tree.nodes.get("Background")
    if bg is None:
        bg = tree.nodes.new("ShaderNodeBackground")
        out = tree.nodes.get("World Output") or tree.nodes.new("ShaderNodeOutputWorld")
        tree.links.new(bg.outputs["Background"], out.inputs["Surface"])
    env = tree.nodes.new("ShaderNodeTexEnvironment")
    links = bg.inputs["Color"].links
    if links and links[0].from_node.bl_idname in ("ShaderNodeMixRGB", "ShaderNodeMix"):
        mix = links[0].from_node
        tree.links.new(env.outputs["Color"], mix.inputs[1])
    else:
        tree.links.new(env.outputs["Color"], bg.inputs["Color"])
    return env


def worker(job: dict) -> None:
    import bpy

    from gaussian_head.mesh import native
    from gaussian_head.mesh._support.blender_runtime import local_cycles_device

    out_dir = Path(job["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    pose = job.get("pose", "neutral")
    hide_scalp = bool(job.get("hide_scalp", True))
    seed = int(job.get("seed", 7))
    denoise = bool(job.get("denoise", True))

    for tag, blend in job["blends"].items():
        bpy.ops.wm.open_mainfile(filepath=blend, load_ui=False, use_scripts=False)
        scene = bpy.context.scene
        local_cycles_device(scene)
        scene.cycles.samples = int(job["samples"])
        scene.cycles.use_denoising = denoise
        scene.cycles.seed = seed
        if "Scalp" in scene.objects:
            scene.objects["Scalp"].hide_render = hide_scalp
        native._pose(scene, pose)
        for obj in [o for o in scene.objects if o.type == "LIGHT"]:
            bpy.data.objects.remove(obj, do_unlink=True)
        scene.render.resolution_x = scene.render.resolution_y = int(job["size"])
        scene.render.use_border = False
        im = scene.render.image_settings
        if hasattr(im, "media_type"):
            im.media_type = "IMAGE"
        im.file_format = "OPEN_EXR"
        im.color_depth = "32"
        im.color_mode = "RGB"
        env = _attach_env_node(scene)
        for shot in job["shots"]:
            arr = np.load(shot["env"])
            h, w = arr.shape[:2]
            img = bpy.data.images.new(
                f"take_light_{shot['name']}", w, h, float_buffer=True, is_data=True
            )
            img.colorspace_settings.name = "Non-Color"
            rgba = np.dstack((arr, np.ones((h, w), dtype=np.float32))).astype(
                np.float32
            )
            img.pixels.foreach_set(rgba.ravel())
            img.update()
            img.pack()
            env.image = img
            native._camera(scene, shot["camera"])
            scene.render.filepath = str(out_dir / f"{tag}-{shot['name']}.exr")
            bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    worker(
        json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf8"))
    )
