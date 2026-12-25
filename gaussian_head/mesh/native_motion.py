"""Native Blender motion. No Python callback or embedded code at playback."""

from pathlib import Path

import numpy as np


def control(socket, keys, weights):
    """Simple property drivers stay live with Blender auto-execution disabled."""
    driver = socket.driver_add("default_value").driver
    driver.type = "SCRIPTED"
    terms = []
    for i, (name, w) in enumerate(weights.items()):
        if w == 0:
            continue
        variable = driver.variables.new()
        variable.name = f"v{i}"
        variable.type = "SINGLE_PROP"
        binding = variable.targets[0]
        binding.id_type = "KEY"
        binding.id = keys
        binding.data_path = keys.key_blocks[name].path_from_id("value")
        terms.append(variable.name if w == 1 else f"{variable.name}*{float(w):.7g}")
    expression = "+".join(terms) or "0"
    if len(expression) > 255:
        raise ValueError("Expression exceeds Blender driver storage")
    driver.expression = expression


def creases(material, keys, folder, weights):
    """Apply just the unresolved signed band. The coarse deltas are in the keys."""
    import bpy

    tree = material.node_tree
    link = tree.links.new

    def create(kind, x, y):
        obj = tree.nodes.new("ShaderNode" + kind)
        obj.location = (x, y)
        return obj

    previous = None
    for row, (tag, actions) in enumerate(
        (("A", ("blink", "smile", "frown")), ("B", ("brow", "jaw")))
    ):
        y = -960 - row * 660
        image = bpy.data.images.load(
            str(Path(folder) / f"creases-{tag}.1001.png"), check_existing=False
        )
        image.colorspace_settings.name = "Non-Color"
        tex = create("TexImage", -1680, y)
        tex.image = image
        tex.extension = "EXTEND"
        channels = create("SeparateColor", -1360, y)
        link(tex.outputs["Color"], channels.inputs[0])
        for i, action in enumerate(actions):
            value = create("Math", -1140, y - i * 216)
            value.operation = "MULTIPLY"
            value.label = action
            link(channels.outputs[i], value.inputs[0])
            control(
                value.inputs[1],
                keys,
                {k: mix.get(action, 0) for k, mix in weights.items()},
            )
            term = value.outputs[0]
            if previous is not None:
                add = create("Math", -920 + 200 * (i + 3 * row), y - 80 * i)
                add.operation = "ADD"
                link(term, add.inputs[0])
                link(previous, add.inputs[1])
                term = add.outputs[0]
            previous = term
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    bump = create("Bump", -140, -640)
    bump.label = "Residual wrinkle height in metres"
    # Height offsets are constant over the whole chart and cancel in dH/du,dH/dv.
    bump.inputs["Distance"].default_value = 65535 / (8192 * 1000)
    bump.inputs["Strength"].default_value = 1.0
    link(previous, bump.inputs["Height"])
    link(bs.inputs["Normal"].links[0].from_socket, bump.inputs["Normal"])
    link(bump.outputs[0], bs.inputs["Normal"])
    link(bump.outputs[0], bs.inputs["Coat Normal"])


def compression(obj, motion, skin):
    """Bind narrow trough occlusion to the same shape keys as the mesh."""
    mesh = obj.data
    tree = mesh.materials[0].node_tree
    link = tree.links.new
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    color = bs.inputs["Base Color"]
    previous = None
    for i, (name, data) in enumerate(motion.fields(skin)):
        label = "Compression " + name
        field = mesh.attributes.new(label, "FLOAT", "POINT")
        field.data.foreach_set("value", data)
        read = tree.nodes.new("ShaderNodeAttribute")
        read.attribute_name = field.name
        read.location = (-2400, 950 + 235 * i)
        term = tree.nodes.new("ShaderNodeMath")
        term.operation = "MULTIPLY_ADD"
        term.label = label
        term.location = (-2150 + 185 * i, 920 + 115 * i)
        link(read.outputs["Fac"], term.inputs[0])
        control(term.inputs[1], mesh.shape_keys, {name: 1})
        if previous is None:
            term.inputs[2].default_value = 0.0
        else:
            link(previous, term.inputs[2])
        previous = term.outputs[0]
    if previous is None:
        return
    cavity = tree.nodes.new("ShaderNodeMixRGB")
    cavity.location = (-510, 610)
    cavity.label = "Fold occlusion"
    cavity.blend_type = "MIX"
    link(previous, cavity.inputs[0])
    link(color.links[0].from_socket, cavity.inputs[1])
    cavity.inputs[2].default_value = (0, 0, 0, 1)
    link(cavity.outputs[0], color)


def fibers(obj, keys, matrix):
    """Attach each curve point to its independently tested pose, in object space."""
    import bpy

    curves = obj.data
    folder = Path(obj["directory"])
    with np.load(folder / "neutral.npz", allow_pickle=False) as data:
        rest = data["points"].astype(float)
        offsets = data["offsets"]
    tree = bpy.data.node_groups.new("Facial fibers by pose", "GeometryNodeTree")
    for io in ("INPUT", "OUTPUT"):
        tree.interface.new_socket(
            name="Geometry", in_out=io, socket_type="NodeSocketGeometry"
        )

    def create(kind, x, y):
        obj = tree.nodes.new(kind)
        obj.location = (x, y)
        return obj

    link = tree.links.new
    group_in = create("NodeGroupInput", 0, 100)
    group_out = create("NodeGroupOutput", 2800, 100)
    move = create("GeometryNodeSetPosition", 2540, 100)
    link(group_in.outputs["Geometry"], move.inputs["Geometry"])
    link(move.outputs["Geometry"], group_out.inputs["Geometry"])
    acc = None
    for i, key in enumerate(list(keys.key_blocks)[1:]):
        with np.load(folder / (key.name + ".npz"), allow_pickle=False) as data:
            if not np.array_equal(offsets, data["offsets"]):
                raise ValueError("Facial strand topology differs between poses")
            delta = (data["points"] - rest) @ matrix[:3, :3].T
        name = "Follow " + key.name
        attr = curves.attributes.new(name, "FLOAT_VECTOR", "POINT")
        attr.data.foreach_set("vector", np.asarray(delta, "f4").ravel())
        x, y = 185 * i, -450 - (i % 2) * 580
        read = create("GeometryNodeInputNamedAttribute", x, y - 260)
        read.data_type = "FLOAT_VECTOR"
        read.inputs["Name"].default_value = name
        scale = create("ShaderNodeVectorMath", x, y)
        scale.operation = "SCALE"
        scale.label = key.name
        link(read.outputs["Attribute"], scale.inputs[0])
        control(scale.inputs["Scale"], keys, {key.name: 1})
        term = scale.outputs[0]
        if acc is not None:
            add = create("ShaderNodeVectorMath", x, -100)
            add.operation = "ADD"
            link(term, add.inputs[0])
            link(acc, add.inputs[1])
            term = add.outputs[0]
        acc = term
    if acc is None:
        raise ValueError("Expected articulated controls")
    link(acc, move.inputs["Offset"])
    obj.modifiers.new("Follow eyelids, brows and jaw", "NODES").node_group = tree


def animate(scene, keys, timeline):
    """Index actual tested poses at 24 fps. Hold between integral samples."""
    if not timeline:
        return
    scene.frame_start = 1
    scene.frame_end = len(timeline)
    scene.render.fps = 24
    last = None
    for i, (clip, pose) in enumerate(timeline, 1):
        if last != clip:
            scene.timeline_markers.new(clip, frame=i)
            last = clip
        for key in list(keys.key_blocks)[1:]:
            key.value = float(key.name == pose)
            key.keyframe_insert("value", frame=i)
    action = keys.animation_data.action
    for layer in action.layers:
        for strip in layer.strips:
            for bag in strip.channelbags:
                for curve in bag.fcurves:
                    for point in curve.keyframe_points:
                        point.interpolation = "CONSTANT"
    scene["pose_frames"] = {
        name: next(i for i, (_, pose) in enumerate(timeline, 1) if name == pose)
        for name in dict.fromkeys(k for _, k in timeline)
    }
    scene.frame_set(1)
