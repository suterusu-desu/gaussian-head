# SPDX-License-Identifier: MIT
"""Shader hook for compression wrinkles, read by the skin material.

Interface. ``Wrinkle strain`` is a float point attribute on the head: 0 at rest and 1
at full compression. Values outside that range are clamped. A mesh without the
attribute reads 0, and the material is then unchanged.

``strain.1001.png`` is an optional 16-bit map in the atlas folder. Red and green hold
the signed tangent normal offset of the fully compressed skin as ``0.5 + 0.5 * n.xy``,
in the same axes as ``normal.1001.png``. A height ``h`` gives ``n.xy = -(dh/du, dh/dv)``.
Blue holds ``spread``, twice the per-axis slope variance too fine for the map, which
is what alpha squared gains. Without the file the hook adds nothing at any strain.

One map holds one direction of folding. A frown and a raised brow fold the same skin
across each other, so a pose may bring its own map. ``pose`` reads
``strain/<pose>.npz`` (array ``strain``) and, if present, ``strain/<pose>.1001.png``
beside the poses of the surface, and returns the skin to rest when neither exists.

With the clamped strain ``s`` the material uses::

    n.xy      = n.xy + s * offset
    roughness = (roughness**4 + s**2 * spread) ** 0.25
"""

FILE = "strain.1001.png"
ATTRIBUTE = "Wrinkle strain"


def load(folder):
    """The optional map as a single plain image. Skin lies wholly in tile 1001."""
    path = folder / FILE
    if not path.is_file():
        return None
    import bpy

    image = bpy.data.images.load(str(path), check_existing=False)
    image.name = "GNM strain"
    image.colorspace_settings.name = "Non-Color"
    return image


def attach(tree, normal, principled, image):
    """Insert the hook before the normal map and the base roughness."""
    link = tree.links.new

    def node(kind, x, y, label=""):
        obj = tree.nodes.new("ShaderNode" + kind)
        obj.location = (x, y)
        obj.label = label
        return obj

    def math(op, x, y, *args, clamp=False):
        obj = node("Math", x, y)
        obj.operation, obj.use_clamp = op, clamp
        for value, socket in zip(args, obj.inputs):
            if hasattr(value, "node"):
                link(value, socket)
            else:
                socket.default_value = value
        return obj.outputs[0]

    drive = node("Attribute", -2040, -900)
    drive.attribute_name = ATTRIBUTE
    amount = math("ADD", -1840, -900, drive.outputs["Fac"], 0.0, clamp=True)
    if image is None:
        detail = node("RGB", -2040, -1120, "Strain relief")
        detail.outputs[0].default_value = (0.5, 0.5, 0.0, 1.0)
    else:
        detail = node("TexImage", -2040, -1120, "Strain relief")
        detail.image = image
    parts = node("SeparateColor", -1740, -1120)
    link(detail.outputs[0], parts.inputs[0])
    offset = node("CombineXYZ", -1330, -1120)
    for name, socket in zip(("Red", "Green"), offset.inputs):
        centred = math("SUBTRACT", -1540, -1120, parts.outputs[name], 0.5)
        link(math("MULTIPLY", -1440, -1120, centred, amount), socket)
    total = node("VectorMath", -1130, -1000, "Strained normal")
    total.operation = "ADD"
    link(normal.inputs["Color"].links[0].from_socket, total.inputs[0])
    link(offset.outputs[0], total.inputs[1])
    link(total.outputs[0], normal.inputs["Color"])

    base = principled.inputs["Roughness"]
    power = math("POWER", -1330, -1420, base.links[0].from_socket, 4.0)
    square = math("MULTIPLY", -1540, -1420, amount, amount)
    extra = math("MULTIPLY", -1330, -1560, square, parts.outputs["Blue"])
    wide = math("ADD", -1130, -1420, power, extra)
    link(math("POWER", -930, -1420, wide, 0.25), base)


def pose(obj, root, name):
    """Set the strain attribute and the fold map of one pose. Absent files mean rest."""
    import bpy
    import numpy as np

    mesh, folder = obj.data, root / "strain"
    path, image = folder / (name + ".npz"), folder / (name + ".1001.png")
    value = np.zeros(len(mesh.vertices), "f4")
    if path.is_file():
        with np.load(path, allow_pickle=False) as data:
            value = data["strain"].astype("f4")
        if value.shape != (len(mesh.vertices),) or not np.isfinite(value).all():
            raise ValueError(f"Strain of {name} does not match the head")
    elif ATTRIBUTE not in mesh.attributes:
        return
    field = mesh.attributes.get(ATTRIBUTE)
    if field is None:
        field = mesh.attributes.new(ATTRIBUTE, "FLOAT", "POINT")
    field.data.foreach_set("value", value.clip(0, 1))
    mesh.update_tag()
    if not image.is_file():
        return
    tree = obj.material_slots["Skin"].material.node_tree
    old = next(n for n in tree.nodes if n.label == "Strain relief")
    if old.type != "TEX_IMAGE":
        new = tree.nodes.new("ShaderNodeTexImage")
        new.label, new.location = old.label, old.location
        for link in list(old.outputs[0].links):
            tree.links.new(new.outputs["Color"], link.to_socket)
        tree.nodes.remove(old)
        old = new
    old.image = bpy.data.images.load(str(image), check_existing=True)
    old.image.colorspace_settings.name = "Non-Color"
