# SPDX-License-Identifier: MIT
"""Optional Cycles saliva and tear-film response for the bound portrait.

A wet lid gathers fluid at its junction with the eye. Approximate the change
in surface orientation in the coat alone. Use the rim, the two globe poles
and the animated closure weight. Leave the measured skin normal intact.
"""

import numpy as np


def load_fields(path, matrix, count):
    """Bind metric values to Blender points. Keep heights in millimetres."""
    with np.load(path, allow_pickle=False) as data:
        layer = data["profile"]
        center = data["center"]
        lower = data["support"]
        medial = data["medial"]
    if (
        layer.shape != (count, 4)
        or center.shape != (count, 3)
        or lower.shape != (count,)
        or medial.shape != (count,)
        or not all(np.isfinite(a).all() for a in (layer, center, lower, medial))
        or any(np.any((v < 0) | (v > 1)) for v in (lower, medial))
        or np.any(np.abs(layer) > 1)
    ):
        raise ValueError("Invalid surface film")
    local = center @ matrix[:3, :3].T + matrix[:3, 3]
    return layer.T, local, lower, medial


def apply(head, matrix, path, weights, *, left=None):
    from .native_motion import control

    mesh = head.data
    layer, center, lower, nasal = load_fields(path, matrix, len(mesh.vertices))
    tree = mesh.materials[0].node_tree
    link = tree.links.new
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    normal = next(n for n in tree.nodes if n.type == "NORMAL_MAP")
    rim = next(
        n.outputs["Fac"]
        for n in tree.nodes
        if n.type == "ATTRIBUTE" and n.attribute_name == "Wet rim"
    )
    layout = {}

    def make(kind, column, label=""):
        node = tree.nodes.new("ShaderNode" + kind)
        row = layout.get(column, 0)
        node.location = (-3700 + 225 * column, -1900 - row * 310)
        layout[column] = row + 1
        node.label = label
        return node

    def attr(name, data):
        vector = data.ndim == 2
        field = mesh.attributes.new(
            name, "FLOAT_VECTOR" if vector else "FLOAT", "POINT"
        )
        field.data.foreach_set(
            "vector" if vector else "value", np.ascontiguousarray(data, "f4").ravel()
        )
        node = make("Attribute", 0)
        node.attribute_name = field.name
        return node.outputs["Vector" if vector else "Fac"]

    def wire(value, socket):
        if hasattr(value, "node"):
            link(value, socket)
        else:
            socket.default_value = value

    def math(col, op, *args):
        node = make("Math", col)
        node.operation = op
        for value, socket in zip(args, node.inputs):
            wire(value, socket)
        return node.outputs[0]

    def vector(col, op, *args):
        node = make("VectorMath", col)
        node.operation = op
        for i, value in enumerate(args):
            socket = (
                node.inputs["Scale"] if op == "SCALE" and i == 1 else node.inputs[i]
            )
            wire(value, socket)
        return node.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]

    def smooth(col, value, low, high):
        node = make("MapRange", col)
        node.interpolation_type = "SMOOTHSTEP"
        link(value, node.inputs[0])
        node.inputs[1].default_value = low
        node.inputs[2].default_value = high
        return node.outputs[0]

    def direction(col, a, b, factor):
        difference = vector(col, "SUBTRACT", b, a)
        step = vector(col + 1, "SCALE", difference, factor)
        return vector(col + 3, "NORMALIZE", vector(col + 2, "ADD", a, step))

    def source(socket):
        return socket.links[0].from_socket if socket.links else socket.default_value

    # Roll a thin layer over the observed furrows. Its local gradient supplies
    # the reflection, with the same underlying texture and animated creases.
    power = normal.inputs["Strength"]
    link(math(1, "ADD", source(power), attr("Lip relief gain", layer[1])), power)
    saliva = make("Bump", 2, "Lower vermilion roll")
    saliva.inputs["Strength"].default_value = 1
    saliva.inputs["Distance"].default_value = 0.001
    link(attr("Saliva profile mm", layer[0]), saliva.inputs["Height"])
    link(source(bs.inputs["Normal"]), saliva.inputs["Normal"])
    link(saliva.outputs[0], bs.inputs["Normal"])
    coat = bs.inputs["Coat Weight"]
    rough = bs.inputs["Coat Roughness"]
    amount = math(2, "ADD", source(coat), attr("Saliva weight", layer[2]))
    spread = math(2, "ADD", source(rough), attr("Saliva spread", layer[3]))

    # Let the material added to the lid disappear when the aperture closes.
    motion = make("Value", 1, "Tear closure")
    blink = {k: mix.get("blink", 0.0) for k, mix in weights.items()}
    control(motion.outputs[0], mesh.shape_keys, blink)
    closure = motion.outputs[0]
    if left is not None:
        if left.shape != (len(mesh.vertices),) or not np.all((left >= 0) & (left <= 1)):
            raise ValueError("Invalid eyelid laterality")
        side = attr("Left lid region", left)
        # Use the common closure only once and add the unilateral remainder.
        for name, mask in (("left", side), ("right", math(2, "SUBTRACT", 1.0, side))):
            delta = make("Value", 1, "Tear extra " + name)
            values = {k: mix["blink_" + name] - blink[k] for k, mix in weights.items()}
            control(delta.outputs[0], mesh.shape_keys, values)
            closure = math(3, "MULTIPLY_ADD", mask, delta.outputs[0], closure)
    exposed = math(2, "SUBTRACT", 1.0, closure)
    exposed.node.use_clamp = True
    support = math(3, "MULTIPLY", attr("Tear support", lower), exposed)
    coverage = math(4, "MULTIPLY", support, rim)
    mask = math(5, "MULTIPLY", coverage, rim)

    geometry = make("NewGeometry", 1)
    surface = geometry.outputs["Normal"]
    origin = make("VectorTransform", 1)
    origin.vector_type = "POINT"
    origin.convert_from = "OBJECT"
    origin.convert_to = "WORLD"
    link(attr("Tear globe center", center), origin.inputs[0])
    point = vector(2, "SUBTRACT", geometry.outputs["Position"], origin.outputs[0])
    radial = vector(3, "NORMALIZE", point)
    cosine = vector(4, "DOT_PRODUCT", radial, surface)
    # Restrict the tilt so the coat cannot reverse through the eyelid.
    target = math(6, "MULTIPLY", 0.67, smooth(5, cosine, 0.64, -0.10))
    extent = math(6, "MAXIMUM", 0.10, math(5, "SUBTRACT", 1.0, cosine))
    tilt = math(8, "MINIMUM", target, math(7, "DIVIDE", 0.86, extent))
    film = direction(9, surface, radial, tilt)
    result = direction(13, saliva.outputs[0], film, mask)
    link(result, bs.inputs["Coat Normal"])

    # Widen the irregular meniscus near the inner fold. As the rim turns
    # out toward the lashes, return to the rougher underlying tissue.
    corner = math(6, "MULTIPLY", mask, attr("Medial tear fold", nasal))
    bank = math(7, "MULTIPLY", coverage, smooth(6, cosine, 0.25, 0.555))
    factor = math(8, "MULTIPLY_ADD", bank, -0.975, 1.0)
    link(math(9, "MULTIPLY", amount, factor), coat)
    spread = math(8, "MULTIPLY_ADD", mask, 0.044, spread)
    spread = math(9, "MULTIPLY_ADD", corner, 0.110, spread)
    link(math(10, "MULTIPLY_ADD", bank, 0.22, spread), rough)
    base = bs.inputs["Roughness"]
    link(math(10, "MULTIPLY_ADD", bank, 0.2, source(base)), base)
