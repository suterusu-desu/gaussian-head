"""Verify the evaluated mesh, facial hair, scalp and shader after reopening."""

import hashlib
import json
import struct
from pathlib import Path

import numpy as np


def _check(condition, description):
    if not condition:
        raise ValueError(description)


def _image(path):
    with path.open("rb") as f:
        h = f.read(26)
        _check(h[:8] == b"\x89PNG\r\n\x1a\n" and h[12:16] == b"IHDR", "Invalid texture")
        w, height, depth, mode = struct.unpack(">IIBB", h[16:26])
        f.seek(0)
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    return {"width": w, "height": height, "depth": depth, "color": mode, "sha256": sha}


def _positions(data):
    v = np.empty((len(data), 3), "f4")
    data.foreach_get("vector", v.ravel())
    return v


def _curves(curves, source, matrix):
    with np.load(source, allow_pickle=False) as a:
        coords = _positions(curves.position_data)
        _check(len(curves.curves) == len(a["offsets"]) - 1, "Strand count changed")
        sizes = np.empty(len(curves.curves) + 1, "i4")
        curves.curve_offset_data.foreach_get("value", sizes)
        _check(np.array_equal(sizes, a["offsets"]), "Curve connectivity changed")
        radii = np.empty(len(coords), "f4")
        curves.attributes["radius"].data.foreach_get("value", radii)
        colors = np.empty((len(curves.curves), 4), "f4")
        curves.attributes["hair_color"].data.foreach_get("color", colors.ravel())
        expected = a["points"] @ matrix[:3, :3].T + matrix[:3, 3]
        err = np.linalg.norm(coords - expected, axis=1)
        dr = abs(radii - a["radii"] * 0.001).max()
        dc = abs(colors[:, :3] - a["colors"]).max()
        bindings = []
        for key in ("host", "bary", "root_uv", "udim", "parent", "fiber_index"):
            if key not in a:
                continue
            attr = curves.attributes["gnm_" + key]
            original = a[key]
            _check(
                attr.domain == "CURVE" and len(attr.data) == len(original),
                "Changed curve bindings",
            )
            scalar = original.ndim == 1
            value = np.empty(original.shape, "i4" if scalar else "f4")
            attr.data.foreach_get("value" if scalar else "vector", value.ravel())
            _check(
                np.array_equal(value, original.astype(value.dtype)), f"Rebound {key}"
            )
            bindings.append(key)
    _check(
        err.max() < 1e-7 and dr < 1e-9 and dc < 1e-5,
        "Strands differ from audited archive",
    )
    return {
        "count": len(colors),
        "bindings": bindings,
        "points": len(coords),
        "max_mm": float(1000 * err.max()),
        "radius_error_mm": float(1000 * dr),
        "color_error": float(dc),
    }


def _maps(obj):
    import bpy

    folder = Path(obj["source_atlas"])
    atlas = json.loads((folder / "atlas.json").read_text(encoding="utf8"))
    result = {}
    for name in ("albedo", "normal", "response", "wet"):
        image = bpy.data.images["GNM " + name]
        _check(
            image.source == "TILED"
            and sorted(t.number for t in image.tiles) == list(range(1001, 1008)),
            "Incomplete UDIM set",
        )
        _check(
            image.colorspace_settings.name
            == ("sRGB" if name == "albedo" else "Non-Color"),
            "Unexpected transfer function",
        )
        for tile in range(1001, 1008):
            path = Path(bpy.path.abspath(image.filepath).replace("<UDIM>", str(tile)))
            _check(
                path.resolve() == (folder / f"{name}.{tile}.png").resolve(),
                "Image path changed",
            )
            data = _image(path)
            _check(
                data["width"] == data["height"] == atlas["tiles"][str(tile)]["size"]
                and data["depth"] == 16,
                "Texture size or precision changed",
            )
            result[path.name] = data
    for tag in ("A", "B"):
        path = folder / f"creases-{tag}.1001.png"
        _check(
            any(
                Path(bpy.path.abspath(i.filepath)).resolve() == path.resolve()
                and i.colorspace_settings.name == "Non-Color"
                for i in bpy.data.images
                if i.source == "FILE"
            ),
            "Missing expression relief",
        )
        data = _image(path)
        _check(
            data["depth"] == 16
            and data["color"] == 2
            and data["width"] == data["height"] == atlas["tiles"]["1001"]["size"],
            "Invalid expression height pack",
        )
        result[path.name] = data
    return result


def optical_transport(rest, posed, inner, outer, reference, normals):
    """Use only the pigmented eye to predict wet-shell positions and normals.

    A sphere with a dome fixed to the skull can pass an intersection test.
    Fit each rigid rotation independently of the outer shell, including roll.
    Inputs are Blender coordinates in metres and evaluated loop normals.
    """
    a, b = rest[inner].astype(float), posed[inner].astype(float)
    src, dst = a.mean(axis=0), b.mean(axis=0)
    u, singular, vt = np.linalg.svd((a - src).T @ (b - dst))
    rotation = u @ vt
    _check(singular[-1] > 0 and np.linalg.det(rotation) > 0, "Invalid eye rotation")
    inner_error = float(
        1000 * np.linalg.norm((a - src) @ rotation + dst - b, axis=1).max()
    )
    _check(inner_error < 0.0001, f"Inner eye is nonrigid by {inner_error} mm")
    expected = (rest[outer] - src) @ rotation + dst
    error = float(np.max(np.linalg.norm(expected - posed[outer], axis=1)) * 1000)
    n = reference @ rotation
    sine = np.linalg.norm(np.cross(n, normals), axis=1)
    cosine = np.einsum("ij,ij->i", n, normals)
    _check(np.all(sine**2 + cosine**2 > 0.99), "Missing cornea loop normal")
    normal_error = float(np.degrees(np.arctan2(sine, cosine)).max())
    angle = np.degrees(np.arccos(np.clip((np.trace(rotation) - 1) / 2, -1, 1)))
    _check(error < 0.0001, f"Wet shell deviates from eye by {error} mm")
    _check(normal_error < 0.05, f"Cornea normal deviates by {normal_error} degrees")
    return {
        "rotation_deg": float(angle),
        "inner_mm": inner_error,
        "shell_mm": error,
        "normal_deg": normal_error,
    }


def check_film_shader(material):
    """Trace the live output socket to the wet-shell aperture and glass."""

    def source(socket, kind, label=None):
        _check(len(socket.links) == 1, "Missing cornea shader link")
        link = socket.links[0]
        n = link.from_node
        _check(
            n.bl_idname == "ShaderNode" + kind
            and not n.mute
            and (label is None or link.from_socket.identifier == label),
            f"Unexpected cornea input, expected {kind}",
        )
        return n

    output = material.node_tree.get_output_node("CYCLES")
    _check(output is not None, "Missing active cornea output")
    dome = source(output.inputs["Surface"], "MixShader")
    attribute = source(dome.inputs[0], "Attribute", "Fac")
    _check(
        attribute.attribute_name == "Optical aperture"
        and attribute.attribute_type == "GEOMETRY",
        "Wrong aperture attribute",
    )
    source(dome.inputs[1], "BsdfPrincipled")
    interface = source(dome.inputs[2], "MixShader")
    source(interface.inputs[0], "LightPath", "Is Shadow Ray")
    glass = source(interface.inputs[1], "BsdfGlass")
    source(interface.inputs[2], "BsdfTransparent")
    _check(
        not glass.inputs["IOR"].is_linked
        and abs(glass.inputs["IOR"].default_value - 1.336) < 1e-6,
        "Unexpected optical index",
    )
    source(glass.inputs["Roughness"], "SeparateColor", "Green")


def expected_aperture(archive, eyes, chart):
    """Recompute from the capture-space pole pair without the assembly basis."""
    from gaussian_head.mesh.surface import EYE_MARKERS, cornea_axis, dome_transmission

    vertices = archive["vertices"]
    expected = np.ones(len(vertices), "f4")
    if not chart.get("sclera_coat"):
        return expected
    names = list(archive["group_names"])
    pupil = archive["groups"][names.index("pupils")] > 0.6
    for tile, side in (("1003", "left"), ("1005", "right")):
        inner, shell, _ = eyes[tile]
        markers = np.asarray(EYE_MARKERS[side])
        _check(
            np.isin(markers, shell).all() and pupil[inner].any(),
            "Missing eye landmarks",
        )
        axis = cornea_axis(vertices[markers])
        local = vertices[shell] - vertices[inner[pupil[inner]]].mean(0)
        axial = local @ axis
        radial = np.linalg.norm(local - axial[:, None] * axis, axis=1)
        radius = chart["eyes"][str(int(tile) - 1)]["radius_mm"]
        weights = dome_transmission(radial, axial, radius)
        _check(weights.min() == 0 and weights.max() == 1, "Incomplete optical aperture")
        expected[shell] = weights
    return expected


def aperture_error(mesh, expected):
    attr = mesh.attributes.get("Optical aperture")
    _check(
        attr is not None and attr.data_type == "FLOAT" and attr.domain == "POINT",
        "Missing optical aperture",
    )
    actual = np.empty_like(expected)
    attr.data.foreach_get("value", actual)
    error = float(np.max(np.abs(actual - expected)))
    _check(error < 1e-5, f"Optical aperture differs by {error}")
    return error


def film_inputs(path, matrix, count):
    """Independent list of point attributes expected by the wet-skin shader."""
    from gaussian_head.mesh.native_film import load_fields

    profile, center, support, medial = load_fields(path, matrix, count)
    return {
        "Saliva profile mm": profile[0],
        "Lip relief gain": profile[1],
        "Saliva weight": profile[2],
        "Saliva spread": profile[3],
        "Tear globe center": center,
        "Tear support": support,
        "Medial tear fold": medial,
    }


def check_film_fields(mesh, expected):
    """Require even the inactive film attributes to survive evaluation."""
    for name, values in expected.items():
        attr = mesh.attributes.get(name)
        vector = values.ndim == 2
        kind = "FLOAT_VECTOR" if vector else "FLOAT"
        _check(
            attr is not None
            and attr.data_type == kind
            and attr.domain == "POINT"
            and len(attr.data) == len(values),
            f"Missing film field {name}",
        )
        actual = np.empty(values.shape, "f4")
        attr.data.foreach_get("vector" if vector else "value", actual.ravel())
        _check(
            np.array_equal(actual, values.astype("f4")), f"Changed film field {name}"
        )


def check_tear_driver(tree, blink):
    """Follow the connected skin BSDF, excluding unused nodes in the tree."""
    output = tree.get_output_node("CYCLES")
    _check(output is not None, "Missing active skin output")

    def sources(socket):
        reached = {}
        stack = [socket]
        while stack:
            for link in stack.pop().links:
                node = link.from_node
                if node.name not in reached and not link.is_muted and not node.mute:
                    reached[node.name] = node
                    stack.extend(node.inputs)
        return list(reached.values())

    surface = sources(output.inputs["Surface"])
    skin = [n for n in surface if n.type == "BSDF_PRINCIPLED"]
    _check(len(skin) == 1, "Missing skin shader")
    requirements = {
        "Normal": {"Saliva profile mm", "Lip relief gain"},
        "Coat Normal": {"Tear globe center", "Tear support", "Wet rim"},
        "Coat Roughness": {"Medial tear fold", "Saliva spread", "Tear support"},
        "Coat Weight": {"Saliva weight", "Tear support"},
    }
    driver = [n for n in surface if n.type == "VALUE" and n.label == "Tear closure"]
    _check(len(driver) == 1, "Missing tear closure driver")
    for name, fields in requirements.items():
        nodes = sources(skin[0].inputs[name])
        inputs = {
            n.attribute_name
            for n in nodes
            if n.type == "ATTRIBUTE" and n.attribute_type == "GEOMETRY"
        }
        _check(
            fields <= inputs and (name == "Normal" or driver[0] in nodes),
            f"Disconnected surface film at {name}",
        )
    value = float(driver[0].outputs[0].default_value)
    _check(abs(value - blink) < 1e-6, f"Unexpected tear closure {value} vs {blink}")
    return value


def check_compression(tree, pose, fields, target, film):
    """Verify the connected fold gain, including off keys on the neutral frame."""
    bs = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED")
    if fields:
        color = bs.inputs["Base Color"].links[0].from_node
        _check(
            color.label == "Fold occlusion" and not color.mute, "Inactive fold color"
        )
        socket = color.inputs[0]
        remaining = set(fields)
        while socket.is_linked:
            term = socket.links[0].from_node
            label = term.label
            _check(
                label in remaining
                and term.operation == "MULTIPLY_ADD"
                and not term.mute,
                f"Invalid compression term {label}",
            )
            remaining.remove(label)
            field = term.inputs[0].links[0].from_node
            _check(
                field.attribute_name == label
                and field.attribute_type == "GEOMETRY"
                and not field.mute
                and not term.inputs[1].is_linked
                and term.inputs[1].default_value
                == float(label == "Compression " + pose),
                f"Wrong fold field at {pose}",
            )
            socket = term.inputs[2]
        _check(not remaining and socket.default_value == 0, "Incomplete fold sum")
    if film:
        for side in ("left", "right"):
            node = next(n for n in tree.nodes if n.label == "Tear extra " + side)
            actual = target["blink"] + node.outputs[0].default_value
            _check(
                abs(actual - target["blink_" + side]) < 1e-6
                and not node.mute
                and node.outputs[0].is_linked,
                f"Wrong {side} tear response at {pose}",
            )
    return float(fields.get("Compression " + pose, np.zeros(1)).max())


def playback(scene, keys):
    """Recover the actual integer and subframe states of the saved action."""
    if "pose_frames" not in scene:
        return []
    _check(
        scene.frame_start == 1
        and scene.render.fps == 24
        and scene.render.fps_base == 1,
        "Expected an unscaled 24 fps action",
    )
    action = keys.animation_data.action
    curves = [
        curve
        for layer in action.layers
        for strip in layer.strips
        for bag in strip.channelbags
        for curve in bag.fcurves
    ]
    names = {k.path_from_id("value"): k.name for k in list(keys.key_blocks)[1:]}
    _check(
        len(curves) == len(names) and {c.data_path for c in curves} == set(names),
        "Missing shape curves",
    )
    _check(
        all(
            point.interpolation == "CONSTANT"
            for curve in curves
            for point in curve.keyframe_points
        ),
        "Unaudited interpolation",
    )
    result = []
    for frame in range(1, scene.frame_end + 1):
        values = [c.evaluate(frame) for c in curves]
        _check(
            all(
                v in (0, 1) and v == c.evaluate(frame + 0.5)
                for v, c in zip(values, curves, strict=True)
            )
            and sum(values) <= 1,
            "Action blends uncertified poses",
        )
        result.append(
            next(
                (names[c.data_path] for c, v in zip(curves, values, strict=True) if v),
                "neutral",
            )
        )
    _check(
        set(result) == set(scene["pose_frames"])
        and all(result.index(k) + 1 == v for k, v in scene["pose_frames"].items()),
        "Incorrect frame lookup",
    )
    return result


def audit(scene):
    import bpy

    obj = scene.objects["Articulated head"]
    folder = Path(obj["source_surface"])
    keys = obj.data.shape_keys.key_blocks
    _check(
        not any(k.value for k in list(keys)[1:]),
        "The saved portrait must reopen at rest",
    )
    matrix = np.array(obj["actor_to_world"]).reshape(4, 4)
    chart = json.loads(
        (Path(obj["source_atlas"]) / "atlas.json").read_text(encoding="utf8")
    )
    check_film_shader(obj.data.materials[2])
    film = None
    if chart.get("surface_film"):
        from gaussian_head.mesh.provenance import digest

        path = Path(obj["source_atlas"]) / "film.npz"
        _check(digest(path) == chart["surface_film"]["sha256"], "Changed surface film")
        film = film_inputs(path, matrix, len(obj.data.vertices))
    motion = None
    inputs = json.loads(scene["portrait_inputs"])
    if "skin-motion.npz" in inputs:
        from gaussian_head.mesh.skin_motion import load

        motion = load(
            folder / "skin-motion.npz",
            inputs,
            ["neutral", *(k.name for k in list(keys)[1:])],
            len(obj.data.vertices),
        )
        _check(
            motion.weights == json.loads(obj["wrinkle_weights"]), "Wrong pose weights"
        )
    with np.load(folder / "neutral.npz", allow_pickle=False) as a:
        if motion is not None:
            groups = list(a["group_names"])
            skin = a["groups"][groups.index("skin_exterior")] > 0.5
            fields = {"Compression " + k: d for k, d in motion.fields(skin)}
            check_film_fields(obj.data, fields)
            if film:
                film["Left lid region"] = a["groups"][groups.index("left")]
        tri = np.empty((len(obj.data.polygons), 3), "i4")
        obj.data.loops.foreach_get("vertex_index", tri.ravel())
        _check(np.array_equal(tri, a["triangles"]), "Face order or winding changed")
        uv = np.empty((*tri.shape, 2), "f4")
        obj.data.uv_layers["GNM Mari"].uv.foreach_get("vector", uv.ravel())
        uv_error = float(np.max(abs(uv - a["triangle_uvs_udim"])))
        _check(uv_error < 1e-6, "UV seam or tile changed")
        materials = np.empty(len(tri), "i4")
        obj.data.polygons.foreach_get("material_index", materials)
        tiles = a["triangle_udim_tiles"]
        eyes = {
            str(k): (
                np.unique(tri[tiles == k - 1]),
                np.unique(tri[tiles == k]),
                np.flatnonzero(np.repeat(tiles == k, 3)),
            )
            for k in (1003, 1005)
        }
        indices = np.array([0, 1, 2, 1, 2, 3, 3])[tiles - 1001]
        _check(np.array_equal(indices, materials), "Part material changed")
        aperture = expected_aperture(a, eyes, chart)
    scalp = scene.objects["Scalp"]
    fiber = scene.objects["Facial fibers"]
    groom = _curves(scalp.data, scalp["archive"], matrix)
    shader = obj.data.materials[0].node_tree
    root = Path(fiber["directory"])
    details = {}
    if "pose_frames" in scene:
        _check(
            set(scene["pose_frames"]) == {"neutral", *(k.name for k in list(keys)[1:])},
            "Timeline is missing a certified pose",
        )
    at_rest = {}
    for i, key in enumerate(keys):
        name = key.name if i else "neutral"
        if "pose_frames" in scene:
            # No render callback. Exercise the authored timeline exactly as opened.
            scene.frame_set(scene["pose_frames"][name])
        else:
            for other in list(keys)[1:]:
                other.value = float(other.name == name)
            bpy.context.view_layer.update()
        dg = bpy.context.evaluated_depsgraph_get()
        actual = obj.evaluated_get(dg).data
        vertices = np.empty((len(actual.vertices), 3), "f4")
        actual.vertices.foreach_get("co", vertices.ravel())
        with np.load(folder / "poses" / (name + ".npz"), allow_pickle=False) as a:
            expected = a["vertices"] @ matrix[:3, :3].T + matrix[:3, 3]
            err = float(1000 * np.linalg.norm(vertices - expected, axis=1).max())
        _check(err < 0.0001, f"Pose {name} differs from its audited mesh by {err} mm")
        directions = _positions(actual.corner_normals)
        if not i:
            rest = vertices
            at_rest = {tile: directions[loops] for tile, (_, _, loops) in eyes.items()}
        optics = {
            tile: optical_transport(
                rest, vertices, inner, shell, at_rest[tile], directions[loops]
            )
            for tile, (inner, shell, loops) in eyes.items()
        }
        facial = _curves(fiber.evaluated_get(dg).data, root / (name + ".npz"), matrix)
        # Blender evaluates node trees separately from the material data block.
        tree = shader.evaluated_get(dg)
        weights = {
            n.label: float(n.inputs[1].default_value)
            for n in tree.nodes
            if n.type == "MATH"
            and n.label in {"blink", "smile", "frown", "jaw", "brow"}
        }
        target = json.loads(obj["wrinkle_weights"])[name]
        _check(
            len(weights) == 5
            and all(abs(w - target.get(k, 0)) < 1e-5 for k, w in weights.items()),
            f"Shader driver mismatch for {name} {weights} vs {target}",
        )
        details[name] = {
            "geometry_mm": err,
            "aperture_error": aperture_error(actual, aperture),
            "facial": facial,
            "wrinkles": weights,
            "optics": optics,
        }
        if motion is not None:
            details[name]["max_occlusion"] = check_compression(
                tree, name, fields, target, film
            )
            details[name]["upper"] = {
                k: target[k] for k in ("press", "brow", "blink_left", "blink_right")
            }
        if film:
            check_film_fields(actual, film)
            details[name]["tear_closure"] = check_tear_driver(
                tree, target.get("blink", 0)
            )
    return {
        "uv_error": uv_error,
        "scalp": groom,
        "poses": details,
        "textures": _maps(obj),
        "frame_count": scene.frame_end if "pose_frames" in scene else 0,
        "timeline": playback(scene, obj.data.shape_keys),
    }
