"""Blender-only worker for native, full-field GNM portrait verification."""

import json
import sys
from pathlib import Path

import numpy as np


def _texture(folder, name):
    import bpy

    image = bpy.data.images.load(
        str(folder / (name + ".1001.png")), check_existing=False
    )
    image.name = "GNM " + name
    image.source = "TILED"
    image.filepath = str(folder / (name + ".<UDIM>.png"))
    image.colorspace_settings.name = "sRGB" if name == "albedo" else "Non-Color"
    for tile in range(1001, 1008):
        if not (folder / f"{name}.{tile}.png").is_file():
            raise FileNotFoundError(f"Missing {name} tile {tile}")
        if tile not in [t.number for t in image.tiles]:
            image.tiles.new(tile)
    image.reload()
    return image


def _shader(label, images):
    import bpy

    from gaussian_head.mesh import native_strain

    material = bpy.data.materials.new(label)
    material.use_nodes = True
    tree = material.node_tree
    tree.nodes.clear()
    create = tree.nodes.new
    link = tree.links.new

    def node(kind, x, y):
        obj = create("ShaderNode" + kind)
        obj.location = (x, y)
        return obj

    def texture(name, x, y):
        tex = node("TexImage", x, y)
        tex.image = images[name]
        tex.label = name
        return tex.outputs["Color"]

    output = node("OutputMaterial", 650, 120)
    split = node("SeparateColor", -490, 150)
    link(texture("response", -840, 150), split.inputs[0])
    if label == "Wet corneas":
        glass = node("BsdfGlass", 0, 230)
        glass.inputs["IOR"].default_value = 1.336
        link(split.outputs["Green"], glass.inputs["Roughness"])
        # Shadow transparency avoids treating a transparent interface as an
        # opaque blocker. Camera/light reflection and transmission stay physical.
        path = node("LightPath", -280, 620)
        mix = node("MixShader", 250, 150)
        link(path.outputs["Is Shadow Ray"], mix.inputs[0])
        link(glass.outputs[0], mix.inputs[1])
        link(node("BsdfTransparent", 0, -100).outputs[0], mix.inputs[2])
        # The iris sits behind refractive cornea. On the sides the white
        # stroma sits directly under the tear film, not behind a thick lens.
        white = node("BsdfPrincipled", -100, -380)
        white.label = "Conjunctiva and sclera"
        for key, value in {
            "IOR": 1.36,
            "Roughness": 0.29,
            "Specular IOR Level": 0.14,
            "Coat IOR": 1.336,
            "Coat Weight": 0.80,
            "Coat Roughness": 0.085,
            "Subsurface Weight": 0.14,
            "Subsurface Scale": 0.00051,
        }.items():
            white.inputs[key].default_value = value
        link(texture("albedo", -550, -380), white.inputs["Base Color"])
        aperture = node("Attribute", 250, 430)
        aperture.attribute_name = "Optical aperture"
        dome = node("MixShader", 460, 150)
        link(aperture.outputs["Fac"], dome.inputs[0])
        link(white.outputs[0], dome.inputs[1])
        link(mix.outputs[0], dome.inputs[2])
        link(dome.outputs[0], output.inputs[0])
        return material
    bs = node("BsdfPrincipled", -30, 130)
    bs.inputs["IOR"].default_value = 1.4
    link(texture("albedo", -840, 480), bs.inputs["Base Color"])
    link(split.outputs["Red"], bs.inputs["Specular IOR Level"])
    link(split.outputs["Green"], bs.inputs["Roughness"])
    if label == "Skin":
        bs.subsurface_method = "RANDOM_WALK_SKIN"
        for key, value in {
            # The pigment map is the reflectance after scattering, so all of the
            # diffuse energy goes through the random walk. A partial weight
            # leaves a chalk layer that hides thin cartilage and lid light.
            "Subsurface Weight": 1.0,
            "Subsurface Scale": 0.0009,
            "Subsurface Radius": (1.0, 0.42, 0.23),
            "Subsurface Anisotropy": 0.40,
            "Subsurface IOR": 1.40,
            "Coat IOR": 1.336,
        }.items():
            bs.inputs[key].default_value = value
        # Auricular cartilage is 2-4 mm thick under almost no fat. Light crosses
        # it, so the walk needs a longer free path there than on cheek or scalp.
        thin = node("Attribute", -670, 330)
        thin.attribute_name = "Thin cartilage"
        depth = node("Math", -410, 330)
        depth.label = "Scatter length"
        depth.operation = "MULTIPLY_ADD"
        depth.inputs[1].default_value = 0.0006
        depth.inputs[2].default_value = 0.0009
        link(thin.outputs["Fac"], depth.inputs[0])
        link(depth.outputs[0], bs.inputs["Subsurface Scale"])
        normal = node("NormalMap", -400, -160)
        normal.uv_map = "GNM Mari"
        normal.inputs["Strength"].default_value = 0.92
        link(texture("normal", -840, -180), normal.inputs["Color"])
        link(normal.outputs[0], bs.inputs["Normal"])
        link(normal.outputs[0], bs.inputs["Coat Normal"])
        native_strain.attach(tree, normal, bs, images.get("strain"))
        wet = node("Math", -410, -460)
        wet.operation = "MULTIPLY"
        wet.inputs[1].default_value = 0.79
        link(texture("wet", -840, -520), wet.inputs[0])
        rim = node("Attribute", -1240, -520)
        rim.attribute_name = "Wet rim"
        film = node("Math", -190, -455)
        film.operation = "MAXIMUM"
        link(wet.outputs[0], film.inputs[0])
        link(rim.outputs["Fac"], film.inputs[1])
        link(film.outputs[0], bs.inputs["Coat Weight"])
        smooth = node("Math", -410, -710)
        smooth.operation = "MULTIPLY_ADD"
        # Widen the saliva highlights independently of the smooth tear rim.
        smooth.inputs[1].default_value = -0.210
        smooth.inputs[2].default_value = 0.271
        link(film.outputs[0], smooth.inputs[0])
        # The smooth conjunctival film and the broken saliva layer need
        # different angular spreads even when they have similar coverage.
        bank = node("Attribute", -870, -770)
        bank.attribute_name = "Lower lip"
        spread = node("Math", -190, -770)
        spread.operation = "MULTIPLY_ADD"
        spread.inputs[1].default_value = 0.138
        link(bank.outputs["Fac"], spread.inputs[0])
        link(smooth.outputs[0], spread.inputs[2])
        link(spread.outputs[0], bs.inputs["Coat Roughness"])
        attr = node("Attribute", -20, 650)
        attr.attribute_name = "Studio bust"
        neck = node("Attribute", -410, 920)
        neck.attribute_name = "Neck cut"
        back = node("NewGeometry", -670, 1020)
        interior = node("Math", -120, 985)
        interior.operation = "MULTIPLY"
        link(neck.outputs["Fac"], interior.inputs[0])
        link(back.outputs["Backfacing"], interior.inputs[1])
        mask = node("Math", 130, 830)
        mask.operation = "MAXIMUM"
        link(interior.outputs[0], mask.inputs[0])
        link(attr.outputs["Fac"], mask.inputs[1])
        cut = node("MixShader", 365, 160)
        link(mask.outputs[0], cut.inputs[0])
        link(bs.outputs[0], cut.inputs[1])
        link(node("BsdfTransparent", 100, -410).outputs[0], cut.inputs[2])
        link(cut.outputs[0], output.inputs[0])
    else:
        if label == "Oral tissue":
            normal = node("NormalMap", -400, -160)
            normal.uv_map = "GNM Mari"
            link(texture("normal", -840, -180), normal.inputs["Color"])
            link(normal.outputs[0], bs.inputs["Normal"])
            link(normal.outputs[0], bs.inputs["Coat Normal"])
            bs.inputs["Coat IOR"].default_value = 1.336
            bs.inputs["Coat Weight"].default_value = 0.36
            bs.inputs["Coat Roughness"].default_value = 0.155
            bs.inputs["Subsurface Weight"].default_value = 0.29
            bs.inputs["Subsurface Scale"].default_value = 0.00084
        if label == "Pigmented eyes":
            # The map holds the fibres and a shallow bowl. The bowl stands for
            # the light that the cornea focuses away from the lamp: the shadow
            # rays pass the dome unbent, so the path tracer cannot add it.
            normal = node("NormalMap", -400, -160)
            normal.uv_map = "GNM Mari"
            link(texture("normal", -840, -180), normal.inputs["Color"])
            link(normal.outputs[0], bs.inputs["Normal"])
        link(bs.outputs[0], output.inputs[0])
    return material


def _mesh(job):
    import bpy

    from gaussian_head.mesh import native_strain
    from gaussian_head.mesh.studio import similarity

    root = Path(job["surface"])
    with np.load(root / "neutral.npz", allow_pickle=False) as z:
        pos = z["vertices"]
        tri = z["triangles"]
        uv = z["triangle_uvs_udim"]
        tiles = z["triangle_udim_tiles"]
        mask = z["groups"][list(z["group_names"]).index("pupils")] > 0.5
        lower_lip = z["groups"][list(z["group_names"]).index("lower_lip")]
        ears = z["groups"][list(z["group_names"]).index("ears")]
        moisture = np.maximum.reduce(
            [
                z["groups"][list(z["group_names"]).index(name)]
                for name in ("eyelid_thickness", "eyelid_shrinkwrap")
            ]
        )
        vertex_tile = np.zeros(len(pos), "i4")
        vertex_tile[tri] = tiles[:, None]
    matrix = similarity(pos[mask].mean(0))

    def transform(p):
        return (p @ matrix[:3, :3].T + matrix[:3, 3]).astype("f4")

    vertices = transform(pos)
    mesh = bpy.data.meshes.new("L2 anatomy")
    mesh.vertices.add(len(vertices))
    mesh.vertices.foreach_set("co", vertices.ravel())
    mesh.loops.add(tri.size)
    mesh.loops.foreach_set("vertex_index", np.ascontiguousarray(tri, "i4").ravel())
    mesh.polygons.add(len(tri))
    mesh.polygons.foreach_set("loop_start", np.arange(0, tri.size, 3, dtype="i4"))
    mesh.polygons.foreach_set("use_smooth", np.ones(len(tri), bool))
    mesh.update(calc_edges=True)
    if mesh.validate(verbose=True):
        raise RuntimeError("Blender changed audited topology")
    layer = mesh.uv_layers.new(name="GNM Mari")
    layer.uv.foreach_set("vector", np.ascontiguousarray(uv, "f4").ravel())
    obj = bpy.data.objects.new("Articulated head", mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj["actor_to_world"] = matrix.ravel().tolist()
    obj["source_surface"] = str(root)
    obj["source_atlas"] = job["textures"]
    obj["wrinkle_weights"] = json.dumps(job["weights"])
    # Only trim the studio bust at the neck. The complete topology remains
    # in this object and in every independently audited pose.
    x, y, z = vertices.T
    end = 0.176 - 0.031 * (y / 0.085) ** 2 - 0.008 * ((x + 0.112) / 0.085) ** 2
    fade = np.where(z < -0.109, np.clip((-z - end + 0.0018) / 0.0036, 0, 1), 0)
    attr = mesh.attributes.new("Studio bust", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.asarray(fade, "f4"))
    attr = mesh.attributes.new("Neck cut", "FLOAT", "POINT")
    attr.data.foreach_set("value", np.asarray(z < -0.112, "f4"))
    bank = mesh.attributes.new("Lower lip", "FLOAT", "POINT")
    bank.data.foreach_set("value", np.clip(lower_lip, 0, 1).astype("f4"))
    thin = mesh.attributes.new("Thin cartilage", "FLOAT", "POINT")
    thin.data.foreach_set("value", np.clip(ears, 0, 1).astype("f4"))
    rim = mesh.attributes.new("Wet rim", "FLOAT", "POINT")
    rim.data.foreach_set("value", np.clip(moisture * 2.8, 0, 1).astype("f4"))
    images = {
        name: _texture(Path(job["textures"]), name)
        for name in ("albedo", "response", "normal", "wet")
    }
    images["strain"] = native_strain.load(Path(job["textures"]))
    for name in ("Skin", "Pigmented eyes", "Wet corneas", "Oral tissue"):
        mesh.materials.append(_shader(name, images))
    mesh.polygons.foreach_set(
        "material_index", np.array([0, 1, 2, 1, 2, 3, 3], "i4")[tiles - 1001]
    )
    # Use the Workbench two-sphere film profile on the real wet shell.
    # GNM already has a physical dome. Do not add its height twice.
    shell = (vertex_tile == 1003) | (vertex_tile == 1005)
    current = np.empty_like(vertices)
    mesh.vertices.foreach_get("normal", current.ravel())
    with np.load(job["optics"], allow_pickle=False) as data:
        ideal, rise = data["ideal"], data["rise"]
        aperture = mesh.attributes.new("Optical aperture", "FLOAT", "POINT")
        aperture.data.foreach_set("value", np.asarray(data["lens"], "f4"))
    amount = 0.58 * np.clip(rise / 0.0008, 0, 1)[:, None]
    current[shell] = (1 - amount) * current[shell] + amount * ideal
    current /= np.maximum(np.linalg.norm(current, axis=1, keepdims=True), 1e-8)
    current[~shell] = 0
    mesh.normals_split_custom_set_from_vertices(current.tolist())
    obj.shape_key_add(name="Basis")
    for name in job["poses"]:
        if name == "neutral":
            continue
        with np.load(root / "poses" / (name + ".npz"), allow_pickle=False) as pose:
            key = obj.shape_key_add(name=name, from_mix=False)
            key.data.foreach_set("co", transform(pose["vertices"]).ravel())
            key.value = 0.0
    return matrix


def _curves(job, matrix):
    from gaussian_head.mesh._support.strand_bridge import add_curves, dark_wave_material
    from gaussian_head.mesh._support.blender_runtime import hair_material

    scalp = add_curves(job["groom"], matrix, dark_wave_material())
    scalp.name = "Scalp"
    scalp["archive"] = job["groom"]
    material = hair_material()
    tree = material.node_tree
    shader = next(
        n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfHairPrincipled"
    )
    # An elliptical cross-section breaks up the broad grazing reflection
    # that otherwise turns an entire lash fan silver in a strict side view.
    shader.model = "HUANG"
    shader.parametrization = "COLOR"
    for key, value in {
        "Aspect Ratio": 0.86,
        "Roughness": 0.47,
        "IOR": 1.48,
        "Random Roughness": 0.19,
        "Offset": float(np.deg2rad(2.5)),
    }.items():
        shader.inputs[key].default_value = value
    color = tree.nodes.new("ShaderNodeAttribute")
    color.attribute_name = "hair_color"
    tree.links.new(color.outputs["Color"], shader.inputs["Color"])
    facial = add_curves(Path(job["fibers"]) / "neutral.npz", matrix, material)
    facial.name = "Facial fibers"
    facial["directory"] = job["fibers"]


def _link(scene, item, location, target):
    import bpy
    from mathutils import Vector

    obj = bpy.data.objects.new(item.name, item)
    scene.collection.objects.link(obj)
    obj.location = location
    obj.rotation_euler = (
        (Vector(target) - obj.location).to_track_quat("-Z", "Y").to_euler()
    )
    return obj


def _camera(scene, camera):
    from mathutils import Matrix

    from gaussian_head.mesh.studio import camera_matrix

    scene.camera.matrix_world = Matrix(camera_matrix(camera).tolist())
    sensor = scene.camera.data
    sensor.shift_x, sensor.shift_y = camera.get("shift", (0, 0))
    if "distance" in camera:
        sensor.type = "PERSP"
        sensor.sensor_fit = "HORIZONTAL"
        sensor.sensor_width = 36
        sensor.lens = sensor.sensor_width * camera["distance"] / camera["span"]
    else:
        sensor.type = "ORTHO"
        sensor.sensor_fit = "AUTO"
        sensor.ortho_scale = camera["span"]


def _lights(scene, projection, lighting):
    import bpy

    for obj in list(scene.objects):
        if obj.type == "LIGHT":
            lamp = obj.data
            bpy.data.objects.remove(obj, do_unlink=True)
            if not lamp.users:
                bpy.data.lights.remove(lamp)

    def area(name, point, power, width, target=(0, 0, -0.028)):
        lamp = bpy.data.lights.new(name, "AREA")
        lamp.shape = "DISK"
        lamp.energy = power
        lamp.size = width
        return _link(scene, lamp, point, target)

    if lighting == "window":
        # High, warm side key. Keep the reflected panes separate from the
        # broad source so catchlights do not overexpose the surrounding skin.
        key = area("Soft key", (0.61, -0.45, 0.428), 31.4, 0.43)
        key.data.color = (1.0, 0.941, 0.855)
        key.visible_glossy = False
        sky = area("Skylight", (0.5, 0.58, 0.19), 3.4, 0.66)
        sky.data.color = (0.91, 0.938, 1.0)
        sky.visible_glossy = False
        fill = area("Reflector", (0.49, 0.07, -0.32), 0.54, 0.51)
        fill.visible_glossy = False
        rim = area("Edge", (-0.39, 0.39, 0.49), 7.9, 0.42)
        rim.data.color = (0.90, 0.966, 1.0)
        edge = area("Strip", (-0.30, -0.48, 0.24), 5.2, 0.16)
        edge.data.shape = "RECTANGLE"
        edge.data.size_y = 0.53
        edge.visible_diffuse = edge.visible_transmission = False
        for i in range(5):
            offset = i - 2
            point = (0.55 + 0.027 * offset, -0.24 + 0.048 * offset, 0.296)
            pane = area(f"Pane {i + 1}", point, 2.8, 0.047, (0, 0, 0))
            pane.data.shape = "RECTANGLE"
            pane.data.size_y = 0.315 - 0.032 * offset**2
            pane.data.color = (0.805, 0.927, 1.0)
            pane.visible_diffuse = pane.visible_transmission = False
        return
    if lighting == "daylight":
        # Fixed softbox and sky bounce. The louvres give a recognizable
        # corneal reflection without directional stripes on the cheeks.
        sun = area("Softbox", (0.55, -0.44, 0.39), 26.5, 0.475)
        sun.data.color = (1.0, 0.946, 0.887)
        sun.visible_glossy = False
        sky = area("Ambient fill", (0.56, 0.51, 0.21), 4.1, 0.72)
        sky.data.color = (0.861, 0.935, 1.0)
        sky.visible_glossy = False
        floor = area("Ground", (0.43, -0.23, -0.46), 0.66, 0.52)
        floor.visible_glossy = False
        for side in (-1, 1):
            rim = area(f"Rim {side}", (-0.49, 0.39 * side, 0.32), 3.7, 0.39)
            rim.data.color = (0.89, 0.94, 1.0)
        for i in range(-2, 3):
            point = (0.5, -0.16 + 0.057 * i, 0.252 - 0.008 * i)
            lamp = area(f"Reflection {i}", point, 3.8, 0.053, (0, 0, 0))
            lamp.data.shape = "RECTANGLE"
            lamp.data.size_y = 0.293 - 0.025 * i * i
            lamp.data.color = (0.803, 0.924, 1)
            lamp.visible_diffuse = lamp.visible_transmission = False
        return
    if lighting == "portrait":
        # A broad vertical window with separate catchlight and contour cards.
        # Fixed in world space so changes in facial illumination survive turns.
        window = area("North window", (0.68, -0.51, 0.385), 33.8, 0.44)
        window.data.shape = "RECTANGLE"
        window.data.size_y = 0.56
        window.data.color = (1.0, 0.957, 0.902)
        sky = area("Sky fill", (0.44, 0.46, 0.18), 3.2, 0.58)
        sky.data.color = (0.82, 0.913, 1.0)
        sky.visible_glossy = False
        bounce = area("Floor bounce", (0.51, -0.16, -0.32), 0.56, 0.54)
        bounce.visible_glossy = False
        rim = area("Hair edge", (-0.49, 0.25, 0.42), 6.6, 0.52)
        rim.data.color = (0.864, 0.908, 1.0)
        strip = area("Hair strip", (-0.38, -0.40, 0.21), 4.8, 0.17)
        strip.data.shape = "RECTANGLE"
        strip.data.size_y = 0.66
        strip.visible_diffuse = strip.visible_transmission = False
        card = area("Window reflection", (0.47, -0.14, 0.163), 1.6, 0.18, (0, 0, 0))
        card.data.color = (0.875, 0.93, 1.0)
        card.visible_diffuse = card.visible_transmission = False
        return
    if lighting != "studio":
        side = -1 if lighting == "left" else 1
        area("Reversed key", (0.46, side * 0.62, 0.29), 38, 0.34)
        return
    area("Key", (0.63, -0.46, 0.50), 26, 0.54)
    area("Fill", (0.48, 0.51, 0.27), 4.3, 0.65).visible_glossy = False
    area("Edge", (-0.48, 0.24, 0.48), 6, 0.46)
    card = area("Studio window", (0.52, -0.24, 0.24), 4.5, 0.30, (0, 0, 0))
    card.data.color = (0.86, 0.93, 1.0)
    card.visible_diffuse = card.visible_transmission = False
    target = np.asarray(projection["center"])[[2, 0, 1]]
    edge = area("Hair reflection", (-0.57, -0.36, 0.10), 10, 0.34, target)
    edge.data.shape = "RECTANGLE"
    edge.data.size_y = 0.65
    edge.visible_diffuse = edge.visible_transmission = False


def assemble(job):
    import bpy

    from gaussian_head.mesh import native_motion

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 192
    scene.cycles.use_adaptive_sampling = False
    scene.cycles.use_denoising = False
    scene.cycles.max_bounces = 7
    scene.cycles.transparent_max_bounces = 12
    scene.render.resolution_x = scene.render.resolution_y = 4096
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.exposure = job["exposure"]
    scene.view_settings.view_transform = "AgX"
    scene.view_settings.look = "AgX - Medium High Contrast"
    scene.world = bpy.data.worlds.new("Soft studio")
    scene.world.use_nodes = True
    tree = scene.world.node_tree
    bg = tree.nodes.get("Background")
    bg.inputs["Strength"].default_value = 1
    path = tree.nodes.new("ShaderNodeLightPath")
    mix = tree.nodes.new("ShaderNodeMixRGB")
    mix.inputs[1].default_value = (0.26, 0.26, 0.26, 1)
    mix.inputs[2].default_value = (1.32, 1.30, 1.28, 1)
    tree.links.new(path.outputs["Is Camera Ray"], mix.inputs[0])
    tree.links.new(mix.outputs[0], bg.inputs["Color"])
    camera = bpy.data.cameras.new("Registered portrait")
    camera.type = "ORTHO"
    camera.clip_start = 0.01
    scene.camera = _link(scene, camera, (1, 0, 0), (0, 0, 0))
    _camera(scene, job["cameras"]["front"])
    _lights(scene, job["cameras"]["front"], "studio")
    matrix = _mesh(job)
    _curves(job, matrix)
    obj = scene.objects["Articulated head"]
    keys = obj.data.shape_keys
    native_motion.creases(obj.data.materials[0], keys, job["textures"], job["weights"])
    left = None
    if "skin-motion.npz" in job["inputs"]:
        from gaussian_head.mesh.skin_motion import load

        root = Path(job["surface"])
        motion = load(
            root / "skin-motion.npz",
            job["inputs"],
            job["poses"],
            len(obj.data.vertices),
        )
        if motion.weights != job["weights"]:
            raise ValueError("Changed motion controls")
        with np.load(root / "neutral.npz", allow_pickle=False) as source:
            names = list(source["group_names"])
            groups = source["groups"]
            skin = groups[names.index("skin_exterior")] > 0.5
            left = groups[names.index("left")].astype("f4")
        native_motion.compression(obj, motion, skin)
    if job.get("surface_film"):
        from gaussian_head.mesh.native_film import apply

        apply(
            obj, matrix, Path(job["textures"]) / "film.npz", job["weights"], left=left
        )
    native_motion.fibers(scene.objects["Facial fibers"], keys, matrix)
    native_motion.animate(scene, keys, job.get("timeline"))
    scene["portrait_inputs"] = json.dumps(job["inputs"], sort_keys=True)
    _pose(scene, "neutral")
    bpy.context.view_layer.update()
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(
        filepath=job["blend"], compress=True, relative_remap=False
    )


def snapshot(scene):
    import bpy

    obj = scene.objects["Articulated head"]
    return {
        "blender": bpy.app.version_string,
        "vertices": len(obj.data.vertices),
        "triangles": len(obj.data.polygons),
        "actor_to_world": list(obj["actor_to_world"]),
        "keys": list(obj.data.shape_keys.key_blocks.keys()),
        "active_keys": {
            k.name: k.value for k in list(obj.data.shape_keys.key_blocks)[1:] if k.value
        },
        "materials": [m.name for m in obj.data.materials],
        "maps": {
            im.name: [t.number for t in im.tiles]
            for im in bpy.data.images
            if im.source == "TILED"
        },
        "curves": {
            o.name: len(o.data.curves) for o in scene.objects if o.type == "CURVES"
        },
    }


def _pose(scene, name):
    import bpy

    from gaussian_head.mesh import native_strain
    from gaussian_head.mesh._support.strand_bridge import transport

    obj = scene.objects["Articulated head"]
    keys = obj.data.shape_keys.key_blocks
    if "pose_frames" in scene:
        if name not in scene["pose_frames"]:
            raise ValueError(f"No tested frame for {name}")
        scene.frame_set(scene["pose_frames"][name])
    for key in list(keys)[1:]:
        key.value = float(key.name == name)
    native_strain.pose(obj, Path(obj["source_surface"]), name)
    bpy.context.view_layer.update()
    matrix = np.array(obj["actor_to_world"]).reshape(4, 4)
    facial = scene.objects["Facial fibers"]
    if not facial.modifiers:
        with np.load(
            Path(facial["directory"]) / (name + ".npz"), allow_pickle=False
        ) as f:
            points = f["points"] @ matrix[:3, :3].T + matrix[:3, 3]
            facial.data.position_data.foreach_set(
                "vector", np.asarray(points, "f4").ravel()
            )
            facial.data.update_tag()
    scalp = scene.objects["Scalp"]
    if scalp.hide_render:
        return
    with np.load(scalp["archive"], allow_pickle=False) as f:
        host, bary = f["host"], f["bary"]
        bind = np.column_stack([bary[:, 1:], np.zeros(len(host))])
        tri = np.empty((len(obj.data.polygons), 3), "i4")
        obj.data.loops.foreach_get("vertex_index", tri.ravel())

        def coordinates(key):
            p = np.empty((len(obj.data.vertices), 3), "f4")
            keys[key].data.foreach_get("co", p.ravel())
            return p

        p = f["points"] @ matrix[:3, :3].T + matrix[:3, 3]
        if name != "neutral":
            p = transport(
                p.reshape(len(host), -1, 3),
                host,
                bind,
                coordinates("Basis"),
                coordinates(name),
                tri,
            )
        scalp.data.position_data.foreach_set(
            "vector", np.ascontiguousarray(p, "f4").ravel()
        )
        scalp.data.update_tag()


def _passes(scene):
    """Expose the separate light paths and texture signal for a key test."""
    layer = scene.view_layers[0]
    layer.use_pass_diffuse_color = True
    layer.use_pass_diffuse_direct = True
    layer.use_pass_diffuse_indirect = True
    layer.use_pass_glossy_direct = True
    layer.use_pass_glossy_indirect = True
    layer.use_pass_glossy_color = True
    layer.use_pass_normal = True
    shader = scene.objects["Articulated head"].data.materials[0].node_tree
    principled = next(n for n in shader.nodes if n.type == "BSDF_PRINCIPLED")
    for name, socket, kind in (
        ("Pigment", "Base Color", "COLOR"),
        ("Response", "Roughness", "VALUE"),
    ):
        aov = layer.aovs.add()
        aov.name = name
        aov.type = kind
        node = shader.nodes.new("ShaderNodeOutputAOV")
        node.aov_name = name
        shader.links.new(
            principled.inputs[socket].links[0].from_socket, node.inputs[kind.title()]
        )


def _expose(scene, out, tag, passes):
    import bpy

    settings = scene.render.image_settings
    if passes:
        if hasattr(settings, "media_type"):
            settings.media_type = "MULTI_LAYER_IMAGE"
        settings.file_format = "OPEN_EXR_MULTILAYER"
        settings.color_depth = "16"
        settings.exr_codec = "ZIP"
        scene.render.filepath = str(out / (tag + ".exr"))
        bpy.ops.render.render(write_still=True)
        if hasattr(settings, "media_type"):
            settings.media_type = "IMAGE"
        settings.file_format = "PNG"
        settings.color_mode = "RGB"
        settings.color_depth = "8"
        bpy.data.images["Render Result"].save_render(
            str(out / (tag + ".png")), scene=scene
        )
    else:
        scene.render.filepath = str(out / (tag + ".png"))
        bpy.ops.render.render(write_still=True)


def worker(job):
    import bpy

    from gaussian_head.mesh._support.blender_runtime import local_cycles_device, optix_tile_size
    from gaussian_head.mesh.provenance import (
        digest,
        exposure,
        fingerprint,
        inputs,
        require_inputs,
    )

    out = Path(job["output"])
    if job["operation"] == "assemble":
        assemble(job)
    else:
        bpy.ops.wm.open_mainfile(
            filepath=job["blend"], load_ui=False, use_scripts=False
        )
    identity = digest(Path(job["blend"]))
    scene = bpy.context.scene
    obj = scene.objects["Articulated head"]
    sources = inputs(
        obj["source_surface"],
        obj["source_atlas"],
        scene.objects["Facial fibers"]["directory"],
        scene.objects["Scalp"]["archive"],
        ["neutral", *list(obj.data.shape_keys.key_blocks.keys())[1:]],
    )
    require_inputs(sources, json.loads(scene["portrait_inputs"]))
    key = fingerprint(sources)
    if not np.isclose(scene.view_settings.exposure, job["exposure"], atol=1e-6, rtol=0):
        raise ValueError("Saved scene and reference exposure differ")
    if job["operation"] != "render":
        info = snapshot(scene)
        info["blend_sha256"] = identity
        info["inputs"] = sources
        info["inputs_sha256"] = key
        if job["operation"] == "verify":
            from gaussian_head.mesh.native_audit import audit

            info["audit"] = audit(scene)
        (out / (job["operation"] + ".json")).write_text(
            json.dumps(info, indent=2), encoding="utf8"
        )
        return
    devices = local_cycles_device(scene)
    scene.cycles.seed = job["seed"]
    scene.cycles.samples = job["samples"]
    scene.cycles.use_denoising = job["denoise"]
    if scene.cycles.device == "GPU":
        scene.cycles.use_auto_tile = True
        scene.cycles.tile_size = optix_tile_size()
    scene.render.resolution_x = scene.render.resolution_y = job["size"]
    scene.render.use_border = False
    crop = job.get("crop")
    if crop:
        a, b, c, d = np.asarray(crop, dtype=float) / job["size"]
        scene.render.use_border = True
        scene.render.use_crop_to_border = True
        scene.render.border_min_x = a
        scene.render.border_max_x = c
        scene.render.border_min_y = 1 - d
        scene.render.border_max_y = 1 - b
    scene.objects["Scalp"].hide_render = not job["scalp"]
    if job["passes"]:
        _passes(scene)
    lights = ("left", "right") if job["lighting"] == "pair" else (job["lighting"],)
    for pose in job["poses"]:
        _pose(scene, pose)
        from itertools import product

        for view, light in product(job["shots"], lights):
            camera = job["cameras"][view]
            _camera(scene, camera)
            _lights(scene, camera, light)
            tag = f"{pose}-{view}-{light}"
            _expose(scene, out, tag, job["passes"])
            info = snapshot(scene)
            expected = {} if pose == "neutral" else {pose: 1.0}
            if info["active_keys"] != expected:
                raise ValueError(f"Rendered expression is inconsistent with {pose}")
            bg = scene.world.node_tree.nodes["Background"]
            world_color = bg.inputs["Color"].links[0].from_node
            light_path = world_color.inputs[0].links[0].from_socket
            receipt = dict(
                **info,
                frame=scene.frame_current,
                camera_world=[list(row) for row in scene.camera.matrix_world],
                camera_span=scene.camera.data.ortho_scale,
                transform=scene.view_settings.view_transform,
                render_device=scene.cycles.device,
                pose=pose,
                view=view,
                projection=camera,
                devices=devices,
                pixels=[scene.render.resolution_x, scene.render.resolution_y],
                crop=crop,
                samples=scene.cycles.samples,
                denoise=scene.cycles.use_denoising,
                seed=scene.cycles.seed,
                ev=scene.view_settings.exposure,
                look=scene.view_settings.look,
                lighting=light,
                scalp=job["scalp"],
                passes=job["passes"],
                source=job["blend"],
                blend_sha256=identity,
                inputs_sha256=key,
                neutral_sha256=sources["neutral.npz"],
                output_sha256=exposure(out / tag, job["passes"]),
                world={
                    "strength": bg.inputs["Strength"].default_value,
                    "background": list(world_color.inputs[2].default_value),
                    "environment": list(world_color.inputs[1].default_value),
                    "mode": world_color.blend_type,
                    "factor": light_path.name,
                },
                bounces=[
                    scene.cycles.max_bounces,
                    scene.cycles.transparent_max_bounces,
                ],
                adaptive=scene.cycles.use_adaptive_sampling,
                light_matrices={
                    o.name: [list(row) for row in o.matrix_world]
                    for o in scene.objects
                    if o.type == "LIGHT"
                },
                illumination=[
                    {
                        "shape": o.data.shape,
                        "size": o.data.size,
                        "size_y": o.data.size_y,
                        "color": list(o.data.color),
                        "diffuse": o.visible_diffuse,
                        "glossy": o.visible_glossy,
                        "transmission": o.visible_transmission,
                    }
                    for o in scene.objects
                    if o.type == "LIGHT"
                ],
                lights={
                    o.name: [list(o.location), o.data.energy]
                    for o in scene.objects
                    if o.type == "LIGHT"
                },
            )
            (out / (tag + ".json")).write_text(
                json.dumps(receipt, indent=2), encoding="utf8"
            )


if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    worker(
        json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text(encoding="utf8"))
    )
