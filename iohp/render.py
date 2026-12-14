import bpy, numpy as np
from mathutils import Vector


def material(name, color):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.diffuse_color = (*color, 1)
    bs = m.node_tree.nodes.get("Principled BSDF")
    bs.inputs["Base Color"].default_value = (*color, 1)
    bs.inputs["Roughness"].default_value = 0.62
    return m


def surface(floor, textures=None):
    m = material("Oak" if floor else "Plaster", (0.68, 0.66, 0.61))
    nodes = m.node_tree.nodes
    link = m.node_tree.links.new
    bs = nodes.get("Principled BSDF")
    coord = nodes.new("ShaderNodeTexCoord")
    if textures:
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(textures[int(floor)]), check_existing=True)
        tex.projection = "BOX"
        link(
            coord.outputs["Object" if textures[2] == "tile" else "Generated"],
            tex.inputs["Vector"],
        )
        link(tex.outputs["Color"], bs.inputs["Base Color"])
        return m
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 4 if floor else 92
    scale = nodes.new("ShaderNodeVectorMath")
    scale.operation = "MULTIPLY"
    scale.inputs[1].default_value = (0.55, 12, 1) if floor else (1, 1, 1)
    link(coord.outputs["Object"], scale.inputs[0])
    link(scale.outputs[0], noise.inputs[0])
    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.18
    bump.inputs["Distance"].default_value = 0.004
    link(noise.outputs[0], bump.inputs["Height"])
    link(bump.outputs[0], bs.inputs["Normal"])
    if floor:
        tile = nodes.new("ShaderNodeTexBrick")
        tile.inputs["Scale"].default_value = 1
        tile.inputs["Mortar Size"].default_value = 0.0018
        tile.inputs["Brick Width"].default_value = 1.5
        tile.inputs["Row Height"].default_value = 0.185
        tile.inputs["Color1"].default_value = (0.47, 0.285, 0.145, 1)
        tile.inputs["Color2"].default_value = (0.68, 0.49, 0.30, 1)
        tile.inputs["Mortar"].default_value = (0.19, 0.11, 0.06, 1)
        link(coord.outputs["Object"], tile.inputs[0])
        mix = nodes.new("ShaderNodeMixRGB")
        mix.blend_type = "MULTIPLY"
        mix.inputs[0].default_value = 0.55
        link(tile.outputs[0], mix.inputs[1])
        link(noise.outputs[0], mix.inputs[2])
        link(mix.outputs[0], bs.inputs["Base Color"])
    return m


def cube(name, pos, size, mat, hide=False):
    bpy.ops.mesh.primitive_cube_add(size=1, location=pos)
    o = bpy.context.object
    o.name = name
    o.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    o.visible_camera = not hide
    return o


def capsule(collection, name, row, mat):
    a, b = Vector(row[:3]), Vector(row[3:6])
    r = row[6]
    length = (b - a).length
    ring = 20
    angles = np.linspace(-np.pi / 2, 0, 7)
    levels = [(r * np.cos(t), r * np.sin(t)) for t in angles] + [
        (r * np.cos(t), length - r * np.sin(t)) for t in angles[::-1]
    ]
    verts = [
        (radius * np.cos(t), radius * np.sin(t), z)
        for radius, z in levels
        for t in np.arange(ring) * 2 * np.pi / ring
    ]
    faces = []
    for i in range(len(levels) - 1):
        for j in range(ring):
            u = i * ring + j
            v = i * ring + (j + 1) % ring
            faces.append((u, v, v + ring, u + ring))
    data = bpy.data.meshes.new(name)
    data.from_pydata(verts, [], faces)
    data.materials.append(mat)
    for p in data.polygons:
        p.use_smooth = True
    o = bpy.data.objects.new(name, data)
    collection.objects.link(o)
    o.location = a
    o.rotation_mode = "QUATERNION"
    o.rotation_quaternion = Vector((0, 0, 1)).rotation_difference(b - a)


def draw(items, proxies, room, out, render, control, control_proxies, textures=None):
    scene = bpy.context.scene
    for o in items.values():
        o.mesh.show(o.id, o.pos, o.yaw)

    x, y, z = room
    wall = surface(False, textures)
    cube("Floor", (x / 2, y / 2, -0.055), (x, y, 0.11), surface(True, textures))
    screen = next((q.host for q in proxies if q.kind == "V"), None)
    front = screen.front if screen else np.array([0, -1.0, 0])
    offset = front * 8 + np.cross([0, 0, 1], front) * 4.6
    for k in range(2):
        for sign in (-1, 1):
            pos = room / 2
            pos[k] += sign * (room[k] + 0.1) / 2
            dims = room.copy()
            dims[k] = 0.1
            cube("Wall", pos, dims, wall, offset[k] * sign > 0)
    root = bpy.data.collections.new("IOHP")
    scene.collection.children.link(root)
    root.hide_viewport = True
    root.hide_render = True
    colors = [
        material("Interaction", (0.05, 0.47, 0.68)),
        material("Unit", (0.95, 0.28, 0.055)),
    ]
    for q in proxies:
        name = q.host.id + " " + q.kind
        group = bpy.data.collections.new(name)
        root.children.link(group)
        group.hide_viewport = q.kind == "S" and any(
            p.host == q.host and p.kind == "IU" for p in proxies
        )
        for row in q.world():
            capsule(group, name, row, colors[int(q.kind == "IU")])
    target = Vector((x / 2, y / 2, 1.35))
    bpy.ops.object.camera_add(location=target + Vector(offset) + Vector((0, 0, 6.8)))
    camera = scene.camera = bpy.context.object
    camera.rotation_euler = (
        (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.type = "ORTHO"
    camera.data.ortho_scale = max(x, y) * 1.46
    scene.world = bpy.data.worlds.new("Daylight")
    scene.world.color = (0.68, 0.72, 0.8)
    scene.world.use_nodes = True
    scene.world.node_tree.nodes["Background"].inputs[0].default_value = (
        0.76,
        0.81,
        0.89,
        1,
    )
    scene.world.node_tree.nodes["Background"].inputs[1].default_value = 0.45
    for loc, energy, size in [
        ((x * 0.28, y * 0.33, z + 0.25), 230, 3),
        ((x * 0.8, y * 0.76, z + 0.15), 130, 2),
    ]:
        bpy.ops.object.light_add(type="AREA", location=loc)
        light = bpy.context.object
        light.data.energy = energy
        light.data.shape = "DISK"
        light.data.size = size
    from .body import eye
    from .solver import walkers, front_corners

    for pair, c in walkers([o for o in items.values() if o.primary], True):
        group = bpy.data.collections.new("Walk " + " ".join(pair))
        root.children.link(group)
        group.hide_viewport = True
        for row in c:
            capsule(group, "Walk", row, colors[0])
    for q in proxies:
        if q.kind != "V":
            continue
        group = bpy.data.collections.new("View " + q.host.id)
        root.children.link(group)
        start = eye(q.world())
        for corner in front_corners(q.host):
            capsule(group, "View", np.r_[start, corner, 0.011], colors[0])
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 10
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 1440
    scene.render.resolution_y = 1120
    scene.render.resolution_percentage = 100
    scene.render.filepath = "//preview.png"
    scene.render.image_settings.file_format = "PNG"
    for area in bpy.context.screen.areas:
        if area.type == "VIEW_3D":
            area.spaces.active.region_3d.view_perspective = "CAMERA"
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "scene.blend"), compress=True)
    if render:
        bpy.ops.render.render(write_still=True)
        camera.location = (x / 2, y / 2, 10)
        camera.rotation_euler = (0, 0, 0)
        camera.data.ortho_scale = x + 0.54
        scene.render.resolution_y = round(1440 * (y + 0.54) / (x + 0.54))
        scene.render.filepath = str(out / "plan.png")
        bpy.ops.render.render(write_still=True)
        from .compare import compare

        compare(scene, items, proxies, control, control_proxies, out)
