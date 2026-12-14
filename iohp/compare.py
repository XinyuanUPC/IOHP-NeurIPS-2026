import bpy, numpy as np
from .solver import walkers, frustum, front_corners
from .body import eye
from .geometry import hits
from .render import capsule, material


def obstacles(items, exclude):
    boxes = [o.world() for k, o in items.items() if k not in exclude]
    return np.vstack(boxes) if boxes else np.empty((0, 2, 3))


def interference(q, items):
    c = q.world()
    b = obstacles(items, q.excluded())
    return hits(c, b)[2].sum() if len(b) else 0


def pathways(items, limit=1.05):
    main = [o for o in items.values() if o.primary]
    if sum(o.wall < 0 for o in main) < 2:
        return {}
    boxes = np.vstack([o.world() for o in main if o.wall < 0])
    return {
        pair: (c, hits(c, boxes)[2].sum()) for pair, c in walkers(main, True, limit)
    }


def compare(scene, items, proxies, control, control_proxies, out):
    from mathutils import Vector

    scene.cycles.samples = 5
    scene.render.resolution_x = 1140
    scene.render.resolution_y = 990
    camera = scene.camera
    target = bpy.data.objects["Floor"].location.copy()
    target.z = 0.82
    camera.location = target + Vector((1.8, -7.6, 10.8))
    camera.rotation_euler = (
        (target - camera.location).to_track_quat("-Z", "Y").to_euler()
    )
    camera.data.ortho_scale = max(bpy.data.objects["Floor"].dimensions) * 1.49
    bad = material("Blocked", (0.96, 0.026, 0.018))
    good = material("Clear", (0.012, 0.46, 0.40))
    unit = material("Joint action", (1.0, 0.35, 0.015))
    regular = material("Observer", (0.07, 0.28, 0.75))
    guides = bpy.data.collections.new("Comparison")
    scene.collection.children.link(guides)

    def show(c, mat):
        for row in c:
            capsule(guides, "IOHP", row, mat)

    def save(name):
        scene.render.filepath = str(out / (name + ".png"))
        bpy.ops.render.render(write_still=True)
        for o in list(guides.objects):
            bpy.data.objects.remove(o, do_unlink=True)

    def status(d):
        return bad if d > 1e-5 else good

    paths = pathways(control)
    after = pathways(items, np.inf)
    common = paths.keys() & after.keys()
    pair = (
        max(sorted(common), key=lambda k: paths[k][1] - after[k][1]) if common else None
    )
    affected = max(
        range(len(proxies)), key=lambda i: interference(control_proxies[i], control)
    )
    for label, objects, people in [
        ("physical", control, control_proxies),
        ("iohp", items, proxies),
    ]:
        for key, obj in objects.items():
            bpy.data.objects[key].location = obj.pos
        for i, q in enumerate(people):
            c = q.world()
            if q.kind == "IU":
                show(c, unit)
            elif i == affected:
                show(c, status(interference(q, objects)))
            if q.kind == "V":
                start = eye(c)
                corners = front_corners(q.host)
                b = obstacles(objects, q.excluded())
                mat = status(max(frustum(start, corners, b)[0])) if len(b) else good
                show(c, regular)
                for corner in corners:
                    capsule(guides, "Sight", np.r_[start, corner, 0.011], mat)
        save(label)
        if pair:
            c, depth = pathways(objects, np.inf)[pair]
            show(c, status(depth))
            save(label + "_walk")
    shot = 0
    scene.render.resolution_x = 1000
    scene.render.resolution_y = 780
    scene.cycles.samples = 9
    for q in proxies:
        if q.kind != "IU":
            continue
        for obj in items.values():
            for part in bpy.data.objects[obj.id].children:
                part.hide_render = obj.group != q.host.group
        for obj in scene.objects:
            if obj.name.startswith("Wall"):
                obj.hide_render = True
        center = Vector((q.host.pos + q.target.pos) * 0.5)
        center.z = 0.76
        side = Vector(q.host.R[:, 0]) * (-1 if q.hand == 7 else 1)
        camera.location = (
            center + side * 4.8 - Vector(q.host.front) * 1.85 + Vector((0, 0, 1.8))
        )
        camera.rotation_euler = (
            (center - camera.location).to_track_quat("-Z", "Y").to_euler()
        )
        camera.data.ortho_scale = max(2.42, 1.3 * max(q.host.size))
        show(q.world(), unit)
        shot += 1
        save(f"contact_{shot}")
