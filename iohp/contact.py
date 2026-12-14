from dataclasses import dataclass
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from .body import body, rot, shift, envelope, eye, stand
from .geometry import hits, bounds, first_contact


@dataclass(eq=False)
class Item:
    id: str
    mesh: object
    pos: np.ndarray
    yaw: float
    group: int
    wall: int = -1
    primary: bool = True

    def __post_init__(self):
        self.R = rot(self.yaw)
        self.boxes = np.array(
            [
                bounds(np.array(np.meshgrid(*b.T)).reshape(3, -1).T @ self.R.T)
                for b in self.mesh.boxes
            ]
        )
        self.front = -self.R[:, 1]
        self.size = np.abs(self.R) @ self.mesh.size

    def world(self):
        return self.boxes + self.pos

    def ray(self, p, d):
        q, _, _, _ = self.mesh.tree.ray_cast(
            Vector((p - self.pos) @ self.R), Vector(d @ self.R)
        )
        return None if q is None else self.pos + self.R @ np.array(q)


@dataclass(eq=False)
class Proxy:
    host: Item
    kind: str
    pose: list
    yaw: float
    local: np.ndarray
    target: object = None
    goal: object = None
    hand: int = -1
    point: object = None

    def world(self):
        return shift(self.local, self.host.pos)

    def excluded(self):
        return [o.id for o in (self.host, self.target, self.goal) if o is not None]


def approach(c, item, direction, limit=4):
    local = c.copy()
    local[:, :6] = ((c[:, :6].reshape(-1, 3) - item.pos) @ item.R).reshape(-1, 6)
    d = direction @ item.R
    samples = []
    for a, b, r in zip(local[:, :3], local[:, 3:6], local[:, 6]):
        samples.extend(
            (Vector(p), r)
            for p in np.linspace(a, b, int(np.ceil(np.linalg.norm(a - b) / 0.009)) + 1)
        )

    def gap(t):
        v = Vector(t * d)
        return min(item.mesh.tree.find_nearest(p + v)[3] - r for p, r in samples)

    return first_contact(gap, limit, 0.009) * direction


def initialize(meta, plan, assets, index):
    room = np.array(meta["room"], float)
    items = {}
    proxies = []
    for i, (spec, layout) in enumerate(
        zip(plan["Pr"], plan["layouts"][index], strict=True)
    ):
        key, name, kind, preset, wall, *opts = spec
        x, y, yaw = layout
        pos = np.array([x, y, opts[1] if len(opts) > 1 else 0.0], float)
        o = Item(
            key, assets[name].scaled(plan.get("scales", {}).get(key, 1)), pos, yaw, i
        )
        if wall:
            n = (
                -o.front
                if wall == 1
                else np.array(
                    dict(
                        left=[-1, 0, 0],
                        right=[1, 0, 0],
                        front=[0, -1, 0],
                        back=[0, 1, 0],
                    )[wall]
                )
            )
            k = o.wall = int(abs(n).argmax())
            pos[k] = (room[k] if n[k] > 0 else 0) - np.sign(n[k]) * o.size[k] / 2
        items[key] = o
        pose = plan["poses"][preset]
        h = plan.get("R_h", {}).get(key, yaw + (180 if kind == "S" else 0))
        c = body(pose, h)
        if kind == "S":
            c = shift(
                c,
                pos
                + o.front * plan.get("seat", {}).get(key, 0.105)
                + [0, 0, o.size[2] + 0.2],
            )
            c = shift(c, approach(c, o, np.array([0.0, 0.0, -1.0])))
        elif kind == "A":
            c = shift(
                c,
                [*pos[:2], 0]
                + o.front * (o.mesh.size[1] / 2 + 1.65)
                + o.R[:, 0] * plan.get("approach_offset", {}).get(key, 0),
            )
            c = shift(c, approach(c, o, -o.front))
        elif kind == "V":
            c = shift(c, [*pos[:2], 0] + o.front * opts[0])
        else:
            raise ValueError(kind)
        proxies.append(Proxy(o, kind, pose, h, shift(c, -pos)))
    from .units import align_units, refine_units

    align_units(items, proxies, plan, room)
    place_small(items, proxies, plan, assets, room, meta["seed"] + index)
    refine_units(items, proxies, plan)
    for key, preset, distance in plan.get("views", []):
        o = items[key]
        pose = plan["poses"][preset]
        c = shift(body(pose, o.yaw), [*o.pos[:2], 0] + o.front * distance)
        proxies.append(Proxy(o, "V", pose, o.yaw, shift(c, -o.pos)))
    for key, _, _, _, required, *_ in plan["Se"]:
        if not required:
            continue
        o = items[key]
        if any(q.kind == "V" and q.host is o for q in proxies):
            continue
        if o.wall >= 0:
            from .solver import frustum, front_corners

            boxes = np.vstack(
                [item.world() for item in items.values() if item is not o]
            )
            choices = []
            for distance in np.linspace(0.6, min(2.4, room[o.wall] - 0.4), 13):
                c = shift(body(stand, o.yaw), [*o.pos[:2], 0] + o.front * distance)
                obstruction = np.maximum(
                    frustum(eye(c), front_corners(o), boxes)[0], 0
                ).sum()
                collision = hits(c, boxes)[2].sum()
                choices.append((obstruction + collision, abs(distance - 1.2), c))
            c = min(choices, key=lambda item: item[:2])[2]
            proxies.append(Proxy(o, "V", stand, o.yaw, shift(c, -o.pos)))
        else:
            o.viewer = next(q for q in proxies if q.host.id == o.support[0])
    return items, proxies, room


def visible(c, b, others):
    origin = eye(c)
    for point in np.array(np.meshgrid(*b.T)).reshape(3, -1).T:
        d = point - origin
        for obj in others:
            h = obj.ray(origin, d)
            if h is not None and np.linalg.norm(h - origin) < np.linalg.norm(d) - 1e-4:
                return False
    return True


def place_small(items, proxies, plan, assets, room, seed):
    rng = np.random.default_rng(seed)
    specs = {row[0]: row[1:] for row in plan["Se"]}
    if sorted(specs) != sorted(x[2] for x in plan["Re"]):
        raise ValueError("Invalid Re")
    for support, mode, key in plan["Re"]:
        name, align, scale, vis, *uv = specs[key]
        if scale != 1:
            raise ValueError("Retrieval scale")
        mesh = assets[name].scaled(plan.get("scales", {}).get(key, 1))
        if support.startswith("wall"):
            k = int(support[4:])
            yaw = [180, 90, 0, 270][k]
            size = np.abs(rot(yaw)) @ mesh.size
            u, v = uv or [0.5, 0.5]
            p = np.array([room[0] * u, room[1] * u, (room[2] - size[2]) * v])
            axis = [1, 0, 1, 0][k]
            p[axis] = size[axis] / 2 if k in (0, 3) else room[axis] - size[axis] / 2
            items[key] = Item(key, mesh, p, yaw, len(items), axis, False)
            continue
        candidates = [(support, mode)] + [
            (s, m)
            for s in [support] + [i for i in items if i != support and items[i].primary]
            for m in ["S", "C", "A"]
            if (s, m) != (support, mode)
        ]
        units = [row for row in plan["IU"] if row[0] == support]
        if units or plan.get("strict_support"):
            candidates = [(support, mode)]
        for s, m in candidates:
            host = items[s]
            proxy = next(q for q in proxies if q.host is host)
            c = proxy.world()
            arms = envelope(c, proxy.pose, proxy.yaw)
            if units and not uv:
                uv = [0.5, 0.5]
            obj = try_place(
                key, mesh, host, m, align, uv, rng, arms, c, vis, items, room
            )
            if obj:
                items[key] = obj
                obj.support = (s, m)
                break
        else:
            raise ValueError("Placement failed " + key)


def reachable(arm, obj):
    ids = np.unique(hits(arm, obj.world())[0])
    for row in arm[ids]:
        start, end = (row[:6].reshape(2, 3) - obj.pos) @ obj.R
        for pt in np.linspace(end, start, 48):
            if obj.mesh.tree.find_nearest(Vector(pt), row[6])[0] is not None:
                return True
    return False


def sweep(obj, host, start, direction, limit, allow_clear=False):
    if limit <= 0:
        return None
    moving = obj.mesh
    fixed = host.mesh
    if len(moving.f) <= len(fixed.f):
        vertices = moving.v @ (host.R.T @ obj.R).T
        faces = moving.f.tolist()
        delta = host.R.T @ (start - host.pos)
        velocity = host.R.T @ direction
        tree = fixed.tree
    else:
        vertices = fixed.v @ (obj.R.T @ host.R).T
        faces = fixed.f.tolist()
        delta = obj.R.T @ (host.pos - start)
        velocity = -obj.R.T @ direction
        tree = moving.tree

    def overlap(t):
        mesh = BVHTree.FromPolygons(
            (vertices + delta + t * velocity).tolist(), faces, all_triangles=True
        )
        return bool(mesh.overlap(tree))

    if overlap(0):
        return None
    hull = vertices @ velocity
    near = vertices[hull >= hull.max() - 0.002]
    sample = np.vstack(
        [near[:: max(1, len(near) // 64)], vertices[:: max(1, len(vertices) // 96)],]
    )
    distances = []
    for pt in sample:
        hit, _, _, d = tree.ray_cast(Vector(pt + delta), Vector(velocity), limit)
        if hit is not None:
            distances.append(d)
    bound = min(distances, default=limit)
    step = min(0.012, max(0.001, float(obj.size @ abs(direction)) * 0.25))
    lo = 0.0
    hi = min(bound + 0.000025, limit)
    count = max(1, int(np.ceil(hi / step)))
    for value in np.linspace(0, hi, count + 1)[1:]:
        if overlap(value):
            hi = value
            break
        lo = value
    else:
        if distances:
            return start + direction * max(0, bound - 0.00001)
        return start + direction * limit if allow_clear else None
    while hi - lo > 0.00002:
        mid = (lo + hi) * 0.5
        if overlap(mid):
            hi = mid
        else:
            lo = mid
    return start + lo * direction


def attach(obj, host, start, direction, limit, center):
    pos = sweep(obj, host, start, direction, limit)
    if pos is None:
        return False
    depth = obj.size @ abs(direction)
    probe = pos + center - direction * 0.002
    hit = host.ray(probe, direction)
    if hit is None or np.linalg.norm(hit - probe) > max(0.008, depth * 0.1):
        return False
    obj.pos = pos
    return True


def try_place(key, mesh, host, mode, align, uv, rng, arms, c, vis, items, room):
    w, d, h = host.mesh.size
    up = np.array([0.0, 0.0, 1.0])
    for attempt in range(20):
        u, v = uv if uv and attempt == 0 else rng.random(2)
        yaw = host.yaw + (0 if align else int(rng.integers(4)) * 90)
        obj = Item(key, mesh, np.zeros(3), yaw, host.group, primary=False)
        a, b, z = np.abs(rot(yaw - host.yaw)) @ mesh.size
        if a > w or (mode == "S" and b > d):
            continue
        if mode == "S" and not uv and attempt < 12:
            u, v = 0.5 + rng.uniform(-0.08, 0.08), rng.uniform(0, 0.025)
        x = (u - 0.5) * (w - a)
        if mode == "S":
            start = host.pos + host.R @ np.array([x, (v - 0.5) * (d - b), h + 0.05])
            hit = host.ray(start, -up)
            if hit is None:
                continue
            if not attach(
                obj,
                host,
                hit + up * min(0.02, max(0.003, z * 0.25)),
                -up,
                0.025,
                np.zeros(3),
            ):
                continue
        elif mode == "C":
            entry = host.pos + host.R @ np.array([x, -d / 2 - 0.02, v * h])
            stop = host.ray(entry, -host.front)
            depth = (
                min(d, 0.02 + d / 2 + np.dot(host.pos - stop, host.front))
                if stop is not None
                else d
            )
            inset = max(b / 2 + 0.006, 0.45 * d - b / 4)
            if inset + b / 2 > depth:
                continue
            origin = entry - host.front * (inset + 0.02)
            shelf = host.ray(origin, -up)
            if shelf is None:
                continue
            ceiling = host.ray(shelf + up * 0.004, up)
            if ceiling is None or ceiling[2] - shelf[2] < z + 0.005:
                continue
            if any(
                (pt := host.ray(origin + host.front * delta, -up)) is None
                or abs(pt[2] - shelf[2]) > 0.006
                for delta in [-b * 0.4, b * 0.4]
            ):
                continue
            headroom = ceiling[2] - shelf[2] - z
            lift = min(0.015, headroom * 0.5)
            start = entry + host.front * (b / 2 + 0.005)
            start[2] = shelf[2] + lift
            contact = sweep(obj, host, start, -host.front, inset + 0.025 + b / 2, True)
            if contact is None:
                continue
            available = (contact - entry) @ (-host.front)
            if available < b / 2 + 0.02:
                continue
            inserted = entry - host.front * min(inset + 0.02, available - 0.002)
            inserted[2] = start[2]
            if not attach(obj, host, inserted, -up, lift + 0.006, np.zeros(3)):
                continue
        else:
            start = host.pos + host.R @ np.array(
                [x, -d / 2 - 0.05, v * (h - z) + z / 2]
            )
            p = host.ray(start, -host.front)
            if p is None:
                continue
            offset = host.front * b / 2 - up * z / 2
            if not attach(obj, host, start + offset, -host.front, d + 0.06, -offset):
                continue
        box = obj.world()
        if (box[:, 0] < -1e-5).any() or (box[:, 1] > room).any():
            continue
        if not reachable(arms, obj) or len(hits(c, box)[0]):
            continue
        if any(
            ((o.world()[:, 1] > box[0, 0]) & (o.world()[:, 0] < box[0, 1])).all(1).any()
            for o in items.values()
            if o is not host
        ):
            continue
        if vis and not visible(
            c, box[0], [o for o in items.values() if o.group == host.group]
        ):
            continue
        return obj
