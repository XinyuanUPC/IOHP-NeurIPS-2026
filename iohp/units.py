import numpy as np
from mathutils import Vector
from .body import body, rot, shift, adult, joints
from .contact import Proxy, approach


up = np.array([0.0, 0.0, 1.0])


def select_goal(t, items):
    candidates = [
        o for o in items.values() if getattr(o, "support", None) == (t.id, "S")
    ]
    return min(candidates, key=lambda o: np.linalg.norm((o.pos - t.pos)[:2]), default=t)


def top_contact(goal, direction, bare=False):
    r = adult["arm"][1]
    v = goal.mesh.v
    x = np.zeros(3)
    center = goal.ray(goal.pos + up * (goal.size[2] + 0.2), -up)
    if center is None:
        raise ValueError("Missing center surface")
    if not bare and center[2] < goal.pos[2] + goal.size[2] - 0.025:
        rim = v[v[:, 2] > goal.size[2] - 0.002]
        x[:2] = rim[(rim @ (direction @ goal.R)).argmin(), :2]
    high = (center[2] - goal.pos[2] if bare else goal.size[2]) + r + 0.001
    low = high - r - 0.01
    for _ in range(22):
        x[2] = (low + high) / 2
        if goal.mesh.tree.find_nearest(Vector(x))[3] < r:
            low = x[2]
        else:
            high = x[2]
    x[2] = high
    point, _, _, d = goal.mesh.tree.find_nearest(Vector(x))
    if abs(d - r) > 0.0001:
        raise ValueError("No accessible upper surface")
    return goal.pos + goal.R @ x, goal.pos + goal.R @ np.array(point)


def clearance(c, obj):
    gap = np.inf
    for row in c:
        a, b = (row[:6].reshape(2, 3) - obj.pos) @ obj.R
        rad = row[6]
        if np.any(np.maximum(a, b) + rad < obj.mesh.v.min(0)) or np.any(
            np.minimum(a, b) - rad > obj.mesh.v.max(0)
        ):
            continue
        for pt in np.linspace(a, b, 85):
            gap = min(gap, obj.mesh.tree.find_nearest(Vector(pt))[3] - rad)
    return gap


def align(a, t, items, preset, seat, room):
    goal = select_goal(t, items)
    aim, point = top_contact(goal, a.front, goal is t)
    yaw = a.yaw + 180
    lateral = rot(yaw)[:, 0]
    template = list(preset)
    base = shift(body(template, yaw), a.pos + a.front * seat + up * (a.size[2] + 0.2))
    base = shift(base, approach(base, a, -up))
    hip = joints(base)[0][0] - a.pos
    support = [o for o in items.values() if getattr(o, "support", ("",))[0] == t.id]
    preferred = template[6]
    span = np.dot(t.size, abs(a.front)) * 0.5
    half = np.dot(a.size, abs(a.front)) * 0.5
    offset = (a.pos - t.pos) @ lateral
    for lean in sorted(range(0, 61 if goal is t else 46), key=lambda k: abs(k - preferred)):
        for hand, j in [(7, 9), (4, 7)]:
            pose = template.copy()
            pose[6] = lean
            local = body(pose, yaw)
            starts = joints(local)[0]
            shoulder = starts[hand] - starts[0] + hip
            side = (aim - t.pos - shoulder) @ lateral - offset
            dz = aim[2] - shoulder[2]
            length = adult["arm"][0] - adult["arm"][1]
            extent = length ** 2 - side ** 2 - dz ** 2
            if extent <= 0:
                continue
            reach = np.sqrt(extent)
            dist = reach + (t.pos + shoulder - aim) @ a.front
            gap = dist - span - half
            if gap < 0.045 or gap > 0.44:
                continue
            pose[j] = lean + np.degrees(np.arctan2(reach, -dz))
            pose[j + 1] = -np.degrees(np.arcsin(side / length))
            if pose[j] > 110 or abs(pose[j + 1]) > 38:
                continue
            position = t.pos - a.front * dist + lateral * offset
            position[2] = a.pos[2]
            free_joint = 7 if j == 9 else 9
            for other_pitch in dict.fromkeys(
                [
                    template[free_joint],
                    min(110, lean + 48),
                    min(110, lean + 55),
                    min(110, lean + 62),
                ]
            ):
                pose[free_joint] = other_pitch
                raw = body(pose, yaw)
                local = shift(raw, hip - joints(raw)[0][0])
                c = shift(local, position)
                if np.linalg.norm(c[hand, 3:6] - aim) > 0.0001:
                    raise ArithmeticError("IK")
                if min(np.minimum(c[:, 2], c[:, 5]) - c[:, 6]) < -0.0001:
                    continue
                if (
                    np.min(position[:2] - a.size[:2] / 2) < 0
                    or np.max(position[:2] + a.size[:2] / 2 - room[:2]) > 0
                ):
                    continue
                if clearance(c, t) < -0.0003:
                    continue
                if any(clearance(c, o) < -0.0003 for o in support):
                    continue
                if clearance(shift(local, a.pos), a) < -0.0003:
                    continue
                return (
                    position,
                    Proxy(a, "IU", pose, yaw, local, t, goal, hand, point - t.pos),
                )
    raise ValueError("No seated reach pose for " + a.id + " to " + goal.id)


def align_units(items, proxies, plan, room):
    for target, anchor, preset in plan["IU"]:
        a, t = items[anchor], items[target]
        if a.group == t.group:
            raise ValueError("Cyclic interaction unit")
        position, q = align(
            a,
            t,
            items,
            plan["poses"][preset],
            plan.get("seat", {}).get(anchor, 0.105),
            room,
        )
        delta = position - a.pos
        members = [o for o in items.values() if o.group == a.group]
        for member in members:
            member.pos += delta
            member.group = t.group
        proxies.append(q)
