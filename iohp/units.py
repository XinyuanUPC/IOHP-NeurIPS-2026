import numpy as np
from mathutils import Vector
from .body import body, rot, shift, adult, joints
from .contact import Proxy, approach
from .geometry import hits


up = np.array([0.0, 0.0, 1.0])


def select_goal(t, items):
    candidates = [
        o for o in items.values() if getattr(o, "support", None) == (t.id, "S")
    ]
    return min(candidates, key=lambda o: np.linalg.norm((o.pos - t.pos)[:2]), default=t)


def top_contact(goal, direction, bare=False, offset=None):
    r = adult["arm"][1]
    v = goal.mesh.v
    x = np.zeros(3)
    if offset is not None:
        x[:2] = offset[:2]
    center = goal.ray(goal.pos + goal.R @ x + up * (goal.size[2] + 0.2), -up)
    if center is None:
        raise ValueError("Missing center surface")
    if offset is None and not bare and center[2] < goal.pos[2] + goal.size[2] - 0.025:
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


def align(a, t, preset, seat, room, seated):
    goal = t
    aim, point = top_contact(goal, a.front, goal is t)
    yaw = a.yaw + 180
    lateral = rot(yaw)[:, 0]
    template = list(preset)
    base = shift(body(template, yaw), a.pos + a.front * seat + up * (a.size[2] + 0.2))
    base = shift(base, approach(base, a, -up))
    hip = joints(base)[0][0] - a.pos
    preferred = template[6]
    span = np.dot(t.size, abs(a.front)) * 0.5
    half = np.dot(a.size, abs(a.front)) * 0.5
    offset = (a.pos - t.pos) @ lateral
    for lean in sorted(range(0, 61), key=lambda k: abs(k - preferred)):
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
            if any(
                len(hits(shift(c, position - a.pos), t.world())[0])
                and clearance(shift(c, position - a.pos), t) < -0.0003
                for c in seated
            ):
                continue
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
            plan["poses"][preset],
            plan.get("seat", {}).get(anchor, 0.105),
            room,
            [p.world() for p in proxies if p.host is a and p.kind == "S"],
        )
        delta = position - a.pos
        members = [o for o in items.values() if o.group == a.group]
        for member in members:
            member.pos += delta
            member.group = t.group
        proxies.append(q)


def refine_units(items, proxies, plan):
    presets = {(a, t): plan["poses"][name] for t, a, name in plan["IU"]}
    for q in proxies:
        if q.kind != "IU":
            continue
        a, t = q.host, q.target
        goal = select_goal(t, items)
        if goal is t:
            continue
        preset = presets[a.id, t.id]
        hip = joints(q.local)[0][0]
        lateral = rot(q.yaw)[:, 0]
        length = adult["arm"][0] - adult["arm"][1]
        trunk = adult["body"][0]
        obstacles = [o for o in items.values() if o.group == t.group]
        options = []
        for offset in [
            None,
            *[
                d * f
                for f in (0.08, 0.19, 0.32)
                for d in (
                    np.array([1.0, 0]),
                    np.array([-1.0, 0]),
                    np.array([0, 1.0]),
                    np.array([0, -1.0]),
                )
            ],
        ]:
            try:
                aim, point = top_contact(
                    goal,
                    a.front,
                    offset=None if offset is None else offset * goal.mesh.size[:2],
                )
            except ValueError:
                continue
            for hand, j in ((7, 9), (4, 7)):
                v = aim - a.pos - hip - lateral * (0.24 if hand == 7 else -0.24)
                forward = v @ a.front
                radius = np.hypot(forward, v[2])
                if radius < 1e-8:
                    continue
                cosine = (v @ v + trunk ** 2 - length ** 2) / (2 * trunk * radius)
                if abs(cosine) > 1 or abs(v @ lateral) > length:
                    continue
                for sign in (-1, 1):
                    angle = np.arctan2(forward, v[2]) + sign * np.arccos(cosine)
                    lean = np.degrees(angle)
                    if not 0 <= lean <= 60:
                        continue
                    pitch = lean + np.degrees(
                        np.arctan2(
                            forward - trunk * np.sin(angle),
                            trunk * np.cos(angle) - v[2],
                        )
                    )
                    yaw = -np.degrees(np.arcsin(v @ lateral / length))
                    if not 10 <= pitch <= 110 or abs(yaw) > 55:
                        continue
                    score = (
                        abs(lean - preset[6])
                        + max(0, lean - 35) * 8
                        + np.linalg.norm((point - goal.pos)[:2]) * 150
                    )
                    options.append((score, hand, j, lean, pitch, yaw, aim, point))
        for _, hand, j, lean, pitch, yaw, aim, point in sorted(
            options, key=lambda x: x[0]
        ):
            other = 7 if j == 9 else 9
            for free in dict.fromkeys(
                [
                    preset[other],
                    q.pose[other],
                    min(110, lean + 48),
                    min(110, lean + 55),
                    min(110, lean + 62),
                ]
            ):
                pose = list(preset)
                pose[6] = lean
                pose[j : j + 2] = [pitch, yaw]
                pose[other] = free
                raw = body(pose, q.yaw)
                local = shift(raw, hip - joints(raw)[0][0])
                c = shift(local, a.pos)
                if np.linalg.norm(c[hand, 3:6] - aim) > 1e-5:
                    continue
                if np.min(np.minimum(c[:, 2], c[:, 5]) - c[:, 6]) < -0.0001:
                    continue
                if any(clearance(c, o) < -0.0003 for o in obstacles):
                    continue
                q.pose, q.local, q.hand, q.goal, q.point = (
                    pose,
                    local,
                    hand,
                    goal,
                    point - t.pos,
                )
                break
            else:
                continue
            break
        else:
            raise ValueError("No fixed-seat contact for " + a.id + " with " + goal.id)

    for q in proxies:
        if q.kind != "S" or not any(
            q.host is u.host and u.kind == "IU" for u in proxies
        ):
            continue
        fixed = [
            o for o in items.values() if o.group == q.host.group and o is not q.host
        ]
        boxes = np.vstack([o.world() for o in fixed])
        hip = joints(q.local)[0][0]
        for arm, j in ((4, 7), (7, 9)):
            if not len(hits(q.world()[[arm]], boxes)[0]):
                continue
            for delta in range(1, 46):
                for angle in (q.pose[j] + delta, q.pose[j] - delta):
                    if angle < -60 or angle > 120:
                        continue
                    pose = list(q.pose)
                    pose[j] = angle
                    raw = body(pose, q.yaw)
                    local = shift(raw, hip - joints(raw)[0][0])
                    part = shift(local[[arm]], q.host.pos)
                    if len(hits(part, boxes)[0]) or clearance(part, q.host) < -0.0003:
                        continue
                    if min(part[0, 2], part[0, 5]) < part[0, 6]:
                        continue
                    q.pose, q.local = pose, local
                    break
                else:
                    continue
                break
