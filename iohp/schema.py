from collections import Counter
import numpy as np
from .body import limits


def validate_scene(scene, payload):
    scene["mode"] = payload["mode"]
    for field in ("room_type", "door", "environment_constraints"):
        if field not in scene:
            raise ValueError("Missing " + field)
    door = scene["door"]
    if door is not None and (
        door["wall"] not in ("front", "back", "left", "right")
        or not 0 < door["position"] < 1
    ):
        raise ValueError("Invalid door")
    labels = {**scene["large"], **scene["small"]}
    if scene["mode"] == "retrieve" and not set(labels.values()).issubset(
        payload["catalog"]
    ):
        raise ValueError("Unknown retrieval label")
    counts = scene["counts"]
    if counts.keys() - labels.keys() or any(
        type(v) != int or v < 1 for v in counts.values()
    ):
        raise ValueError("Invalid counts")
    n = sum(counts.get(k, 1) for k in scene["large"])
    eta = payload.get("eta")
    if eta and not eta[0] <= n <= eta[1]:
        raise ValueError("Furniture count outside requested interval")


def normalize_plan(raw, meta, assets):
    if "layouts" in raw and "poses" in raw:
        return raw
    poses = {}

    def register(key, value, prior):
        if isinstance(value, str) and value.endswith("c"):
            value = prior[value[:-1]]
        v = np.asarray(value, dtype=float)
        if v.shape != (11,) or not np.all((limits[:, 0] <= v) & (v <= limits[:, 1])):
            raise ValueError("Invalid IOHP pose for " + key)
        poses[key] = v.tolist()
        return key

    plan = dict(
        Pr=[],
        Se=[],
        Re=raw["Re"],
        IU=[],
        poses=poses,
        layouts=[[], *raw["alternatives"]],
        R_h={},
        views=[],
        strict_support=True,
        seat=raw.get("seat", {}),
        approach_offset=raw.get("approach_offset", {}),
        scales={},
    )

    def scale(i, k, s):
        if not np.isfinite(s) or s <= 0 or (s != 1 and not assets[k].generated):
            raise ValueError("Invalid asset scale for " + i)
        plan["scales"][i] = s

    for n, (i, k, x, y, yaw, s, wall, h, r, t, *opts) in enumerate(raw["Pr"]):
        if (
            i != f"a{n}"
            or t not in ("S", "A", "V")
            or wall not in (0, 1, "left", "right", "front", "back")
        ):
            raise ValueError("Invalid Pr row")
        if t == "V" and (not opts or opts[0] <= 0):
            raise ValueError("Expected positive viewing distance")
        scale(i, k, s)
        if h != "auto":
            plan["R_h"][i] = float(h)
        plan["Pr"].append([i, k, t, register(i, r, poses), wall, *opts])
        plan["layouts"][0].append([x, y, yaw])
    if len(plan["layouts"]) != 5 or any(
        len(rows) != len(plan["Pr"]) for rows in plan["layouts"]
    ):
        raise ValueError("Expected five complete layouts")
    for n, (i, k, r, s, v, *uv) in enumerate(raw["Se"]):
        if i != f"b{n}" or len(uv) not in (0, 2) or any(not 0 <= x <= 1 for x in uv):
            raise ValueError("Invalid Se row")
        scale(i, k, s)
        plan["Se"].append([i, k, r, 1, v, *uv])
    for group, key in (("Pr", "large"), ("Se", "small")):
        expected = {k: meta["counts"].get(k, 1) for k in meta[key]}
        if Counter(row[1] for row in plan[group]) != expected:
            raise ValueError("Instance counts disagree with " + key)
    primary = {row[0] for row in plan["Pr"]}
    used = set()
    for g in raw["IU"]:
        target = g["target"]
        if target not in primary or not g["anchors"]:
            raise ValueError("Invalid interaction target")
        prior = {}
        for anchor, r in g["anchors"]:
            if anchor not in primary or anchor in used or anchor == target:
                raise ValueError("Invalid interaction anchor")
            preset = register("iu_" + anchor, r, prior)
            prior[anchor] = poses[preset]
            used.add(anchor)
            plan["IU"].append([target, anchor, preset])
    for i, r, d in raw.get("views", []):
        plan["views"].append([i, register("view_" + i, r, poses), d])
    return plan
