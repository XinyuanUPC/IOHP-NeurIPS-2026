from copy import copy
import re, random, json
from pathlib import Path
import bpy, numpy as np
from mathutils import Matrix
from mathutils.bvhtree import BVHTree
from .geometry import bounds, split
from .body import rot
from .trellis import generate


def normalize(s):
    return " ".join(re.findall("[a-z0-9]+", s.lower().replace("&", " and ")))


def retrieve(query, index, rng):
    text = normalize(query)
    tokens = set(text.split())
    choices = []
    for label, items in index.items():
        s = normalize(label)
        common = tokens.intersection(s.split())
        if common:
            choices.append(
                (
                    (text in s, tokens.issubset(s.split()), len(common), len(items)),
                    label,
                )
            )
    if not choices:
        raise LookupError(query)
    return rng.choice(index[max(choices)[1]])


def front_index(path):
    import pickle

    with open(path, "rb") as f:
        data = pickle.load(f)
    index = {}
    for label, entry in data["label_search_index"].items():
        paths = [data["jid_to_mesh_path"].get(j) for j in entry["jids"]]
        items = [dict(path=str(p), scale=1, rotation=[90, 0]) for p in paths if p]
        if items:
            index[label] = items
    return index


class Mesh:
    def __init__(self, spec, primary):
        path = Path(spec["path"]).resolve()
        before = set(bpy.data.objects)
        if path.suffix.lower() == ".obj":
            bpy.ops.wm.obj_import(
                filepath=str(path), forward_axis="NEGATIVE_Y", up_axis="Z"
            )
        else:
            bpy.ops.import_scene.gltf(filepath=str(path))
        bpy.context.view_layer.update()
        objs = set(bpy.data.objects) - before
        self.parts = []
        points = []
        faces = []
        offset = 0
        x, yaw = spec.get("rotation", [0, 0])
        mat = np.array(Matrix.Rotation(np.radians(x), 3, "X"))
        m = rot(yaw) @ mat * spec.get("scale", 1)
        for o in sorted(objs, key=lambda o: o.name):
            if spec.get("exclude") and spec["exclude"] in o.name:
                continue
            if o.type != "MESH" or not len(o.data.polygons):
                continue
            a = np.array(o.matrix_world)
            a[:3] = m @ a[:3]
            v = np.empty(len(o.data.vertices) * 3, np.float32)
            o.data.vertices.foreach_get("co", v)
            points.append(v.reshape(-1, 3) @ a[:3, :3].T + a[:3, 3])
            o.data.calc_loop_triangles()
            f = np.empty(len(o.data.loop_triangles) * 3, np.int32)
            o.data.loop_triangles.foreach_get("vertices", f)
            faces.append(f.reshape(-1, 3) + offset)
            offset += len(o.data.vertices)
            self.parts.append((o.data, a))
        for o in objs:
            bpy.data.objects.remove(o, do_unlink=True)
        v = np.vstack(points)
        lo, hi = bounds(v)
        if "longest_m" in spec:
            scale = float(spec["longest_m"]) / max(hi - lo)
            if not np.isfinite(scale) or scale <= 0:
                raise ValueError("Invalid generated asset size")
            v *= scale
            lo, hi = bounds(v)
            for _, matrix in self.parts:
                matrix[:3] *= scale
        center = (lo + hi) / 2
        center[2] = lo[2]
        self.v = v - center
        self.f = np.vstack(faces)
        for _, a in self.parts:
            a[:3, 3] -= center
        self.size = hi - lo
        self.boxes = split(self.v, self.f) if primary else bounds(self.v)[None]
        self.tree = BVHTree.FromPolygons(
            self.v.tolist(), self.f.tolist(), all_triangles=True
        )
        self.path = path.name
        self.generated = "longest_m" in spec

    def scaled(self, factor):
        if factor == 1:
            return self
        if not self.generated or factor <= 0 or not np.isfinite(factor):
            raise ValueError("Invalid scale")
        mesh = copy(self)
        mesh.v = self.v * factor
        mesh.boxes = self.boxes * factor
        mesh.size = self.size * factor
        mesh.parts = [(data, m.copy()) for data, m in self.parts]
        for _, m in mesh.parts:
            m[:3] *= factor
        mesh.tree = BVHTree.FromPolygons(
            mesh.v.tolist(), mesh.f.tolist(), all_triangles=True
        )
        return mesh

    def show(self, key, pos, yaw):
        root = bpy.data.objects.new(key, None)
        bpy.context.collection.objects.link(root)
        root.location = pos
        root.rotation_euler.z = -np.radians(yaw)
        for data, matrix in self.parts:
            o = bpy.data.objects.new(key + ".mesh", data)
            bpy.context.collection.objects.link(o)
            o.parent = root
            o.matrix_local = Matrix(matrix.tolist())


def catalog_index(catalog, front):
    index = {}
    if front:
        index.update(front_index(front))
    if catalog:
        data = json.loads(catalog.read_text(encoding="utf-8-sig"))
        for label, entries in data.items():
            index[label] = [
                dict(item, path=catalog.parent / item["file"]) for item in entries
            ]
    return index


def instantiate(meta, index, worker, folder, images=None):
    rng = random.Random(meta["seed"])
    assets = {}
    for key, q in {**meta["large"], **meta["small"]}.items():
        if worker and q not in index:
            size = meta.get("longest_m", {}).get(key)
            if not size or not np.isfinite(size) or size <= 0:
                raise ValueError(f"Missing positive longest_m for {key}")
            item = dict(
                path=generate(worker, q, folder, (images or {}).get(key)),
                longest_m=size,
            )
        else:
            item = rng.choice(index[q]) if q in index else retrieve(q, index, rng)
        if not Path(item["path"]).is_file():
            raise FileNotFoundError(item["path"])
        assets[key] = Mesh(item, key in meta["large"])
    return assets
