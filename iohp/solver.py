import numpy as np
from .body import body, walk, eye, shift
from .geometry import hits


def front_corners(host):
    w, depth, height = host.mesh.size
    local = np.array(
        [
            [-w / 2, -depth / 2, 0],
            [w / 2, -depth / 2, 0],
            [w / 2, -depth / 2, height],
            [-w / 2, -depth / 2, height],
        ]
    )
    return host.pos + local @ host.R.T


def frustum(origin, rim, boxes, lateral=None):
    x, y = rim[1] - rim[0], rim[3] - rim[0]
    d = np.cross(x, y)
    edges = rim - origin
    points = np.vstack([origin, rim])
    axes = np.vstack(
        [
            np.eye(3),
            d,
            np.cross(edges, np.roll(edges, 1, axis=0)),
            np.cross(np.vstack([edges, x, y])[:, None], np.eye(3)).reshape(-1, 3),
        ]
    )
    if len(rim) == 8:
        axes = np.vstack(
            [np.eye(3), np.cross(edges[:, None], np.eye(3)).reshape(-1, 3)]
        )
    axes = axes[np.linalg.norm(axes, axis=1) > 1e-9]
    axes /= np.linalg.norm(axes, axis=1)[:, None]
    p = points @ axes.T
    mid = boxes.mean(1) @ axes.T
    half = (boxes[:, 1] - boxes[:, 0]) @ abs(axes.T) / 2
    a = p.max(0) - mid + half
    b = mid + half - p.min(0)
    if lateral is not None:
        velocity = axes @ lateral
        speed = np.abs(velocity)
        left = np.where(velocity > 0, b, a)
        right = np.where(velocity > 0, a, b)
        scale = np.where(speed > 1e-10, speed, 1)
        displacement = np.stack(
            [np.where(speed > 1e-10, t / scale, np.inf).min(1) for t in (left, right)],
            axis=1,
        )
        return np.minimum(a, b).min(1), displacement
    m = np.minimum(a, b)
    j = np.arange(len(boxes)), m.argmin(1)
    return m[j], axes[j[1]] * np.where(a[j] < b[j], -1.0, 1.0)[:, None]


def walkers(objects, pairs=False, limit=1.05):
    centers = np.array([o.pos[:2] for o in objects])
    half = np.array([o.size[:2] / 2 for o in objects])
    i, j = np.triu_indices(len(objects), 1)
    diff = centers[j] - centers[i]
    widths = abs(diff) - half[i] - half[j]
    group = np.array([o.group for o in objects])
    movable = np.array([o.wall < 0 for o in objects])
    ok = (
        (movable[i] | movable[j])
        & (group[i] != group[j])
        & (np.linalg.norm(np.maximum(widths, 0), axis=1) < limit)
        & (widths.max(1) > 0)
    )
    left = np.maximum(centers[i] - half[i], centers[j] - half[j])
    right = np.minimum(centers[i] + half[i], centers[j] + half[j])
    for u, v, xy, delta in zip(
        i[ok],
        j[ok],
        (left + right)[ok] / 2,
        (np.maximum(widths, 0) * np.sign(diff))[ok],
    ):
        person = shift(
            body(walk, -np.degrees(np.arctan2(delta[1], delta[0]))), [*xy, 0]
        )

        yield ((objects[u].id, objects[v].id), person) if pairs else person


class Solver:
    def __init__(self, items, proxies, room):
        self.objs = list(items.values())
        self.room = room
        self.proxies = proxies
        self.primary = [o for o in self.objs if o.primary]
        self.free = np.ones((len(items), 3))
        self.free[:, 2] = 0
        for o in self.objs:
            if o.wall >= 0:
                self.free[o.group, o.wall] = 0
            if not o.primary and o.wall >= 0:
                self.free[o.group] = 0
        self.local = np.vstack([o.boxes for o in self.objs])
        owners = np.repeat(np.arange(len(items)), [len(o.boxes) for o in self.objs])
        self.owners = owners
        self.groups = np.array([o.group for o in self.objs])[owners]
        self.mobile = np.array([o.primary and o.wall == -1 for o in self.objs])[owners]
        self.main = np.array([o.primary for o in self.objs])[owners]
        i, j = np.triu_indices(len(owners), 1)
        valid = (owners[i] != owners[j]) & self.main[i] & self.main[j]
        self.pairs = i[valid], j[valid]
        self.sources = np.repeat([q.host.group for q in proxies], 8)
        self.allowed = np.repeat(
            [[self.objs[k].id not in q.excluded() for k in owners] for q in proxies],
            8,
            axis=0,
        )
        for q in proxies:
            if q.kind == "IU" and q.host.group != q.target.group:
                raise ValueError("Unbound interaction unit")
        self.views = [q for q in proxies if q.kind == "V"]

        self.sight = []
        for i, obj in enumerate(self.objs):
            for q in self.views:
                if q.host is obj:
                    self.sight.append(
                        (q, obj, front_corners(obj) - obj.pos, owners != i)
                    )
            if hasattr(obj, "viewer"):
                q = obj.viewer
                corners = np.array(np.meshgrid(*obj.boxes[0].T)).reshape(3, -1).T
                self.sight.append(
                    (
                        q,
                        obj,
                        corners,
                        (owners != i) & (owners != self.objs.index(q.host)),
                    )
                )

    def visibility(self, b, force=None, update=None, conflicts=None):
        loss = 0.0
        for q, obj, rim, mask in self.sight:
            origin = eye(q.world())
            points = rim + obj.pos
            if update is not None:
                origin += update[q.host.group]
                points += update[obj.group]
            low = np.minimum(points.min(0), origin)
            high = np.maximum(points.max(0), origin)
            ids = np.flatnonzero(
                mask & (b[:, 1] > low).all(1) & (b[:, 0] < high).all(1)
            )
            if not len(ids):
                continue
            d, _ = frustum(origin, points, b[ids])
            blocked = ids[d > 1e-7]
            loss += np.maximum(d - 1e-7, 0).sum()
            if conflicts is not None and len(blocked):
                conflicts.add(obj.group)
                conflicts.update(self.groups[blocked])
            if force is None or not len(blocked):
                continue
            source = obj.group
            for g in np.unique(self.groups[blocked]):
                if g == source:
                    continue
                targets = blocked[self.groups[blocked] == g]
                moves = []
                for axis in (0, 1):
                    freedom = self.free[source, axis] + self.free[g, axis]
                    if not freedom:
                        continue
                    _, shift = frustum(origin, points, b[targets], np.eye(3)[axis])
                    left, right = shift.max(0) + 0.0001
                    delta = left if left < right else -right
                    moves.append((abs(delta), axis, delta / freedom))
                if moves:
                    _, axis, delta = min(moves)
                    force[source, axis] += delta
                    force[g, axis] -= delta
        return loss

    def physical(self, b, force):
        l, h = b[self.main, 0], b[self.main, 1]
        g = self.groups[self.main]
        size = h - l
        valid = np.maximum(0, np.minimum(h, self.room) - np.maximum(l, 0))
        loss = (size.prod(1) - valid.prod(1)).sum()
        np.add.at(force, g, np.maximum(-l, 0) - np.maximum(h - self.room, 0))
        i, j = self.pairs
        w = np.minimum(b[i, 1], b[j, 1]) - np.maximum(b[i, 0], b[j, 0])
        mask = (w > 0).all(1)
        loss += w[mask].prod(1).sum()
        i, j = i[mask], j[mask]
        if len(i):
            left = b[i, 1, :2] - b[j, 0, :2]
            right = b[j, 1, :2] - b[i, 0, :2]
            depth = np.minimum(left, right)
            depth[
                (self.free[self.groups[i], :2] + self.free[self.groups[j], :2]) == 0
            ] = np.inf
            idx = np.arange(len(i)), depth.argmin(1)
            move = np.zeros((len(i), 3))
            move[idx] = np.where(left[idx] < right[idx], -left[idx], right[idx])
            np.add.at(force, self.groups[i], move * 0.5)
            np.add.at(force, self.groups[j], -move * 0.5)
        return loss

    def step(self, joint):
        positions = np.array([o.pos for o in self.objs])
        b = self.local + positions[self.owners, None]
        force = np.zeros_like(self.free)
        loss = np.zeros(4)
        loss[0] = self.physical(b, force)
        if joint:
            caps = np.vstack([q.world() for q in self.proxies])
            i, j, d, n = hits(caps, b, self.allowed)
            loss[1] = d.sum()
            push = d[:, None] * n * 0.5
            np.add.at(force, self.sources[i], push)
            np.add.at(force, self.groups[j], -push)
            low = np.minimum(caps[:, :3], caps[:, 3:6]) - caps[:, 6, None]
            high = np.maximum(caps[:, :3], caps[:, 3:6]) + caps[:, 6, None]
            outside = np.maximum(-low, 0) - np.maximum(high - self.room, 0)
            loss[1] += abs(outside[:, :2]).sum()
            np.add.at(force, self.sources, outside)
            loss[2] = self.visibility(b, force)
            people = list(walkers(self.primary))
            if people:
                i, j, d, n = hits(np.vstack(people), b, self.mobile[None])
                loss[3] = d.sum()
                np.add.at(force, self.groups[j], -d[:, None] * n)
        return loss, force * self.free

    def run(self, joint=True):
        steps = 350 if len(self.primary) > 10 else 200
        history = []
        best = (True, np.inf, np.inf)
        for t in range(steps):
            loss, force = self.step(joint and t >= 50)
            if joint and t < 50:
                positions = np.array([o.pos for o in self.objs])
                loss[2] = self.visibility(self.local + positions[self.owners, None])
            history.append(loss.tolist())
            rank = (loss[2] > 1e-6, loss[2], loss.sum())
            if t >= 50 and rank < best:
                best = rank
                saved = [o.pos.copy() for o in self.objs]
            update = force * np.minimum(
                0.28,
                0.05 / np.maximum(np.linalg.norm(force, axis=1, keepdims=True), 1e-10),
            )
            lower = np.full_like(update, -np.inf)
            upper = np.full_like(update, np.inf)
            for o in self.primary:
                k = o.group
                lower[k, :2] = np.maximum(lower[k, :2], o.size[:2] / 2 - o.pos[:2])
                upper[k, :2] = np.minimum(
                    upper[k, :2], self.room[:2] - o.size[:2] / 2 - o.pos[:2]
                )
            if np.any(lower > upper + 1e-7):
                raise ValueError("Interaction unit does not fit inside the room")
            update = np.clip(update, lower, upper) * self.free
            if joint and self.sight and loss[2] <= 1e-6:
                b = self.local + np.array([o.pos for o in self.objs])[self.owners, None]
                for attempt in range(10):
                    conflicts = set()
                    if (
                        self.visibility(
                            b + update[self.groups, None],
                            update=update,
                            conflicts=conflicts,
                        )
                        <= 1e-6
                    ):
                        break
                    update[list(conflicts)] *= 0.5 if attempt < 7 else 0.0
                else:
                    update.fill(0.0)
            for o in self.objs:
                o.pos += update[o.group]
        loss, _ = self.step(joint)
        if (loss[2] > 1e-6, loss[2], loss.sum()) > best:
            for o, p in zip(self.objs, saved):
                o.pos = p
        return history, self.step(joint)[0].tolist()
