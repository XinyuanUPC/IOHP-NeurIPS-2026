import numpy as np


def bounds(v):
    return np.stack((v.min(0), v.max(0)))


def split(v, f, n=32):
    low, high = bounds(v)
    step = (high - low) / n
    if min(step) < 1e-7:
        return np.array([[low, high]])
    grid = np.zeros((n, n, n), bool)
    tri = (v[f] - low) / step
    while len(tri):
        edges = np.roll(tri, -1, axis=1) - tri
        lengths = (edges ** 2).sum(2)
        cut = lengths.max(1) > 4
        tiny = tri[~cut]
        if len(tiny):
            a = np.clip(tiny.min(1).astype(int), 0, n - 1)
            b = np.clip(tiny.max(1).astype(int), 0, n - 1)
            for i in np.ndindex(3, 3, 3):
                grid[tuple(np.minimum(a + i, b).T)] = True
        tri = tri[cut]
        idx = lengths[cut].argmax(1)
        row = np.arange(len(idx))
        mid = (tri[row, idx] + tri[row, (idx + 1) % 3]) / 2
        other = tri.copy()
        tri[row, idx] = mid
        other[row, (idx + 1) % 3] = mid
        tri = np.concatenate([tri, other])
    cells = np.argwhere(grid)

    def best(x):
        volume = np.prod(np.ptp(x, axis=0) + 1)
        score = 0
        result = None
        for k in [2, 0, 1]:
            counts = np.bincount(x[:, k], minlength=n)
            for j in range(x[:, k].min() + 1, x[:, k].max() + 1):
                mask = x[:, k] < j
                a, b = x[mask], x[~mask]
                gain = volume - sum(np.prod(np.ptp(g, axis=0) + 1) for g in [a, b])
                if k == 2:
                    gain *= 1 + abs(counts[j] - counts[j - 1]) / counts.max()
                if gain > score:
                    score, result = gain, (a, b)
        return score, result, x

    parts = [best(cells)]
    while len(parts) < 8:
        i = max(range(len(parts)), key=lambda i: parts[i][0])
        if parts[i][0] <= 0:
            break
        parts.extend(best(x) for x in parts.pop(i)[1])
    return np.array(
        [[low + x.min(0) * step, low + (x.max(0) + 1) * step] for _, _, x in parts]
    )


def distance(c, boxes):
    a = c[:, :3]
    d = c[:, 3:6] - a
    lo, hi = boxes[:, 0], boxes[:, 1]
    breaks = np.clip(
        ((boxes - a[:, None, :]) / np.where(d == 0, 1, d)[:, None, :]).reshape(-1, 6),
        0,
        1,
    )
    t = np.sort(np.c_[np.zeros(len(a)), breaks, np.ones(len(a))], axis=1)
    l, h = t[:, :-1], t[:, 1:]
    mid = a[:, None] + d[:, None] * ((l + h) / 2)[:, :, None]
    ref = np.clip(mid, lo[:, None], hi[:, None])
    active = mid != ref
    den = (active * d[:, None] ** 2).sum(2)
    opt = ((ref - a[:, None]) * d[:, None] * active).sum(2) / np.maximum(den, 1e-24)
    pts = a[:, None] + d[:, None] * np.clip(opt, l, h)[:, :, None]
    diff = pts - np.clip(pts, lo[:, None], hi[:, None])
    delta = diff[np.arange(len(c)), (diff ** 2).sum(2).argmin(1)]
    dist = np.linalg.norm(delta, axis=1)
    normal = delta / np.maximum(dist[:, None], 1e-12)
    inside = dist < 1e-10
    if inside.any():
        u = d[inside]
        axes = np.concatenate(
            [
                np.broadcast_to(np.eye(3), (len(u), 3, 3)),
                np.cross(u[:, None], np.eye(3)),
            ],
            axis=1,
        )
        size = np.linalg.norm(axes, axis=2)
        axes /= np.maximum(size[:, :, None], 1e-12)
        off = a[inside] + u / 2 - (lo[inside] + hi[inside]) / 2
        proj = (off[:, None] * axes).sum(2)
        margin = (
            np.abs(proj)
            - (
                (np.abs(axes) * (hi - lo)[inside, None]).sum(2)
                + np.abs((u[:, None] * axes).sum(2))
            )
            / 2
        )
        margin[size < 1e-10] = -np.inf
        j = np.arange(len(u)), margin.argmax(1)
        dist[inside] = margin[j]
        normal[inside] = axes[j] * np.where(proj[j] < 0, -1, 1)[:, None]
    return dist - c[:, 6], normal


def hits(c, b, allowed=None):
    mn = np.minimum(c[:, :3], c[:, 3:6]) - c[:, 6, None]
    mx = np.maximum(c[:, :3], c[:, 3:6]) + c[:, 6, None]
    mask = ((mn[:, None] < b[:, 1]) & (mx[:, None] > b[:, 0])).all(2)
    if allowed is not None:
        mask &= allowed
    i, j = np.where(mask)
    if not len(i):
        return i, j, np.empty(0), np.empty((0, 3))
    d, n = distance(c[i], b[j])
    ok = d < 0
    return i[ok], j[ok], -d[ok], n[ok]


def first_contact(gap, limit, step=0.02):
    t = 0.0
    g = gap(t)
    if g < -1e-5:
        raise ValueError("Initial penetration")
    while t < limit:
        if g < 1e-5:
            return t
        end = min(limit, t + max(step, g * 0.9))
        value = gap(end)
        if value <= 0:
            for _ in range(16):
                m = (t + end) / 2
                if gap(m) > 0:
                    t = m
                else:
                    end = m
            return t
        t, g = end, value
    raise ValueError("No contact")
