import numpy as np

limits = np.array(
    [
        [0, 120],
        [0, 120],
        [-40, 120],
        [-60, 100],
        [-40, 120],
        [-100, 60],
        [-10, 60],
        [-60, 120],
        [-60, 90],
        [-60, 120],
        [-90, 60],
    ]
)
stand = [0, 0, 0, 4, 0, -4, 0, 0, 8, 0, -8]
walk = [18, 8, 20, 6, -20, -6, 5, -15, 10, 15, -10]
adult = dict(
    thigh=(0.43, 0.085),
    shank=(0.46, 0.075),
    arm=(0.78, 0.07),
    body=(0.62, 0.16),
    head=(0.24, 0.10),
)


def rot(angle):
    t = np.radians(angle)
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def direction(p, y):
    p, y = np.radians([p, y])
    return np.stack(
        [-np.sin(y), np.sin(p) * np.cos(y), -np.cos(p) * np.cos(y)], axis=-1
    )


def body(pose, yaw, beta=adult):
    p = np.asarray(pose, float)
    if p.shape != (11,) or not np.all((limits[:, 0] <= p) & (p <= limits[:, 1])):
        raise ValueError(p)
    caps = []

    def add(start, d, key):
        length, r = beta[key]
        end = start + length * d
        caps.append([*(start + r * d), *(end - r * d), r])
        return end

    hip = np.zeros(3)
    axis = direction(180 - p[6], 0)
    neck = add(hip, axis, "body")
    head = add(neck, axis, "head")
    for i, side in enumerate([-1, 1]):
        a, b = p[2 + 2 * i : 4 + 2 * i]
        knee = add(hip + [side * 0.1, 0, 0], direction(a, b), "thigh")
        add(knee, direction(a - p[i], b), "shank")
        a, b = p[7 + 2 * i : 9 + 2 * i]
        add(neck + [side * 0.24, 0, 0], direction(a - p[6], b), "arm")
    c = np.array(caps)

    c[:, :6] = (c[:, :6].reshape(-1, 3) @ rot(yaw).T).reshape(-1, 6)
    return shift(c, [0, 0, -(np.minimum(c[:, 2], c[:, 5]) - c[:, 6]).min()])


def shift(c, v):
    out = c.copy()
    out[:, :3] += v
    out[:, 3:6] += v
    return out


def joints(c):
    axis = c[:, 3:6] - c[:, :3]
    offset = axis * c[:, 6:7] / np.linalg.norm(axis, axis=1, keepdims=True)
    return c[:, :3] - offset, c[:, 3:6] + offset


def eye(c):
    start, end = joints(c)
    return 0.45 * start[1] + 0.55 * end[1]


def envelope(c, pose, yaw):
    arms = []
    for i in [4, 7]:
        lo, hi = limits[8 if i == 4 else 10]
        p, y = np.meshgrid(np.arange(10, 111, 5), np.arange(lo, hi + 1, 5))
        d = direction(p.ravel() - pose[6], y.ravel()) @ rot(yaw).T
        a = joints(c)[0][i] + d * c[i, 6]
        arms.append(
            np.c_[
                a,
                a + d * np.linalg.norm(c[i, 3:6] - c[i, :3]),
                np.full(len(a), c[i, 6]),
            ]
        )
    return np.vstack(arms)
