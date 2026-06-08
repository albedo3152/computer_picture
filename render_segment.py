import numpy as np
from scipy.special import erf

# =========================================================
# LOAD
# =========================================================

means = np.load("means.npy")
covs = np.load("covs.npy")
weights = np.load("gmm_weights.npy")

img_size = 128
fov = 1.0
max_t = 6.0

SIGMA_SCALE = 10.0
DENSITY_SCALE = 15.0
EPS = 1e-6

# =========================================================
# CAMERA
# =========================================================

def normalize(v):
    return v / (np.linalg.norm(v) + EPS)

# =========================================================
# CLOSED-FORM TAU
# =========================================================

def gaussian_tau(ro, rd, t0, t1, mean, cov, sigma):
    inv = np.linalg.inv(cov + EPS*np.eye(3))

    d = rd
    o = ro - mean

    a = d @ inv @ d
    b = 2 * (o @ inv @ d)
    c = o @ inv @ o

    if a < 1e-12:
        return sigma * (t1 - t0)

    A = np.sqrt(a / 2)
    B = b / (2 * np.sqrt(2 * a))

    gamma = c - (b*b) / (4*a)

    K = sigma * np.sqrt(np.pi) / (2 * A)

    def F(t):
        return erf(A*t + B)

    tau = K * np.exp(-0.5 * gamma) * (F(t1) - F(t0))

    return max(tau, 0.0)

# =========================================================
# SPHERE BOUND
# =========================================================

def intersect_sphere(ro, rd, c, r):
    oc = ro - c
    b = np.dot(oc, rd)
    c_ = np.dot(oc, oc) - r*r
    h = b*b - c_

    if h < 0:
        return None

    h = np.sqrt(h)
    t0 = -b - h
    t1 = -b + h

    if t1 < 0:
        return None

    return max(t0, 0.0), t1

# =========================================================
# SEGMENT BUILD
# =========================================================

def build_segments(ro, rd):
    events = []

    for i in range(len(means)):

        eig = np.linalg.eigvals(covs[i]).real
        r = 3.0 * np.sqrt(np.max(np.abs(eig)) + EPS)

        hit = intersect_sphere(ro, rd, means[i], r)
        if hit is None:
            continue

        t0, t1 = hit
        events.append((t0, +1, i))
        events.append((t1, -1, i))

    events.sort()

    segs = []
    active = set()
    prev = 0.0

    for t, typ, idx in events:

        if t > prev:
            segs.append((prev, t, active.copy()))

        if typ == +1:
            active.add(idx)
        else:
            active.discard(idx)

        prev = t

    return segs

# =========================================================
# RENDER
# =========================================================

def render(camera_pos):
    img = np.zeros((img_size, img_size), dtype=np.float32)

    for i in range(img_size):
        for j in range(img_size):

            ro = camera_pos

            rd = normalize(np.array([
                (i / img_size - 0.5) * fov,
                (j / img_size - 0.5) * fov,
                1.0
            ]))

            segs = build_segments(ro, rd)

            T = 1.0
            L = 0.0

            for t0, t1, active in segs:

                if t1 < 0 or t0 > max_t:
                    continue

                t0 = max(t0, 0.0)
                t1 = min(t1, max_t)

                tau = 0.0

                if len(active) > 0:
                    for k in active:
                        tau += gaussian_tau(
                            ro, rd,
                            t0, t1,
                            means[k],
                            covs[k],
                            SIGMA_SCALE * weights[k]
                        )

                # stability clamp
                tau = min(max(tau, 0.0), 50.0)

                T_seg = np.exp(-DENSITY_SCALE * tau)

                # emission (normalized)
                L += T * (1.0 - T_seg)
                T *= T_seg

                if T < 1e-3:
                    break

            img[i, j] = L

    # normalize exposure (IMPORTANT for comparison)
    img = img / (np.max(img) + EPS)
    return img