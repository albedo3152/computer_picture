import numpy as np

means = np.load("means.npy")
covs = np.load("covs.npy")
weights = np.load("gmm_weights.npy")

img_size = 128
camera_pos = np.array([0,0,-3])

SIGMA_SCALE = 20.0

def project(p):
    x,y,z = p
    if z <= 0:
        return None
    return np.array([x/z, y/z, z])

def render_splat(camera_pos):

    img = np.zeros((img_size, img_size), dtype=np.float32)
    T = np.ones((img_size, img_size), dtype=np.float32)

    splats = []

    # =====================================================
    # collect + depth sort
    # =====================================================
    for i in range(len(means)):

        p = means[i] - camera_pos
        proj = project(p)

        if proj is None:
            continue

        x = int((proj[0] + 0.5) * img_size)
        y = int((proj[1] + 0.5) * img_size)

        if not (0 <= x < img_size and 0 <= y < img_size):
            continue

        z = proj[2]
        splats.append((z, i, x, y))

    splats.sort(key=lambda x: x[0], reverse=True)  # far → near

    # =====================================================
    # splatting
    # =====================================================
    for z, i, x, y in splats:

        # stable alpha scaling
        alpha = 1.0 - np.exp(-SIGMA_SCALE * weights[i])
        alpha = np.clip(alpha, 0.0, 0.95)

        for dx in range(-3, 4):
            for dy in range(-3, 4):

                xx = x + dx
                yy = y + dy

                if 0 <= xx < img_size and 0 <= yy < img_size:

                    w = np.exp(-(dx*dx + dy*dy) / 6.0)
                    a = alpha * w

                    img[xx, yy] += T[xx, yy] * a
                    T[xx, yy] *= (1.0 - a)

    # =====================================================
    # exposure normalization (CRITICAL for fair compare)
    # =====================================================
    img = img / (np.max(img) + 1e-8)

    return img