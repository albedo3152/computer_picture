import openvdb as vdb
import numpy as np
from sklearn.mixture import GaussianMixture
import matplotlib.pyplot as plt
import random

# =========================================================
# 1. LOAD VDB
# =========================================================

print("loading vdb...")

grid = vdb.read("data/wdas_cloud.vdb", "density")

print("grid loaded")

# =========================================================
# 2. GET BBOX + ACCESSOR
# =========================================================

bbox = grid.evalActiveVoxelBoundingBox()

min_b, max_b = bbox

print("bbox min:", min_b)
print("bbox max:", max_b)

acc = grid.getAccessor()

# =========================================================
# 3. SPARSE VOXEL EXTRACTION
# =========================================================

points = []
weights = []

# ---------------------------------
# SPEED CONTROL
# ---------------------------------

step = 8
density_threshold = 0.01
random_keep = 0.15

print("extracting sparse voxels...")

count = 0

for x in range(min_b[0], max_b[0], step):

    for y in range(min_b[1], max_b[1], step):

        for z in range(min_b[2], max_b[2], step):

            try:
                v = acc.getValue((x, y, z))
            except:
                continue

            # skip empty
            if v < density_threshold:
                continue

            # random subsampling
            if random.random() > random_keep:
                continue

            points.append([x, y, z])
            weights.append(v)

            count += 1

            if count % 5000 == 0:
                print("voxels:", count)

points = np.array(points, dtype=np.float32)
weights = np.array(weights, dtype=np.float32)

print("final voxel count:", len(points))

if len(points) < 100:
    raise Exception("Too few points extracted")

# =========================================================
# 4. NORMALIZATION
# =========================================================

min_b = np.array(min_b, dtype=np.float32)
max_b = np.array(max_b, dtype=np.float32)

center = (min_b + max_b) * 0.5
scale = np.max(max_b - min_b)

points = (points - center) / scale

weights = weights / (weights.max() + 1e-8)

print("normalized")

# =========================================================
# 5. GMM FITTING
# =========================================================

n_components = 64

print("fitting GMM...")

gmm = GaussianMixture(
    n_components=n_components,
    covariance_type='full',
    max_iter=100,
    init_params='kmeans',
    random_state=0
)

# sklearn doesn't support sample_weight well here
# so we fit directly

gmm.fit(points)

print("GMM finished")

means = gmm.means_
covs = gmm.covariances_
mix_weights = gmm.weights_

# =========================================================
# 6. PRUNE SMALL GAUSSIANS
# =========================================================

sizes = np.linalg.det(covs)

mask = sizes > np.percentile(sizes, 15)

means = means[mask]
covs = covs[mask]
mix_weights = mix_weights[mask]

print("remaining primitives:", len(means))

# =========================================================
# 7. SAVE
# =========================================================

np.save("means.npy", means)
np.save("covs.npy", covs)
np.save("gmm_weights.npy", mix_weights)

print("saved:")
print("means.npy")
print("covs.npy")
print("gmm_weights.npy")

# =========================================================
# 8. VISUALIZATION
# =========================================================

fig = plt.figure(figsize=(8,8))
ax = fig.add_subplot(111, projection='3d')

ax.scatter(
    means[:,0],
    means[:,1],
    means[:,2],
    s=8
)

ax.set_title("Gaussian Primitives")

plt.show()
