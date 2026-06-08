import numpy as np
import matplotlib.pyplot as plt
import imageio

from render_segment import render as render_seg
from render_splat import render as render_splat

def camera_orbit(t, r=3):

    angle = 2*np.pi*t

    pos = np.array([
        r*np.cos(angle),
        0.2,
        r*np.sin(angle)
    ])

    return pos


frames_seg = []
frames_splat = []

for t in np.linspace(0,1,60):

    cam = camera_orbit(t)

    img1 = render_seg(cam)
    img2 = render_splat(cam)

    frames_seg.append(img1)
    frames_splat.append(img2)

    print("frame", t)

# =========================================================
# SAVE VIDEO
# =========================================================

imageio.mimsave("segment.mp4", frames_seg, fps=20)
imageio.mimsave("splat.mp4", frames_splat, fps=20)

# =========================================================
# DIFFERENCE VISUALIZATION
# =========================================================

diff = np.mean(np.abs(np.array(frames_seg)-np.array(frames_splat)),axis=0)

plt.imshow(diff.T,cmap="hot")
plt.title("Temporal Difference")
plt.show()