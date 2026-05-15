import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import cv2

# ── load depth CSV ────────────────────────────────────────────────────────────
depth = np.loadtxt("photo_d.csv", delimiter=",", dtype=np.float32)  # 480 x 640, mm

# ── load RGB image ────────────────────────────────────────────────────────────
rgb = cv2.cvtColor(cv2.imread("photo.jpg"), cv2.COLOR_BGR2RGB)      # 480 x 640 x 3
rgb = cv2.resize(rgb, (depth.shape[1], depth.shape[0]))            # match depth size

# ── Kinect v1 intrinsics ──────────────────────────────────────────────────────
fx = 525.0   # focal length x
fy = 525.0   # focal length y
cx = 319.5   # principal point x
cy = 239.5   # principal point y

# ── build point cloud ─────────────────────────────────────────────────────────
h, w = depth.shape
u, v = np.meshgrid(np.arange(w), np.arange(h))

valid = depth > 0                          # ignore out-of-range pixels

Z = depth[valid] / 1000.0                 # mm → meters
X = (u[valid] - cx) * Z / fx
Y = (v[valid] - cy) * Z / fy

colors = rgb[valid] / 255.0               # normalize RGB to 0–1

# ── plot ──────────────────────────────────────────────────────────────────────
fig = plt.figure(figsize=(12, 8))
ax  = fig.add_subplot(111, projection='3d')

# subsample for performance (every 4th point)
step = 4
ax.scatter(X[::step], Z[::step], -Y[::step],
           c=colors[::step],
           s=0.5,
           marker='.')

ax.set_xlabel('X (m)')
ax.set_ylabel('Z depth (m)')
ax.set_zlabel('Y (m)')
ax.set_title('Kinect v1 — 3D Point Cloud')

plt.tight_layout()
ax.view_init(elev=35, azim=-45)
plt.savefig("pointcloud.jpg", dpi=150)
#plt.show()
print("Saved pointcloud.jpg")
