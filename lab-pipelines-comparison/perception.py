"""Camera -> 3D: depth back-projection, simple color segmentation, beaker pose.

The learned pipeline finds the beaker by color. The detector pipeline gets a
2D box from OWLv2 instead and only uses the 3D part.
"""
import numpy as np

# hue ranges in degrees (HSV), found by looking at the rendered images
HUE_RANGES = {
    "blue": [(200, 240)],
    "red": [(0, 12), (345, 360)],
    "orange": [(25, 60)],
    "purple": [(270, 310)],
}
TABLE_Z = 0.0


def backproject(depth, K, cam_pos, cam_rot):
    """Depth image (H, W) in m -> world points (H, W, 3). MuJoCo cameras look along -z, image v goes down."""
    h, w = depth.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    x = (u + 0.5 - K[0, 2]) / K[0, 0] * depth
    y = -(v + 0.5 - K[1, 2]) / K[1, 1] * depth
    z = -depth
    pts_cam = np.stack([x, y, z], axis=-1)
    return pts_cam @ cam_rot.T + cam_pos


def rgb_to_hsv(rgb):
    rgb = rgb.astype(np.float32) / 255.0
    mx, mn = rgb.max(-1), rgb.min(-1)
    diff = mx - mn + 1e-6
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    h = np.where(mx == r, (g - b) / diff % 6, np.where(mx == g, (b - r) / diff + 2, (r - g) / diff + 4)) * 60
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    return h, s, mx


def color_mask(rgb, color, min_sat=0.35, min_val=0.25):
    h, s, v = rgb_to_hsv(rgb)
    mask = np.zeros(h.shape, bool)
    for lo, hi in HUE_RANGES[color]:
        mask |= (h >= lo) & (h <= hi)
    return mask & (s > min_sat) & (v > min_val)


def estimate_beaker(points, mask, min_points=50):
    """Beaker center (x, y), top height and radius from the masked points. None if not found."""
    p = points[mask]
    p = p[p[:, 2] > TABLE_Z + 0.01]  # drop table and shadow pixels
    if len(p) < min_points:
        return None
    top_z = np.percentile(p[:, 2], 95)
    top = p[p[:, 2] > top_z - 0.01]
    center = np.median(top[:, :2], axis=0)
    radius = np.percentile(np.linalg.norm(top[:, :2] - center, axis=1), 95)
    return {"xy": center, "top_z": float(top_z), "radius": float(radius), "n_points": int(len(p))}
