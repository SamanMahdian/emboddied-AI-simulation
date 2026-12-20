"""Finds the beakers and the balance in the ZED 2i picture and calculates where they stand on the table.

A keypoint network (torchvision Keypoint R-CNN, BSD-3) marks four points per object:
    beaker    middle of the bottom, middle of the rim, and the rim 43 mm to the left and to the right
    balance   the four upper corners of the housing
The height of these points is known, because the objects stand on the table or on the weighing plate. So one picture is enough: the ray
through a pixel meets that height in one point. No depth image, real depth cameras often fail on glass.
"""
import math

import numpy as np
import torch
from torchvision.models.detection import keypointrcnn_resnet50_fpn

from . import balance
from .cart_scene import BEAKER_500_CFG, BEAKER_500_HEIGHT, ZED_POS, _zed, _zf, cross, unit

BEAKER, BALANCE = 1, 2  # classes
X0, Y0, X1, Y1 = 280, 180, 1000, 540  # part of the 1280 x 720 picture that shows the table
R, H = BEAKER_500_CFG.spawn.radius, BEAKER_500_HEIGHT
D, W, TOP = balance.DEPTH / 2, balance.WIDTH / 2, balance.HOUSING
# the keypoints from the origin of the object (middle of its bottom)
POINTS = {BEAKER: np.array([(0, 0, 0), (0, 0, H), (0, R, H), (0, -R, H)], float),
          BALANCE: np.array([(D, W, TOP), (D, -W, TOP), (-D, -W, TOP), (-D, W, TOP)], float)}
EYE = np.array(_zed(0.002, 0.06))  # left lens
_left = np.array(unit(cross((0.0, 0.0, 1.0), _zf)))
AXES = np.stack([-_left, -np.cross(np.array(_zf), _left), np.array(_zf)])  # right, down, ahead


def place_points(kind, x, y, yaw, z):
    c, s = math.cos(yaw), math.sin(yaw)
    p = POINTS[kind]
    if kind == BALANCE:
        p = np.stack([c * p[:, 0] - s * p[:, 1], s * p[:, 0] + c * p[:, 1], p[:, 2]], axis=1)
    return p + (x, y, z)


def to_pixels(points, K):
    rel = (points - EYE) @ AXES.T
    uv = rel @ np.asarray(K).T
    return uv[:, :2] / uv[:, 2:]


def to_table(pixels, heights, K):
    """Where the ray through each pixel reaches this height, (n, 2)."""
    rays = np.concatenate([pixels, np.ones((len(pixels), 1))], axis=1) @ np.linalg.inv(np.asarray(K)).T @ AXES
    t = (np.asarray(heights) - EYE[2]) / rays[:, 2]
    return EYE[:2] + t[:, None] * rays[:, :2]


def locate(kind, pixels, z, K):
    """(x, y, yaw) from the four keypoints. z: height of what the object stands on."""
    p = POINTS[kind]
    seen = to_table(pixels, p[:, 2] + z, K)
    if kind == BEAKER:
        return (*np.median(seen - p[:, :2], axis=0), 0.0)
    middle = seen.mean(axis=0)
    a, b = p[:, :2], seen - middle  # best rotation in the plane
    yaw = math.atan2((a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum(), (a * b).sum())
    return (*middle, yaw)


def save(state, path):
    """Large weights as 8 bit numbers with one scale per output channel, so the file is below the 100 MB limit of GitHub."""
    small = {}
    for k, v in state.items():
        v = v.detach().cpu()
        if v.is_floating_point() and v.dim() > 1 and v.numel() > 10000:
            scale = (v.float().abs().amax(dim=tuple(range(1, v.dim())), keepdim=True) / 127).clamp(min=1e-12)
            small[k] = ((v / scale).round().to(torch.int8), scale)
        else:
            small[k] = v
    torch.save(small, path)


def network(weights=None):
    """weights: a trained file, or None for the COCO start weights."""
    model = keypointrcnn_resnet50_fpn(weights=None, weights_backbone=None, num_classes=3, num_keypoints=4, min_size=720, max_size=1440)
    if weights:
        model.load_state_dict({k: v[0].float() * v[1] if isinstance(v, (tuple, list)) else v.float() for k, v in torch.load(weights, map_location="cpu", weights_only=True).items()})
    return model


class Detector:
    def __init__(self, weights, device="cuda:0", sure=0.7):
        self.model, self.device, self.sure = network(weights).eval().to(device), device, sure

    @torch.inference_mode()
    def find(self, image):
        """image: (720, 1280, 3) RGB. List of (class, score, keypoints in pixels)."""
        cut = torch.from_numpy(image[Y0:Y1, X0:X1].copy()).to(self.device).permute(2, 0, 1).float() / 255
        out = self.model([cut])[0]
        keep = out["scores"] > self.sure
        points = out["keypoints"][keep][..., :2].cpu().numpy() + (X0, Y0)
        return list(zip(out["labels"][keep].tolist(), out["scores"][keep].tolist(), points))
