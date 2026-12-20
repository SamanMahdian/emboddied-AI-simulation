"""Reads the number on the balance from a camera picture, with the open source model PARSeq.

PARSeq (Bautista and Atienza, ECCV 2022, https://github.com/baudm/parseq, Apache 2.0) reads text in photos.
scripts/get_parseq.py downloads the code and the weights.

The picture of the display is cut out first. Where it is in the picture follows from the poses of camera and balance.
"""
import os
import sys
import warnings

import cv2
import numpy as np
import torch

from . import balance

THIRD_PARTY = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party")
WEIGHTS = os.path.join(THIRD_PARTY, "parseq-bb5792a6.pt")
CHARSET = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!\"#$%&'()*+,-./:;<=>?@[\\]^_`{|}~"
# the part of the display with the number, in the display frame (m): upper left, upper right, lower right, lower left
_l, _r, _h = -balance.SCREEN_W / 2 - 0.0005, -balance.SCREEN_W / 2 + balance.NUMBER_W, balance.SCREEN_H / 2 + 0.0005
CORNERS = [balance.on_screen(x, y) for x, y in ((_l, _h), (_r, _h), (_r, -_h), (_l, -_h))]


def corner_pixels(env, env_id=0):
    """Pixels of the four corners in the picture of the wrist camera, (4, 2), and the smallest distance in front of the lens.

    The camera pose comes from the arm (flange pose and the mounting of the camera). The pose that the camera sensor itself reports
    is the one from the start of the episode.
    """
    from isaaclab.utils.math import quat_apply

    from . import weigh_mdp
    from .robot import FLANGE_BODY

    robot = env.scene["robot"]
    flange = robot.find_bodies(FLANGE_BODY)[0][0]
    pos, quat = robot.data.body_link_pos_w[env_id, flange], robot.data.body_link_quat_w[env_id, flange]
    ahead, up, lens = (quat_apply(quat[None], quat.new_tensor(v)[None])[0]
                       for v in (weigh_mdp.CAMERA_AXIS, weigh_mdp.CAMERA_UP, weigh_mdp.ORBBEC_LENS))
    axes = torch.stack([torch.cross(ahead, up, dim=-1), -up, ahead])  # right, down, ahead
    points = torch.stack([balance.point_w(env, c)[env_id] for c in CORNERS])
    rel = (points - pos - lens) @ axes.T
    pixels = rel @ env.scene["orbbec"].data.intrinsic_matrices[env_id].T
    return (pixels[:, :2] / pixels[:, 2:]).cpu().numpy(), rel[:, 2].min().item()


def cut_out(image, corners, size=(256, 98)):
    """The number, seen straight from the front."""
    w, h = size
    to = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    return cv2.warpPerspective(image, cv2.getPerspectiveTransform(np.float32(corners), to), size, flags=cv2.INTER_CUBIC)


class Reader:
    def __init__(self, weights=WEIGHTS, device="cuda:0"):
        sys.path.insert(0, os.path.join(THIRD_PARTY, "parseq"))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            from strhub.data.utils import Tokenizer
            from strhub.models.parseq.model import PARSeq
        self.tokenizer = Tokenizer(CHARSET)
        # sizes from configs/model/parseq.yaml
        self.model = PARSeq(len(self.tokenizer), 25, (32, 128), (4, 8), 384, 6, 4, 12, 12, 4, 1, True, 1, 0.1)
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.model.eval().to(device)
        self.device = device
        allowed = [0] + [1 + CHARSET.index(c) for c in "0123456789.-"]  # 0 = end of the text
        self.blocked = torch.full((len(self.tokenizer) - 2,), float("-inf"), device=device)
        self.blocked[allowed] = 0.0

    def to_input(self, pictures):
        """RGB pictures of any size to (n, 3, 32, 128) between -1 and 1."""
        small = [cv2.resize(p, (128, 32), interpolation=cv2.INTER_AREA) for p in pictures]
        x = torch.from_numpy(np.stack(small)).to(self.device).permute(0, 3, 1, 2).float()
        return x / 127.5 - 1.0

    @torch.no_grad()
    def read(self, pictures, free=False):
        """List of (text, confidence). free=True lets the model answer with any character."""
        logits = self.model(self.tokenizer, self.to_input(pictures))
        if not free:
            logits = logits + self.blocked
        texts, probs = self.tokenizer.decode(logits.softmax(-1))
        return [(t, p.prod().item()) for t, p in zip(texts, probs)]


def to_grams(text):
    """Text to number, None if it can't be a value of this balance (one digit after the point)."""
    digits = text.replace(".", "")
    if not digits.isdigit() or len(digits) < 2 or ("." in text and text[-2] != "."):
        return None
    grams = int(digits) / 10
    return grams if grams <= balance.MAX_G else None
