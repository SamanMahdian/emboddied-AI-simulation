"""Trains the keypoint network for the beakers and the balance on the pictures from make_pictures.py, and tests it.

    python scripts/train_detector.py --data data/zed --test data/zed_test --out policies/zed_detector.pt
    python scripts/train_detector.py --test data/zed_test --weights policies/zed_detector.pt      # only the test
"""
import argparse
import csv
import json
import os
import random
import sys

import numpy as np

from isaaclab.app import AppLauncher

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
parser = argparse.ArgumentParser()
parser.add_argument("--data")
parser.add_argument("--test", required=True)
parser.add_argument("--out")
parser.add_argument("--weights")
parser.add_argument("--epochs", type=int, default=6)
parser.add_argument("--batch", type=int, default=4)
parser.add_argument("--errors", help="csv with the error of every object, for weigh_run.py --errors")
parser.add_argument("--show", help="picture with the found points")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app  # only because the sizes of the objects are in the Isaac Lab configs

import cv2  # noqa: E402
import torch  # noqa: E402
from torchvision.models.detection import KeypointRCNN_ResNet50_FPN_Weights  # noqa: E402

from ur7e_tasks import detector  # noqa: E402
from ur7e_tasks.detector import BALANCE, BEAKER, X0, X1, Y0, Y1  # noqa: E402

NAMES = {"receiver": BEAKER, "object": BEAKER, "balance": BALANCE}


def labels(folder):
    with open(os.path.join(folder, "labels.json")) as f:
        return json.load(f)


class Pictures(torch.utils.data.Dataset):
    def __init__(self, folder):
        self.folder, self.labels = folder, labels(folder)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        label = self.labels[i]
        img = cv2.imread(os.path.join(self.folder, label["file"]))[Y0:Y1, X0:X1, ::-1].astype(np.float32) / 255
        img = img * random.uniform(0.7, 1.3) * np.float32([random.uniform(0.93, 1.07) for _ in range(3)]) + random.uniform(-0.05, 0.05)
        if random.random() < 0.3:
            img = cv2.GaussianBlur(img, (3, 3), random.uniform(0.3, 1.0))
        img = np.clip(img + np.random.randn(*img.shape).astype(np.float32) * random.uniform(0, 0.02), 0, 1)
        boxes, classes, points = [], [], []
        for name, kind in NAMES.items():
            if name not in label:
                continue
            p = label[name]
            px = detector.to_pixels(detector.place_points(kind, p["x"], p["y"], p["yaw"], p["z"]), label["K"]) - (X0, Y0)
            low, high = px.min(0) - 6, px.max(0) + 6
            boxes.append([*low, *high])
            classes.append(kind)
            points.append(np.concatenate([px, np.ones((4, 1))], axis=1))
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), {
            "boxes": torch.tensor(np.array(boxes), dtype=torch.float32), "labels": torch.tensor(classes),
            "keypoints": torch.tensor(np.array(points), dtype=torch.float32)}


def train():
    model = detector.network()
    start = KeypointRCNN_ResNet50_FPN_Weights.COCO_V1.get_state_dict(progress=False)
    mine = model.state_dict()
    # everything from COCO except the last layers, they have other classes and points there
    model.load_state_dict({k: start[k] if k in start and start[k].shape == v.shape else v for k, v in mine.items()})
    model.train().cuda()
    data = torch.utils.data.DataLoader(Pictures(args.data), batch_size=args.batch, shuffle=True, collate_fn=lambda b: tuple(zip(*b)), drop_last=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 2e-4, total_steps=args.epochs * len(data), pct_start=0.1)
    scaler = torch.amp.GradScaler()
    for epoch in range(args.epochs):
        total = 0.0
        for k, (images, targets) in enumerate(data):
            with torch.autocast("cuda", dtype=torch.float16):
                losses = model([i.cuda() for i in images], [{a: b.cuda() for a, b in t.items()} for t in targets])
                loss = sum(losses.values())
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
            total += loss.item()
            if k % 100 == 99:
                print(f"RESULT epoch {epoch + 1} picture {(k + 1) * args.batch} loss {total / (k + 1):.3f} points {losses['loss_keypoint'].item():.3f}", flush=True)
        detector.save(model.state_dict(), args.out)


def test(weights):
    """Position error on pictures that were not used for training."""
    find = detector.Detector(weights)
    errors, turned, missed, extra = {}, [], {}, 0
    shown, rows = [], []
    for label in labels(args.test):
        img = cv2.imread(os.path.join(args.test, label["file"]))[..., ::-1]
        found = find.find(img)
        used = set()
        for name, kind in NAMES.items():
            if name not in label:
                continue
            p = label[name]
            spots = [(np.hypot(q[0] - p["x"], q[1] - p["y"]), i, q) for i, (c, _, px) in enumerate(found) if c == kind
                     for q in [detector.locate(kind, px, p["z"], label["K"])]]
            kind_name = name if name == "balance" else "beaker on the balance" if p["z"] > 0.02 else "beaker on the table"
            if not spots or min(spots)[0] > 0.05:
                missed[kind_name] = missed.get(kind_name, 0) + 1
                rows.append([kind_name, 0, 0, 0, 0])
                continue
            e, i, q = min(spots)
            used.add(i)
            errors.setdefault(kind_name, []).append((1000 * e, 1000 * (q[0] - p["x"]), 1000 * (q[1] - p["y"])))
            rows.append([kind_name, 1, *(round(1000 * (a - b), 2) for a, b in zip(q[:2], (p["x"], p["y"]))), round(float(np.degrees(q[2] - p["yaw"])), 3) if kind == BALANCE else 0])
            if kind == BALANCE:
                turned.append(abs(np.degrees(q[2] - p["yaw"])))
        extra += len(found) - len(used)
        if args.show and len(shown) < 6:
            pic = img[..., ::-1].copy()
            for c, _, px in found:
                for u, v in px:
                    cv2.circle(pic, (round(u), round(v)), 3, (0, 0, 255) if c == BEAKER else (0, 200, 0), -1, cv2.LINE_AA)
            shown.append(cv2.resize(pic[Y0:Y1, X0:X1], None, fx=1.3, fy=1.3))
    for name, e in errors.items():
        e = np.array(e)
        print(f"RESULT {name}: {len(e)} found, {missed.get(name, 0)} missed, error median {np.median(e[:, 0]):.1f} mm, 95 % below {np.percentile(e[:, 0], 95):.1f} mm, "
              f"largest {e[:, 0].max():.1f} mm, mean x {e[:, 1].mean():+.1f} y {e[:, 2].mean():+.1f} mm", flush=True)
    print(f"RESULT balance turned wrong by median {np.median(turned):.2f} deg, 95 % below {np.percentile(turned, 95):.2f} deg. Wrong extra objects: {extra}", flush=True)
    if args.errors:
        with open(args.errors, "w", newline="") as f:
            csv.writer(f).writerows([["what", "found", "x_mm", "y_mm", "yaw_deg"], *rows])
    if args.show:
        cv2.imwrite(args.show, np.vstack([np.hstack(shown[i:i + 2]) for i in range(0, 6, 2)]))


if args.data:
    train()
test(args.weights or args.out)
sys.stdout.flush()
os._exit(0)
