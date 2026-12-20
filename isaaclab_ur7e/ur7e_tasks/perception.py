"""What the robot believes about the table, instead of the exact positions from the simulator.

A detector finds both beakers and the balance (camera, or the true position plus an error for tests). The balance and a beaker on
the table stay where they were seen last. A beaker in the gripper moves with the arm: where it sits in the gripper is fixed at the
moment when the fingers stop closing, after that its pose follows from the joint angles.

Believed has the same interface as the environment, so the observations and the checks of the behavior tree can use it unchanged.
The number of beads in the beakers still comes from the simulator.
"""
import csv
import math
from types import SimpleNamespace

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_inv, quat_mul

from . import balance, mdp, weigh_mdp
from .robot import FLANGE_BODY

BEAKERS = ("receiver", "object")
HELD_BY = {"place": "receiver", "pour": "object", "return": "object"}  # which beaker a skill grasps
# observations that depend on positions of objects
TERMS = ("beaker_pos", "on_balance", "beads_beaker", "display", "receiver_pos", "lip", "beaker_axis")


# where a grasped beaker sits (m), measured once over 60 runs: distance of its axis in front of the finger pads, and how far it slides
# down compared to the moment of the grasp. The closing fingers push it forward, so the place on the table alone is 1 to 2 cm off
IN_GRIPPER = {"receiver": (0.006, -0.001), "object": (0.016, -0.014)}
CONTACT = 0.85  # finger angle where the beaker counts as grasped, 1 = pads exactly at its diameter


def yaw_quat(yaw):
    zero = torch.zeros_like(yaw)
    return torch.stack([torch.cos(yaw / 2), zero, zero, torch.sin(yaw / 2)], dim=-1)


def true_places(env):
    """(x, y, yaw) from the robot for both beakers and the balance, only for tests and labels."""
    out = {}
    for name in (*BEAKERS, "balance"):
        data = env.scene[name].data
        q = data.root_quat_w
        yaw = torch.atan2(2 * (q[:, 0] * q[:, 3] + q[:, 1] * q[:, 2]), 1 - 2 * (q[:, 2] ** 2 + q[:, 3] ** 2))
        out[name] = torch.cat([(data.root_pos_w - env.scene["robot"].data.root_pos_w)[:, :2], yaw[:, None]], dim=-1)
    return out


class FixedError:
    """Detector for tests: the true place, but always wrong by the same distance in a random direction."""

    def __init__(self, env, mm, deg):
        self.env, self.mm, self.deg = env, mm, deg

    def __call__(self, believed):
        out = true_places(self.env)
        for name, p in out.items():
            a = 2 * math.pi * torch.rand(len(p), device=p.device)
            p[:, 0] += self.mm / 1000 * torch.cos(a)
            p[:, 1] += self.mm / 1000 * torch.sin(a)
            p[:, 2] += math.radians(self.deg) * torch.sign(torch.rand_like(a) - 0.5)
        return out, {name: torch.ones(len(p), dtype=torch.bool, device=p.device) for name, p in out.items()}


class MeasuredError:
    """Detector for large tests without pictures: the true place plus a random error from the list that train_detector.py measured
    with the ZED pictures. Objects that were not found there are not found here equally often."""

    def __init__(self, env, path):
        with open(path) as f:
            rows = list(csv.DictReader(f))
        self.env, self.lists = env, {}
        for what in ("beaker on the table", "beaker on the balance", "balance"):
            self.lists[what] = torch.tensor([[float(r[k]) for k in ("found", "x_mm", "y_mm", "yaw_deg")] for r in rows if r["what"] == what], device=env.device)

    def __call__(self, believed):
        out, found = true_places(self.env), {}
        n, dev = self.env.num_envs, self.env.device

        def sample(what):
            rows = self.lists[what]
            if believed.new:  # nothing known yet, so the robot looks until it finds everything
                rows = rows[rows[:, 0] > 0]
            return rows[torch.randint(len(rows), (n,), device=dev)]

        for name, p in out.items():
            e = sample("balance" if name == "balance" else "beaker on the table")
            if name != "balance":
                e = torch.where((believed.support[name] > 0)[:, None], sample("beaker on the balance"), e)
            found[name] = e[:, 0] > 0
            p[:, :2] += e[:, 1:3] / 1000
            p[:, 2] += torch.deg2rad(e[:, 3])
        return out, found


class ZedDetector:
    """Finds the objects in the picture of the ZED 2i (one environment). The network doesn't know which beaker is which, so each
    beaker is the one closest to where it was last, at the start the one closest to the middle of its area."""

    def __init__(self, env, weights, areas, take_picture):
        from . import detector

        self.env, self.find, self.take_picture, self.d = env, detector.Detector(weights, env.device), take_picture, detector
        self.areas = {name: [sum(a) / 2 for a in areas[k]] for name, k in (("receiver", "empty"), ("object", "full"), ("balance", "balance"))}
        self.image, self.labels = None, []  # for the video: the last picture and (text, class, points)
        self.log = []  # (object, found, error in mm) for the result table, the robot doesn't use it

    def __call__(self, believed):
        dev, K = self.env.device, self.env.scene["zed_left"].data.intrinsic_matrices[0].cpu().numpy()
        self.image = self.take_picture()
        seen = self.find.find(self.image)
        self.labels = []
        root = self.env.scene["robot"].data.root_pos_w[0]
        last = {k: self.areas[k] if believed.new else (believed.pos[k][0] - root)[:2].tolist() for k in self.areas}
        out = {k: torch.tensor([[*xy, 0.0]], device=dev) for k, xy in last.items()}
        found = {k: torch.zeros(1, dtype=torch.bool, device=dev) for k in out}
        pairs = []
        for i, (kind, _, pixels) in enumerate(seen):
            for name in out:
                if (name == "balance") != (kind == self.d.BALANCE) or (name in BEAKERS and believed.held[name][0]):
                    continue
                place = self.d.locate(kind, pixels, believed.support[name][0].item() if name in BEAKERS else 0.0, K)
                pairs.append((math.dist(place[:2], last[name]), i, name, place))
        used = set()
        for far, i, name, place in sorted(pairs, key=lambda p: p[0]):
            if i in used or found[name][0] or far > (0.15 if believed.new else 0.10):
                continue
            used.add(i)
            out[name][0] = torch.tensor(place, device=dev)
            found[name][0] = True
            text = {"receiver": "beaker 1", "object": "beaker 2", "balance": "balance"}[name]
            self.labels.append((f"{text}  x {place[0] * 100:.1f}  y {place[1] * 100:.1f}", seen[i][0], seen[i][2]))
        true = true_places(self.env)
        for name in out:
            if name == "balance" or not believed.held[name][0]:
                self.log.append((name, bool(found[name][0]), 1000 * (out[name] - true[name])[0, :2].norm().item()))
        return out, found


class Believed:
    """The environment as the robot sees it."""

    def __init__(self, env, detector):
        self.env, self.detector, n, dev = env, detector, env.num_envs, env.device
        self.new = True  # nothing seen yet
        self.pos = {k: torch.zeros(n, 3, device=dev) for k in (*BEAKERS, "balance")}
        self.quat = {k: torch.zeros(n, 4, device=dev) for k in (*BEAKERS, "balance")}
        self.held = {k: torch.zeros(n, dtype=torch.bool, device=dev) for k in BEAKERS}
        self.support = {k: torch.zeros(n, device=dev) for k in BEAKERS}  # height of what the beaker stands on
        self.rel_pos = {k: torch.zeros(n, 3, device=dev) for k in BEAKERS}
        self.rel_quat = {k: torch.zeros(n, 4, device=dev) for k in BEAKERS}
        self.grip = {k: mdp.gripper_on_beaker(env, SceneEntityCfg(k)) for k in BEAKERS}  # finger angle with the beaker between the fingers
        self.flange = env.scene["robot"].find_bodies(FLANGE_BODY)[0][0]
        things = {k: SimpleNamespace(data=SimpleNamespace(root_pos_w=self.pos[k], root_quat_w=self.quat[k]), cfg=env.scene[k].cfg) for k in self.pos}
        self.scene = _Scene(env.scene, things)
        manager = env.observation_manager
        for group, names in manager.active_terms.items():
            for name, cfg in zip(names, manager._group_obs_term_cfgs[group]):
                if name in TERMS:
                    cfg.func = self._seen(cfg.func)
                elif name == "target" and group == "place":
                    cfg.func, cfg.params = self.plate, {}

    def __getattr__(self, name):  # everything else is the real environment
        return getattr(self.env, name)

    def _seen(self, func):
        return lambda env, **params: func(self, **params)

    def plate(self, env):
        """Target of the first skill: the middle of the weighing plate."""
        out = torch.zeros(self.env.num_envs, 7, device=self.env.device)
        out[:, :3] = balance.point_w(self, balance.PLATE) - self.env.scene["robot"].data.root_pos_w
        out[:, 2] = balance.HEIGHT + weigh_mdp.H / 2
        out[:, 3] = 1.0
        return out

    def look(self, who):
        """New picture. who: environments that take one. A beaker in the gripper is not searched."""
        places, found = self.detector(self)
        root = self.env.scene["robot"].data.root_pos_w
        for name, p in places.items():
            use = who & found[name]
            if name in BEAKERS:
                use = use & ~self.held[name]
                z = weigh_mdp.ON_TABLE + self.support[name]
                quat = yaw_quat(torch.zeros_like(p[:, 2]))
            else:
                z = torch.full_like(p[:, 2], 0.001)
                quat = yaw_quat(p[:, 2])
            self.pos[name][use] = (root + torch.cat([p[:, :2], z[:, None]], dim=-1))[use]
            self.quat[name][use] = quat[use]

    def reset(self):
        for name in BEAKERS:
            self.held[name][:] = False
            self.support[name][:] = 0.0
        self.new = True
        self.look(torch.ones_like(self.held["object"]))
        self.new = False

    def update(self, skills):
        """After every step. skills: the active skill of each environment."""
        robot = self.env.scene["robot"]
        tcp = mdp.tcp_pos_w(self.env)
        quat = robot.data.body_link_quat_w[:, self.flange]
        pads = mdp.finger_pads_w(robot)
        closing = pads[:, 0] - pads[:, 1]
        closing = closing / closing.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        finger = mdp.gripper_pos(self.env)[:, 0]
        wants_close = self.env.action_manager.action[:, -1] < 0
        for name in BEAKERS:
            mine = torch.tensor([HELD_BY.get(s) == name for s in skills], device=self.env.device)
            near = (self.pos[name] - tcp).norm(dim=-1) < 0.08
            # the fingers are at the width of the beaker. Waiting until they stand still is too late, the arm already lifts then
            grasp = mine & near & wants_close & (finger > CONTACT * self.grip[name]) & ~self.held[name]
            if grasp.any():
                rel = self.pos[name] - tcp
                tool = mdp.tool_axis_w(self.env)
                up = torch.cross(tool, closing, dim=-1)
                ahead, slide = IN_GRIPPER[name]
                # in the closing direction it is in the middle of the fingers
                rel = ahead * tool + ((rel * up).sum(-1, keepdim=True) + slide * up[:, 2:].sign()) * up
                self.rel_pos[name][grasp] = quat_apply_inverse(quat, rel)[grasp]
                self.rel_quat[name][grasp] = quat_mul(quat_inv(quat), self.quat[name])[grasp]
                self.held[name] |= grasp
            drop = self.held[name] & ~wants_close & (finger < 0.8 * self.grip[name])
            if drop.any():
                over = (self.pos[name] - balance.point_w(self, balance.PLATE))[:, :2].norm(dim=-1) < balance.PLATE_R
                self.support[name][drop] = torch.where(over, balance.HEIGHT, 0.0)[drop]
                self.held[name] &= ~drop
                self.pos[name][drop, 2] = (self.env.scene["robot"].data.root_pos_w[:, 2] + weigh_mdp.ON_TABLE + self.support[name])[drop]
                self.quat[name][drop] = yaw_quat(torch.zeros_like(finger))[drop]
            h = self.held[name]
            self.pos[name][h] = (tcp + quat_apply(quat, self.rel_pos[name]))[h]
            self.quat[name][h] = quat_mul(quat, self.rel_quat[name])[h]


class _Scene:
    def __init__(self, scene, things):
        self._scene, self._things = scene, things

    def __getitem__(self, name):
        return self._things[name] if name in self._things else self._scene[name]

    def __getattr__(self, name):
        return getattr(self._scene, name)
