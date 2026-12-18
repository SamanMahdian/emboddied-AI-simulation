"""How much room the two OpenArm hands have at the handover, and whether the arms reach every point. Two modes:

    python scripts/handover_geometry.py --headless                      # search: all pairs of hand directions
    python scripts/handover_geometry.py --checkpoint <policy> --headless  # check: smallest gap between the arms while a policy runs

Collisions between the two arms are off in the simulation (with them on the arms got stuck), so nothing else keeps the hands
apart. The room is measured on points spread over the meshes, every 2.5 mm. A gap near 0 means the meshes cross.

A hand direction is (azimuth, pitch): azimuth = turned inwards from straight ahead, pitch = down from horizontal, in deg.
"""
import argparse
import math
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--num_envs", type=int, default=None)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from pxr import Usd, UsdGeom, UsdPhysics  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from isaaclab.utils.math import axis_angle_from_quat, matrix_from_quat, quat_apply, quat_from_matrix, quat_inv, quat_mul  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import lab_tasks  # noqa: E402, F401
from lab_tasks.handover_mdp import BODY_HEIGHT, GRASP_HEIGHT, OPEN, TOOL  # noqa: E402
from lab_tasks.tube_scene import CAP_RADIUS, RACK_HEIGHT, SEAT, TUBE_RADIUS  # noqa: E402

TASK = "OpenArm-Handover-v0"
cfg = load_cfg_from_registry(TASK, "env_cfg_entry_point")
cfg.scene.num_envs = args.num_envs or (6 if args.checkpoint else 1024)
cfg.curriculum = None
env = gym.make(TASK, cfg=cfg)
base = env.unwrapped
robot, origin, N = base.scene["robot"], base.scene.env_origins, base.num_envs
rng = np.random.default_rng(0)


# ---------- points on the meshes, in the frame of their body ----------

def surface_points(triangles, step=0.0025):
    normal = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    area = np.linalg.norm(normal, axis=1) / 2
    k = max(50, int(area.sum() / step**2))
    i = rng.choice(len(triangles), k, p=area / area.sum())
    u = rng.random((k, 2))
    u[u.sum(1) > 1] = 1 - u[u.sum(1) > 1]
    t = triangles[i]
    return t[:, 0] + u[:, :1] * (t[:, 1] - t[:, 0]) + u[:, 1:] * (t[:, 2] - t[:, 0])


stage, cache = omni.usd.get_context().get_stage(), UsdGeom.XformCache()
bodies = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot"))
          if p.GetName() in robot.body_names and p.HasAPI(UsdPhysics.RigidBodyAPI)}
points = {}
for name, body in bodies.items():
    to_body, parts = cache.GetLocalToWorldTransform(body).RemoveScaleShear().GetInverse(), []
    for prim in Usd.PrimRange(body, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh) or UsdGeom.Imageable(prim).ComputePurpose() == "guide" or prim.HasAPI(UsdPhysics.CollisionAPI):
            continue
        mesh = UsdGeom.Mesh(prim)
        v = np.array(mesh.GetPointsAttr().Get(), dtype=float)
        v = (np.c_[v, np.ones(len(v))] @ np.array(cache.GetLocalToWorldTransform(prim) * to_body))[:, :3]
        faces, k = [], 0
        idx = np.array(mesh.GetFaceVertexIndicesAttr().Get())
        for n in mesh.GetFaceVertexCountsAttr().Get():
            faces += [(idx[k], idx[k + j], idx[k + j + 1]) for j in range(1, n - 1)]
            k += n
        parts.append(surface_points(v[np.array(faces)]))
    if parts:
        points[name] = np.concatenate(parts)


def in_world(names, i=0):
    pos, rot = (robot.data.body_link_pos_w[i] - origin[i]).cpu().numpy(), matrix_from_quat(robot.data.body_link_quat_w[i]).cpu().numpy()
    return {n: points[n] @ rot[robot.body_names.index(n)].T + pos[robot.body_names.index(n)] for n in names}


def side_of(name):
    return "left" if name.startswith("openarm_left_") else "right" if name.startswith("openarm_right_") else None


if args.checkpoint:
    # ---------- check: smallest gap between left and right arm while the policy runs ----------
    from rsl_rl.runners import OnPolicyRunner

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    agent = load_cfg_from_registry(TASK, "rsl_rl_cfg_entry_point")
    wrapped = RslRlVecEnvWrapper(env, clip_actions=agent.clip_actions)
    runner = OnPolicyRunner(wrapped, agent.to_dict(), log_dir=None, device=agent.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=base.device)
    left = [n for n in points if side_of(n) == "left" and not n.endswith(("link1", "link2"))]
    right = [n for n in points if side_of(n) == "right" and not n.endswith(("link1", "link2"))]
    gaps = {}
    obs = wrapped.get_observations()
    with torch.inference_mode():
        for t in range(base.max_episode_length - 1):
            obs, _, _, _ = wrapped.step(policy(obs))
            if t % 4:
                continue
            for i in range(N):
                w = in_world(left + right, i)
                trees = {n: cKDTree(w[n]) for n in right}
                for a in left:
                    for b in right:
                        d = trees[b].query(w[a], distance_upper_bound=0.1)[0].min()
                        if d < gaps.get((a, b), (1.0,))[0]:
                            gaps[a, b] = (d, i, t)
    print(f"\nsmallest gaps between the arms, {N} episodes:")
    for (a, b), (d, i, t) in sorted(gaps.items(), key=lambda x: x[1][0])[:8]:
        print(f"  {a} - {b}: {d * 1000:.1f} mm (env {i}, step {t})")
    sys.stdout.flush()
    os._exit(0)


# ---------- search ----------

def put(joints):
    robot.write_joint_state_to_sim(joints, joints * 0)
    base.sim.forward()
    robot.update(0.0)


def hand_points(opening):
    """Points of the right hand and fingers, relative to the point between the fingertips, in hand axes."""
    joints = robot.data.default_joint_pos.clone()
    joints[:, robot.find_joints("openarm_right_finger_joint.*")[0]] = opening
    put(joints)
    names = [n for n in points if side_of(n) == "right" and ("finger" in n or "link7" in n)]
    w = np.concatenate(list(in_world(names).values()))
    b = robot.body_names.index("openarm_right_hand")
    pos, rot = (robot.data.body_link_pos_w[0, b] - origin[0]).cpu().numpy(), matrix_from_quat(robot.data.body_link_quat_w[0, b]).cpu().numpy()
    return (w - pos) @ rot - np.array([0.0, 0.0, TOOL])


def frame(side, azimuth, pitch):
    """Hand axes in the env frame: z along the fingers, y = direction in which the fingers close (horizontal)."""
    c, s = math.cos(math.radians(azimuth)), math.sin(math.radians(azimuth))
    cp, sp = math.cos(math.radians(pitch)), math.sin(math.radians(pitch))
    m = 1 if side == "right" else -1
    z = np.array([cp * c, m * cp * s, -sp])
    y = np.array([m * s, -c, 0.0])
    return np.stack([np.cross(y, z), y, z], 1)


limits = robot.data.soft_joint_pos_limits[0]


def reach(side, targets, rotations, restarts=32, steps=90):
    """For each target: smallest distance to a joint limit (rad) of the best of `restarts` IK solutions, -1 = not reached."""
    J = robot.find_joints(f"openarm_{side}_joint.*")[0]
    b = robot.find_bodies(f"openarm_{side}_hand")[0][0]
    lo, hi = limits[J, 0] + 0.05, limits[J, 1] - 0.05
    pos_all = torch.tensor(np.array(targets), device=base.device).float()
    quat_all = quat_from_matrix(torch.tensor(np.array(rotations), device=base.device).float())
    per, out = N // restarts, []
    for first in range(0, len(pos_all), per):
        n = min(per, len(pos_all) - first)
        which = (torch.arange(N, device=base.device) // restarts).clamp(max=n - 1) + first
        p, q = pos_all[which], quat_all[which]
        joints = robot.data.default_joint_pos.clone()
        joints[:, J] = lo + torch.rand(N, 7, device=base.device) * (hi - lo)
        ahead = torch.tensor([0.0, 0.0, TOOL], device=base.device).repeat(N, 1)
        for k in range(steps):
            put(joints)
            arm = quat_apply(robot.data.body_link_quat_w[:, b], ahead)
            e_pos = p - (robot.data.body_link_pos_w[:, b] - origin + arm)
            e_rot = axis_angle_from_quat(quat_mul(q, quat_inv(robot.data.body_link_quat_w[:, b])))
            if k == steps - 1:
                break
            jac = robot.root_physx_view.get_jacobians()[:, b - 1][:, :, J].clone()
            jac[:, :3] += torch.cross(jac[:, 3:], arm.unsqueeze(-1).expand(-1, -1, 7), dim=1)
            e = torch.cat([e_pos.clamp(-0.1, 0.1), e_rot.clamp(-0.4, 0.4)], 1).unsqueeze(-1)
            step = jac.transpose(1, 2) @ torch.linalg.solve(jac @ jac.transpose(1, 2) + 1e-3 * torch.eye(6, device=base.device), e)
            joints[:, J] = torch.clamp(joints[:, J] + step.squeeze(-1), lo, hi)
        ok = (e_pos.norm(dim=1) < 0.002) & (e_rot.norm(dim=1) < 0.02)
        margin = torch.where(ok, torch.minimum(joints[:, J] - lo, hi - joints[:, J]).amin(1), -1.0)
        out += [margin[which == first + t].max().item() for t in range(n)]
    return np.array(out)


DIRECTIONS = [(a, p) for a in [-20, 0, 20, 35, 50, 70] for p in [0, 15, 30, 45, 60, 75]]
HEIGHT = {"cap": GRASP_HEIGHT, "body": BODY_HEIGHT}
RADIUS = {"cap": CAP_RADIUS, "body": TUBE_RADIUS}
RACKS = [(0.30, 0.20), (0.38, 0.20), (0.30, 0.28), (0.38, 0.28)]  # rack places, y of the left arm (mirrored for the right). The search needs the first three
MEETS = [0.25, 0.32, 0.40]  # x of the handover point, y = 0
LOW, HIGH = 0.150, 0.190  # tube bottom at the handover
MIRROR = np.diag([1.0, -1.0, 1.0])  # the arms are mirror images, so the right arm stands in for both

with torch.inference_mode():
    # the upper hand shut or opened to let go, the lower one shut or opened to take the tube
    hand = {(g, closed): hand_points(RADIUS[g] if closed else OPEN["right"]) for g in HEIGHT for closed in [True, False]}
    letting_go = {g: hand_points(OPEN["left"]) for g in HEIGHT}
    # lowest point of the right hand over the rack while it holds the tube body in the hole
    for d in DIRECTIONS:
        w = hand["body", True] @ frame("right", *d).T
        over = (np.abs(w[:, 0]) < 0.045) & (np.abs(w[:, 1]) < 0.045)
        if over.any() and w[over, 2].min() + SEAT + BODY_HEIGHT < RACK_HEIGHT + 0.005:
            DIRECTIONS.remove(d)
    targets = []
    for d in DIRECTIONS:
        for g in HEIGHT:
            targets += [(d, g, "rack", xy, z) for xy in RACKS for z in [SEAT + HEIGHT[g], SEAT + HEIGHT[g] + 0.08]]
            targets += [(d, g, "meet", x, z) for x in MEETS for z in [LOW + HEIGHT[g], HIGH + HEIGHT[g]]]
    pos = [(t[3][0], -t[3][1], t[4]) if t[2] == "rack" else (t[3], 0.0, t[4]) for t in targets]
    margin = dict(zip(targets, reach("right", pos, [frame("right", *t[0]) for t in targets])))
    found = []
    for upper, lower in [("cap", "body"), ("body", "cap")]:
        for dl in DIRECTIONS:
            tree = cKDTree((hand[upper, True] @ frame("right", *dl).T) @ MIRROR + np.array([0, 0, HEIGHT[upper]]))
            for dr in DIRECTIONS:
                lower_points = {c: hand[lower, c] @ frame("right", *dr).T + np.array([0, 0, HEIGHT[lower]]) for c in [True, False]}
                gap = min(tree.query(lower_points[c], distance_upper_bound=0.1)[0].min() for c in [True, False])
                opened = cKDTree((letting_go[upper] @ frame("right", *dl).T) @ MIRROR + np.array([0, 0, HEIGHT[upper]]))
                gap = min(gap, opened.query(lower_points[True], distance_upper_bound=0.1)[0].min())
                for x in MEETS:
                    for z in [LOW, HIGH]:
                        worst = min([margin[dl, upper, "rack", xy, zz] for xy in RACKS[:3] for zz in [SEAT + HEIGHT[upper], SEAT + HEIGHT[upper] + 0.08]]
                                    + [margin[dr, lower, "rack", xy, zz] for xy in RACKS[:3] for zz in [SEAT + HEIGHT[lower], SEAT + HEIGHT[lower] + 0.08]]
                                    + [margin[dl, upper, "meet", x, z + HEIGHT[upper]], margin[dr, lower, "meet", x, z + HEIGHT[lower]]])
                        if worst > 0.03 and gap > 0.008:
                            found.append((gap, worst, upper, dl, dr, x, z))
    print(f"\n{len(found)} combinations with more than 8 mm between the hands, all points reached (left hand holds ..., (azimuth, pitch)):")
    for gap, worst, upper, dl, dr, x, z in sorted(found, key=lambda f: -min(f[0] / 0.02, f[1] / 0.2))[:20]:
        print(f"  gap {gap * 1000:4.1f} mm, joint margin {worst:.2f} rad: left holds the {upper} {dl}, right {dr}, handover at x {x}, tube bottom {z}")
sys.stdout.flush()
os._exit(0)
