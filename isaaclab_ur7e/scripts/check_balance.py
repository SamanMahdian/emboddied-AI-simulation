"""Checks the balance without a policy: does the display show the right weight, and can the wrist camera read it?

    python scripts/check_balance.py --out videos/balance --headless

Puts the beaker with a known number of beads on the balance, and moves the wrist camera over the display.
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--out", default="videos/balance")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import imageio.v2 as imageio  # noqa: E402
import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.scene import InteractiveScene  # noqa: E402

from ur7e_tasks import balance, pour_scene  # noqa: E402
from ur7e_tasks.cart_scene import ORBBEC_LENS, _f, _out  # noqa: E402
from ur7e_tasks.robot import ARM_JOINTS, FLANGE_BODY  # noqa: E402
from ur7e_tasks.side_grasp_env_cfg import START_POSE  # noqa: E402
from ur7e_tasks.weigh_scene import WeighCameraSceneCfg  # noqa: E402
from isaaclab.utils.math import quat_apply  # noqa: E402

render = sim_utils.RenderCfg(enable_translucency=True, enable_reflections=True)  # for the glass
sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01, render_interval=4, device="cuda:0", render=render))
cfg = WeighCameraSceneCfg(num_envs=1, env_spacing=5.0)
cfg.robot.init_state.joint_pos.update(START_POSE)
scene = InteractiveScene(cfg)
CAMERAS = ["view_front", "view_side", "orbbec", "zed_left", "view_display"]
sim.reset()
for name in CAMERAS:
    scene[name]._view._use_fabric = False
robot = scene["robot"]
dev = sim.device
os.makedirs(args.out, exist_ok=True)


class Env:  # the few things balance.py needs from an environment
    num_envs = 1


env = Env()
env.scene, env.device = scene, sim.device
display = balance.Display(env)
arm = robot.find_joints(ARM_JOINTS, preserve_order=True)[0]
flange = robot.find_bodies(FLANGE_BODY)[0][0]
q = robot.data.default_joint_pos.clone()
robot.write_joint_state_to_sim(q, torch.zeros_like(q))


def put(name, pos):
    pose = torch.tensor([[*pos, 1.0, 0.0, 0.0, 0.0]], device=dev)
    scene[name].write_root_pose_to_sim(pose)
    scene[name].write_root_velocity_to_sim(torch.zeros(1, 6, device=dev))


def put_beads(inside):
    """The first beads into the beaker on the balance, the others into the other beaker."""
    local = torch.tensor(pour_scene.bead_positions(), device=dev)
    pose = torch.zeros(1, len(local), 7, device=dev)
    pose[..., 3] = 1.0
    for i in range(len(local)):
        home = "receiver" if i < inside else "object"
        pose[0, i, :3] = scene[name_of[home]].data.root_pos_w[0] + local[i if i < inside else i - inside]
    scene["beads"].write_object_link_pose_to_sim(pose)
    scene["beads"].write_object_com_velocity_to_sim(torch.zeros(1, len(local), 6, device=dev))


name_of = {"receiver": "receiver", "object": "object"}


def step(n, render=False):
    for k in range(n):
        robot.set_joint_position_target(q)
        scene.write_data_to_sim()
        sim.step(render=render or k == n - 1)
        scene.update(0.01)
        if k % 4 == 3:
            display.update(0.04)


def view_error():
    """Wrist camera: 24 cm in front of the display, a bit above the view axis so the fingers are not in the way."""
    pos, quat = robot.data.body_link_pos_w[0, flange], robot.data.body_link_quat_w[0, flange]
    turn = lambda v: quat_apply(quat[None], torch.tensor([v], device=dev))[0]  # noqa: E731
    lens, f, up = pos + turn(ORBBEC_LENS), turn(_f), turn(_out)
    ray = torch.nn.functional.normalize(f + 0.25 * up, dim=0)
    n = balance.direction_w(env, balance.NORMAL)[0]
    look = torch.nn.functional.normalize(-n + 0.55 * balance.direction_w(env, balance.UP)[0], dim=0)  # from the robot side
    target = balance.point_w(env, balance.SCREEN)[0]
    e_rot = torch.cross(ray, look, dim=0) + 0.5 * torch.cross(up, balance.direction_w(env, balance.UP)[0], dim=0)
    return torch.cat([target - 0.24 * look - lens, e_rot]), lens - pos


step(30)
print("RESULT empty balance", display.text, f"{display.force_grams():.2f} g", flush=True)
for beads in (0, 10):
    top = balance.point_w(env, balance.PLATE)[0].tolist()
    put("receiver", (top[0], top[1], top[2] + 0.1205 / 2 + 0.001))
    scene.update(0.0)
    put_beads(beads)
    step(400)
    want = 160 + 10 * beads
    print(f"RESULT {beads} beads: should be {want} g, force {display.force_grams():.2f} g, display {display.text}", flush=True)
    for _ in range(400):
        e, lever = view_error()
        jac = robot.root_physx_view.get_jacobians()[0, flange - 1][:, arm]
        skew = torch.cross(jac[3:], lever[:, None].expand(-1, 6), dim=0)
        J = torch.cat([jac[:3] + skew, jac[3:]])
        dq = J.T @ torch.linalg.solve(J @ J.T + 1e-3 * torch.eye(6, device=dev), e.clamp(-0.1, 0.1))
        q[0, arm] = (q[0, arm] + 0.15 * dq).clamp(robot.data.joint_pos[0, arm] - 0.1, robot.data.joint_pos[0, arm] + 0.1)
        step(1)
    print("RESULT camera error", [round(v, 3) for v in view_error()[0].tolist()], "joints", [round(v, 3) for v in robot.data.joint_pos[0, arm].tolist()], flush=True)
    step(40, render=True)
    for name in CAMERAS:
        imageio.imwrite(f"{args.out}/{name}_{beads}.png", scene[name].data.output["rgb"][0, ..., :3].cpu().numpy())
sys.stdout.flush()
os._exit(0)
