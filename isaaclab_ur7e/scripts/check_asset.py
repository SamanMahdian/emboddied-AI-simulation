"""Run this first. Spawns one UR7e + 2F-140 and prints what the tasks rely on.

    python scripts/check_asset.py --headless

Checks:
  - the UR5e USD loads with the Robotiq_2f_140 variant
  - joint and body names used in ur7e_tasks/robot.py exist
  - where the TCP ends up relative to the flange
  - the gripper actually closes
If a name is wrong, fix it in ur7e_tasks/robot.py.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import torch  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.assets import Articulation  # noqa: E402

from ur7e_tasks.robot import (  # noqa: E402
    ARM_JOINTS, FINGER_PAD_BODIES, FLANGE_BODY, GRIPPER_CLOSED, GRIPPER_JOINT, UR7E_2F140_CFG,
)

sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=0.01))
sim_utils.GroundPlaneCfg().func("/World/ground", sim_utils.GroundPlaneCfg(), translation=(0, 0, -1))
robot = Articulation(UR7E_2F140_CFG.replace(prim_path="/World/Robot"))
sim.reset()

print("\njoints:", robot.joint_names)
print("bodies:", robot.body_names)

missing = [n for n in ARM_JOINTS + [GRIPPER_JOINT] if n not in robot.joint_names]
missing += [n for n in FINGER_PAD_BODIES + [FLANGE_BODY] if n not in robot.body_names]
print("missing names:", missing or "none")


def tcp_report(tag):
    pads = [robot.body_names.index(n) for n in FINGER_PAD_BODIES]
    flange = robot.body_names.index(FLANGE_BODY)
    p = robot.data.body_pos_w[0]
    tcp = p[pads].mean(0)
    gap = (p[pads[0]] - p[pads[1]]).norm().item()
    print(f"[{tag}] flange {p[flange].tolist()}  tcp {tcp.tolist()}  "
          f"flange->tcp {(tcp - p[flange]).norm().item():.3f} m  pad gap {gap:.3f} m")


for _ in range(100):
    robot.write_data_to_sim()
    sim.step()
    robot.update(0.01)
tcp_report("open")

g = robot.joint_names.index(GRIPPER_JOINT)
target = robot.data.default_joint_pos.clone()
target[:, g] = GRIPPER_CLOSED
for _ in range(200):
    robot.set_joint_position_target(target)
    robot.write_data_to_sim()
    sim.step()
    robot.update(0.01)
tcp_report("closed")
print(f"finger_joint after closing: {robot.data.joint_pos[0, g].item():.3f} (target {GRIPPER_CLOSED})")

app.close()
