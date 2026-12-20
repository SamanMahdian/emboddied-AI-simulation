"""Pictures of the ZED 2i with labels, to train the detector for the beakers and the balance.

    python scripts/make_pictures.py --count 3000 --out data/zed --headless

The arm and the objects start from saved end states of the single skills (logs/weigh_after_*.pt from weigh_eval.py), so the pictures
look like the moments when the robot needs one. Then the objects move by a random distance and the light changes. The label is the
place on the table in the robot frame, train_detector.py calculates the pixels.
"""
import argparse
import json
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
parser = argparse.ArgumentParser()
parser.add_argument("--count", type=int, default=3000)
parser.add_argument("--out", default="data/zed")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import math  # noqa: E402
import random  # noqa: E402

import imageio.v2 as imageio  # noqa: E402
import torch  # noqa: E402
from pxr import UsdLux  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from isaaclab.sim.utils import get_current_stage  # noqa: E402

from ur7e_tasks import balance, perception, pour_mdp, weigh_mdp  # noqa: E402
from ur7e_tasks.pour_scene import BEADS  # noqa: E402
from ur7e_tasks.weigh_env_cfg import HOME, PLACES, WeighAllEnvCfg_PLAY  # noqa: E402

cfg = WeighAllEnvCfg_PLAY()
cfg.seed = args.seed
for k in ("view_front", "view_side", "view_display", "view_cart", "orbbec"):
    setattr(cfg.scene, k, None)
env = ManagerBasedRLEnv(cfg)
env.scene["zed_left"]._view._use_fabric = False  # see record_views.py
env.reset()
scene, dev, robot = env.scene, env.device, env.scene["robot"]
camera = scene["zed_left"]
random.seed(args.seed)
torch.manual_seed(args.seed)
os.makedirs(args.out, exist_ok=True)
one = torch.tensor([0], device=dev)
banks = {k: torch.load(os.path.join(ROOT, "logs", f"weigh_after_{k}.pt"), map_location=dev) for k in ("place", "look", "ready", "return")}
lights = [p for p in get_current_stage().Traverse() if p.HasAPI(UsdLux.LightAPI)]
brightness = {p.GetPath(): UsdLux.LightAPI(p).GetIntensityAttr().Get() for p in lights}


def shift(pos, by=0.03):
    pos = pos.clone()
    pos[:, :2] += (2 * torch.rand(1, 2, device=dev) - 1) * by
    return pos


def put_beads(in_receiver):
    """So many beads into the beaker on the balance, the others into the other one."""
    local = torch.tensor(pour_mdp.bead_positions(), device=dev)
    pose = torch.zeros(1, BEADS, 7, device=dev)
    pose[..., 3] = 1.0
    for i in range(BEADS):
        name, k = ("receiver", i) if i < in_receiver else ("object", i - in_receiver)
        pose[0, i, :3] = scene[name].data.root_pos_w[0] + local[k]
    scene["beads"].write_object_link_pose_to_sim(pose)
    scene["beads"].write_object_com_velocity_to_sim(torch.zeros(1, BEADS, 6, device=dev))


def arrange():
    """Puts everything somewhere, returns the name of the moment."""
    moment = random.choice(["start", "start", "place", "look", "ready", "return", "return"])
    if moment == "start":
        spread = 0.03
        wide = {k: tuple((a - spread, b + spread) for a, b in v) for k, v in PLACES.items()}
        weigh_mdp.reset_table(env, one, {"receiver": wide["empty"], "object": wide["full"], "balance": wide["balance"]}, yaw=0.25, home=HOME, joint_noise=0.05)
    else:
        bank = banks[moment]
        i = random.randrange(len(bank["joints"]))
        names = {"object": "other", "receiver": "object", "balance": "balance"} if moment == "place" else {k: k for k in ("object", "receiver", "balance")}
        q = bank["joints"][i:i + 1].clone()
        arm = robot.find_joints("(shoulder|elbow|wrist).*")[0]
        q[:, arm] += (2 * torch.rand(1, len(arm), device=dev) - 1) * 0.05
        robot.write_joint_state_to_sim(q, torch.zeros_like(q))
        robot.set_joint_position_target(q)
        weigh_mdp._write(env, one, "object", shift(bank[names["object"]][i:i + 1, :3]))
        together = (2 * torch.rand(1, 2, device=dev) - 1) * 0.03  # balance and the beaker on it
        for name in ("balance", "receiver"):
            pose = bank[names[name]][i:i + 1].clone()
            pose[:, :2] += together
            if name == "receiver":
                pose[:, :2] += (2 * torch.rand(1, 2, device=dev) - 1) * 0.015
            weigh_mdp._write(env, one, name, pose[:, :3], quat=pose[:, 3:])
    scene.update(0.0)
    put_beads(random.randint(5, 15) if moment == "return" else 0)
    return moment


labels = []
with torch.inference_mode():
    while len(labels) < args.count:
        moment = arrange()
        for _ in range(12):
            robot.set_joint_position_target(robot.data.joint_pos_target)
            scene.write_data_to_sim()
            env.sim.step(render=False)
            scene.update(env.physics_dt)
        for p in lights:
            UsdLux.LightAPI(p).GetIntensityAttr().Set(brightness[p.GetPath()] * math.exp(random.uniform(-0.7, 0.5)))
        for _ in range(4):
            env.sim.render()
        camera.update(0.0, force_recompute=True)
        places = perception.true_places(env)
        label = {"file": f"{len(labels):05d}.jpg", "moment": moment, "K": camera.data.intrinsic_matrices[0].tolist()}
        for name, p in places.items():
            z = (scene[name].data.root_pos_w[0, 2] - scene.env_origins[0, 2]).item()
            low = z - (0.0 if name == "balance" else weigh_mdp.H / 2)
            if name == "balance" or (pour_mdp.axis_w(env, name)[0, 2] > 0.99 and min(abs(low), abs(low - balance.HEIGHT)) < 0.006):
                label[name] = {"x": p[0, 0].item(), "y": p[0, 1].item(), "yaw": p[0, 2].item(), "z": low}
        imageio.imwrite(os.path.join(args.out, label["file"]), camera.data.output["rgb"][0, ..., :3].cpu().numpy(), quality=92)
        labels.append(label)
        if len(labels) % 200 == 0:
            print("RESULT", len(labels), "pictures", flush=True)
            with open(os.path.join(args.out, "labels.json"), "w") as f:
                json.dump(labels, f)
with open(os.path.join(args.out, "labels.json"), "w") as f:
    json.dump(labels, f)
print("RESULT done", len(labels), flush=True)
sys.stdout.flush()
os._exit(0)
