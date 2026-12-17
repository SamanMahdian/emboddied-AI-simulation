"""Record a policy with all cameras of the cart scene (two outside views, wrist camera, ZED).

    python scripts/record_views.py --checkpoint logs/rsl_rl/ur7e_beaker_obstacle/<run>/model_2499.pt --out videos --headless

Writes one mp4 per camera and all.mp4 with the four views together.
Without --checkpoint the robot stays in its start pose, to check the cameras (add --steps 20).
"""
import argparse
import os
import sys

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--task", default="UR7e-Beaker-Obstacle-Play-v0")
parser.add_argument("--checkpoint", default=None)
parser.add_argument("--out", default="videos")
parser.add_argument("--steps", type=int, default=600, help="policy steps")
parser.add_argument("--seed", type=int, default=1)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
app = AppLauncher(args).app

import cv2  # noqa: E402
import gymnasium as gym  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg  # noqa: E402
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaaclab_tasks.utils import load_cfg_from_registry  # noqa: E402

import ur7e_tasks  # noqa: E402, F401
from ur7e_tasks import mdp  # noqa: E402

VIEWS = {"view_front": "Front view", "view_side": "Side view", "orbbec": "Wrist camera (Gemini 335L)", "zed_left": "ZED 2i, left lens"}

env_cfg = load_cfg_from_registry(args.task, "env_cfg_entry_point")
agent_cfg = load_cfg_from_registry(args.task, "rsl_rl_cfg_entry_point")
env_cfg.seed = args.seed
env_cfg.curriculum = None
env = gym.make(args.task, cfg=env_cfg)
base = env.unwrapped
for name in [*VIEWS, "view_cart"]:
    # Isaac Lab 2.3.2 needs a newer Warp here than the one in Isaac Sim 5.0, so read the camera poses from USD
    base.scene[name]._view._use_fabric = False
env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
policy = None
if args.checkpoint:
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=agent_cfg.device)
    runner.load(args.checkpoint)
    policy = runner.get_inference_policy(device=base.device)

os.makedirs(args.out, exist_ok=True)
fps = 25
every = round(1 / (fps * base.step_dt))  # policy steps per video frame
writers = {n: imageio.get_writer(f"{args.out}/{n}.mp4", fps=fps, quality=8, macro_block_size=8) for n in [*VIEWS, "all"]}


def tile(img, text):
    """1280x720 tile, the wrist camera (16:10) gets black bars."""
    s = min(1280 / img.shape[1], 720 / img.shape[0])
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    out = np.zeros((720, 1280, 3), np.uint8)
    y, x = (720 - img.shape[0]) // 2, (1280 - img.shape[1]) // 2
    out[y:y + img.shape[0], x:x + img.shape[1]] = img
    cv2.rectangle(out, (0, 0), (30 + 17 * len(text), 50), (25, 25, 25), -1)
    cv2.putText(out, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    return out


# green disc on the target spot
if base.cfg.commands is not None:
    spot = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/Visuals/spot", markers={"spot": sim_utils.CylinderCfg(
    radius=0.045, height=0.002, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.05, 0.6, 0.15)))}))

HAS_SPOT = base.cfg.commands is not None  # pouring has no target spot
obs = env.get_observations()
with torch.no_grad():
    for step in range(args.steps):
        if HAS_SPOT:
            pos = mdp.command_pos_w(base, "object_pose").clone()
            pos[:, 2] = 0.001
            spot.visualize(translations=pos)
        actions = policy(obs) if policy else torch.zeros(1, base.action_manager.total_action_dim, device=base.device)
        if policy is None:
            actions[:, -1] = 1.0  # gripper open
        obs, _, dones, _ = env.step(actions)
        if step < 5 or step % every:  # the first frames are still dark
            continue
        tiles = []
        for name, text in VIEWS.items():
            img = base.scene[name].data.output["rgb"][0, ..., :3].cpu().numpy()
            writers[name].append_data(img)
            tiles.append(tile(img, text))
        grid = np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])])
        writers["all"].append_data(cv2.resize(grid, (1920, 1080), interpolation=cv2.INTER_AREA))

for w in writers.values():
    w.close()
base.scene.update(0.0)
for name in [*VIEWS, "view_cart"]:
    imageio.imwrite(f"{args.out}/{name}.png", base.scene[name].data.output["rgb"][0, ..., :3].cpu().numpy())
if HAS_SPOT:
    error = torch.norm((mdp.command_pos_w(base, "object_pose") - base.scene["object"].data.root_pos_w)[0, :2]).item() * 1000
    print(f"beaker is {error:.0f} mm from the spot")
depth = base.scene["orbbec"].data.output["distance_to_image_plane"][0, ..., 0].cpu().numpy()
print(f"saved to {args.out}, wrist camera sees depth {np.nanmin(depth):.2f} to {np.nanmax(depth[np.isfinite(depth)]):.2f} m")
# app.close() hangs here with the DirectX 12 renderer, so exit directly
sys.stdout.flush()
os._exit(0)
