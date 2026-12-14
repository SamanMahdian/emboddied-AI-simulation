"""Pipeline 1: learned policy (behavior cloning with action chunks).

Color segmentation + depth give the beaker position (perception.py), then a
neural network does the whole pick and place: every 50 ms it gets the robot
state, the beaker estimate and the target spot, and outputs the next 10 TCP
positions (absolute, robot base frame) + gripper commands. IK turns the TCP
position into joint targets. It is trained on demos from a scripted expert,
collected ONLY in the nominal condition (one blue 70 mm beaker), the same way
the detector pipeline was only developed there.

    python pipeline_learned.py make-demos --n 200
    python pipeline_learned.py train
    python pipeline_learned.py run --condition distractors
"""
import argparse
import os

import numpy as np
import torch
import torch.nn as nn

from lab_env import HOME_Q, PARK_Q, LabEnv, ik
from perception import backproject, color_mask, estimate_beaker

HERE = os.path.dirname(os.path.abspath(__file__))
DT = 0.05
MAX_STEPS = 260
CHUNK = 10
OBS_DIM, ACT_DIM = 20, 4


def perceive(env, color):
    rgb, depth = env.render_rgb(), env.render_depth()
    K, pos, rot = env.camera_intrinsics_extrinsics()
    return estimate_beaker(backproject(depth, K, pos, rot), color_mask(rgb, color))


def observation(env, obj):
    tcp = env.tcp_pos()
    o = np.array([*obj["xy"], obj["top_z"]])
    g = env.goal[:2]
    return np.concatenate([env.data.qpos[:6], [env.gripper_opening()], tcp, o, g, o - tcp, g - tcp[:2]]).astype(np.float32)


def apply_action(env, action):
    """action = TCP target [m] (x, y, z) + gripper (0 open, 1 closed)."""
    env.tcp_cmd = env.tcp_cmd + np.clip(action[:3] - env.tcp_cmd, -0.03, 0.03)
    env.data.ctrl[:6] = ik.solve(env.model, env.data.ctrl[:6], env.tcp_cmd, env.tool_rotation(0.0), iters=30)
    env.data.ctrl[6] = 0.7 if action[3] > 0.5 else 0.0
    env.step(DT)


def start_tcp_control(env):
    env.move_joints(HOME_Q, 1.5)
    env.tcp_cmd = env.tcp_pos()


# ---------------- scripted expert for the demos ----------------

def expert_episode(env, rng):
    env.reset(rng)
    obj = perceive(env, env.target_color)
    start_tcp_control(env)
    p = np.append(obj["xy"], obj["top_z"] / 2)
    goal = np.append(env.goal[:2], p[2] + 0.003)
    up = np.array([0, 0, 0.15])
    speed = rng.uniform(0.2, 0.35)
    # (TCP target, gripper, extra steps to wait at the target)
    waypoints = [(p + up, 0, 0), (p, 0, 2), (p, 1, 12), (p + up, 1, 0), (goal + up, 1, 0),
                 (goal, 1, 2), (goal, 0, 12), (goal + up, 0, 400)]
    tcp = env.tcp_cmd.copy()
    obs_l, act_l = [], []
    wp, wait = 0, 0
    for _ in range(MAX_STEPS):
        target, grip, hold = waypoints[wp]
        delta = target - tcp
        dist = np.linalg.norm(delta)
        step = speed * DT
        new_tcp = target.copy() if dist < step else tcp + delta / dist * step
        tcp = new_tcp
        if dist < 1e-3:
            wait += 1
            if wait > hold and wp < len(waypoints) - 1:
                wp, wait = wp + 1, 0
        action = np.append(tcp + rng.normal(0, 0.0005, 3), grip).astype(np.float32)
        obs_l.append(observation(env, obj))
        act_l.append(action)
        apply_action(env, action)
    return np.array(obs_l), np.array(act_l), env.result()["success"]


# ---------------- policy ----------------

class Policy(nn.Module):
    def __init__(self, hidden=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(OBS_DIM, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, ACT_DIM * CHUNK))
        for name, dim in [("obs_mean", OBS_DIM), ("obs_std", OBS_DIM), ("act_mean", ACT_DIM), ("act_std", ACT_DIM)]:
            self.register_buffer(name, torch.zeros(dim) if "mean" in name else torch.ones(dim))

    def forward(self, obs):
        return self.net((obs - self.obs_mean) / self.obs_std).view(-1, CHUNK, ACT_DIM)

    def act(self, obs):
        with torch.no_grad():
            a = self(torch.as_tensor(obs[None]))[0]
        return (a * self.act_std + self.act_mean).numpy()


def train(demo_file, out, steps=20000, seed=0, std_floor=0.0):
    torch.manual_seed(seed)
    f = np.load(demo_file)
    X, Y = [], []
    start = 0
    for n in f["lengths"]:
        obs, act = f["obs"][start:start + n], f["act"][start:start + n]
        act = np.concatenate([act, np.repeat(act[-1:], CHUNK, 0)])
        for t in range(n):
            X.append(obs[t])
            Y.append(act[t:t + CHUNK])
        start += n
    X, Y = torch.tensor(np.array(X)), torch.tensor(np.array(Y))
    policy = Policy()
    # std_floor > 0 keeps features that never change in the demos (like the
    # beaker height) from blowing up when they do change at test time
    policy.obs_mean[:], policy.obs_std[:] = X.mean(0), X.std(0).clamp(min=std_floor) + 1e-6
    flat = Y.reshape(-1, ACT_DIM)
    policy.act_mean[:], policy.act_std[:] = flat.mean(0), flat.std(0) + 1e-6
    Yn = (Y - policy.act_mean) / policy.act_std
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        idx = torch.randint(0, len(X), (256,))
        loss = ((policy(X[idx]) - Yn[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 1000 == 0:
            print(f"step {step}  loss {loss.item():.4f}")
    torch.save(policy.state_dict(), out)
    print(f"saved {out}")


def load_policy(path=os.path.join(HERE, "models", "bc_policy.pt")):
    policy = Policy()
    policy.load_state_dict(torch.load(path))
    return policy


def run_episode(env, instruction, policy):
    color = instruction.split("the ")[1].split(" beaker")[0]
    obj = perceive(env, color)
    if obj is None:
        return {"log": ["perceive: not found"]}
    start_tcp_control(env)
    pending = [[] for _ in range(MAX_STEPS + CHUNK)]
    for t in range(MAX_STEPS):
        chunk = policy.act(observation(env, obj))
        for k in range(CHUNK):
            pending[t + k].append(chunk[k])
        # temporal ensembling for the position; the gripper uses the newest
        # prediction (averaging a 0/1 signal made it open too early)
        w = np.exp(-0.1 * np.arange(len(pending[t])))
        action = np.average(pending[t], axis=0, weights=w)
        action[3] = chunk[0][3]
        apply_action(env, action)
    env.move_joints(HOME_Q, 1.0)
    env.move_joints(PARK_Q, 1.5)
    return {"log": ["policy: done"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("cmd", choices=["make-demos", "train", "run"])
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--condition", default="nominal")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--demos", default=os.path.join(HERE, "data", "demos_nominal.npz"))
    parser.add_argument("--std-floor", type=float, default=0.0)
    parser.add_argument("--model", default=os.path.join(HERE, "models", "bc_policy.pt"))
    args = parser.parse_args()

    if args.cmd == "make-demos":
        env, rng = LabEnv("nominal"), np.random.default_rng(0)
        obs, act, lengths, tries = [], [], [], 0
        while len(lengths) < args.n:
            o, a, ok = expert_episode(env, rng)
            tries += 1
            if ok:
                obs.append(o)
                act.append(a)
                lengths.append(len(o))
        os.makedirs(os.path.dirname(args.demos), exist_ok=True)
        np.savez_compressed(args.demos, obs=np.concatenate(obs), act=np.concatenate(act), lengths=lengths)
        print(f"saved {len(lengths)} demos (expert succeeded {len(lengths)}/{tries})")
    elif args.cmd == "train":
        os.makedirs(os.path.dirname(args.model), exist_ok=True)
        train(args.demos, args.model, std_floor=args.std_floor)
    else:
        env, rng, policy = LabEnv(args.condition), np.random.default_rng(1000), load_policy(args.model)
        for ep in range(args.episodes):
            instruction = env.reset(rng)
            run_episode(env, instruction, policy)
            print(ep, env.result())
