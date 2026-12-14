"""Behavior cloning for the beaker lift, two small variants:

  mlp    obs -> next action
  chunk  obs -> next K actions (action chunking, the main idea behind ACT),
         executed with temporal ensembling

Both are plain MLPs so they train on a CPU in a few minutes.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn

sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "mujoco-demo-recording"))
from lift_task import MAX_STEPS, LiftTask, load_demos  # noqa: E402

OBS_DIM, ACT_DIM = 16, 7


class Policy(nn.Module):
    def __init__(self, chunk=1, hidden=256):
        super().__init__()
        self.chunk = chunk
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, ACT_DIM * chunk),
        )
        # normalization, filled from the data
        self.register_buffer("obs_mean", torch.zeros(OBS_DIM))
        self.register_buffer("obs_std", torch.ones(OBS_DIM))
        self.register_buffer("act_mean", torch.zeros(ACT_DIM))
        self.register_buffer("act_std", torch.ones(ACT_DIM))

    def forward(self, obs):
        x = (obs - self.obs_mean) / self.obs_std
        return self.net(x).view(-1, self.chunk, ACT_DIM)

    def act(self, obs):
        with torch.no_grad():
            a = self(torch.as_tensor(obs[None], dtype=torch.float32))[0]
        return (a * self.act_std + self.act_mean).numpy()  # (chunk, 7)


def make_dataset(demos, chunk):
    X, Y = [], []
    for d in demos:
        T = len(d["obs"])
        acts = np.concatenate([d["act"], np.repeat(d["act"][-1:], chunk, axis=0)])  # pad the end
        for t in range(T):
            X.append(d["obs"][t])
            Y.append(acts[t:t + chunk])
    return np.array(X, dtype=np.float32), np.array(Y, dtype=np.float32)


def train(demos, chunk=1, steps=4000, seed=0, verbose=False):
    """Same number of gradient steps for every dataset size, so small sets aren't undertrained."""
    torch.manual_seed(seed)
    X, Y = make_dataset(demos, chunk)
    policy = Policy(chunk)
    policy.obs_mean[:] = torch.tensor(X.mean(0))
    policy.obs_std[:] = torch.tensor(X.std(0) + 1e-6)
    flat = Y.reshape(-1, ACT_DIM)
    policy.act_mean[:] = torch.tensor(flat.mean(0))
    policy.act_std[:] = torch.tensor(flat.std(0) + 1e-6)

    X = torch.tensor(X)
    Y = (torch.tensor(Y) - policy.act_mean) / policy.act_std
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for step in range(steps):
        idx = torch.randint(0, len(X), (256,))
        loss = ((policy(X[idx]) - Y[idx]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if verbose and step % 500 == 0:
            print(f"step {step}  loss {loss.item():.4f}")
    return policy


def evaluate(policy, episodes=50, seed=1000, task=None, frames=None):
    """Success rate on new beaker positions (seed differs from the demo seed)."""
    task = task or LiftTask()
    rng = np.random.default_rng(seed)
    success = 0
    for ep in range(episodes):
        obs = task.reset(rng)
        # temporal ensembling: average all chunk predictions for the current step
        pending = [[] for _ in range(MAX_STEPS + policy.chunk)]
        for t in range(MAX_STEPS):
            chunk = policy.act(obs)
            for k in range(policy.chunk):
                pending[t + k].append(chunk[k])
            w = np.exp(-0.1 * np.arange(len(pending[t])))  # oldest prediction weighs most
            action = np.average(pending[t], axis=0, weights=w)
            obs = task.step(action)
            if frames is not None and ep < 2 and t % 6 == 0:
                frames.append(task.render())
        success += task.lifted()
    return success / episodes
