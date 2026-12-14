"""Train one policy, evaluate it and save a GIF.

    python train_one.py --n-demos 50 --chunk 10 --out runs/chunk10_50demos.pt
"""
import argparse
import os

import imageio
import torch

from bc import LiftTask, evaluate, load_demos, train

parser = argparse.ArgumentParser()
parser.add_argument("--demos", default="../mujoco-demo-recording/data/scripted_200.npz")
parser.add_argument("--n-demos", type=int, default=50)
parser.add_argument("--chunk", type=int, default=10)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--episodes", type=int, default=50)
parser.add_argument("--out", default="runs/policy.pt")
parser.add_argument("--gif", default="media/bc_policy.gif")
args = parser.parse_args()

demos = load_demos(args.demos)[:args.n_demos]
policy = train(demos, chunk=args.chunk, seed=args.seed, verbose=True)
os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
torch.save({"state_dict": policy.state_dict(), "chunk": args.chunk}, args.out)

frames = [] if args.gif else None
task = LiftTask(render=bool(args.gif))
sr = evaluate(policy, episodes=args.episodes, task=task, frames=frames)
print(f"{args.n_demos} demos, chunk {args.chunk}: lift success {sr * 100:.0f} % ({args.episodes} episodes)")
if args.gif:
    os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
    imageio.mimsave(args.gif, frames, fps=4, loop=0)
    print(f"saved {args.gif}")
