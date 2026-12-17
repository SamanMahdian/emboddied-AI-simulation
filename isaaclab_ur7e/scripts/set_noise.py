"""Change the exploration noise of one action in a checkpoint.

    python scripts/set_noise.py model_500.pt start.pt --action 5 --std 1.0

PPO changes an action only in small steps compared to its noise. With little noise on wrist_3 (action 5) the policy
took forever to learn the 90 deg turn for the pouring.
"""
import argparse

import torch

parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("out")
parser.add_argument("--action", type=int, required=True)
parser.add_argument("--std", type=float, required=True)
args = parser.parse_args()
ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
std = ckpt["model_state_dict"]["std"]
print("noise before:", [round(v, 2) for v in std.tolist()])
std[args.action] = args.std
torch.save(ckpt, args.out)
