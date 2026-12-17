"""Make a start policy for the pouring task from a finished side grasp policy.

    python scripts/transfer_to_pouring.py logs/rsl_rl/ur7e_beaker_side/<run>/model_2199.pt start_pour.pt

The two tasks have different observations, so train.py can't load the policy directly. The weights of everything
both tasks know (joints, gripper, TCP, beaker, last action) are copied, and the empty beaker takes the place of the target spot.
The new observations (tilt, lip, fill levels) start with weight 0. The policy then grasps, lifts
and carries from the start, and only has to learn the pouring.
"""
import argparse

import torch

parser = argparse.ArgumentParser()
parser.add_argument("side_policy")
parser.add_argument("out")
args = parser.parse_args()

# observation index, side grasp: 0-18 joints to beaker, 19-25 target pose, 26-32 last action
#                    pouring:    0-18 the same, 19-25 last action, 26-28 beaker axis, 29-31 receiver, 32-34 lip, 35-36 fill, 37-38 missing
OLD = list(range(19)) + list(range(26, 33)) + [19, 20, 21]
NEW = list(range(19)) + list(range(19, 26)) + [29, 30, 31]
SIZE = 39
WRIST_3 = 5         # joint and action index
WRIST_3_ACTION = 24  # in the pouring observations
# typical values of the observations that the side grasp doesn't have
MEAN = {26: 0.0, 27: 0.0, 28: 0.9, 32: 0.0, 33: 0.1, 34: 0.15, 35: 0.8, 36: 0.2, 37: 0.0, 38: 0.0}
STD = {26: 0.3, 27: 0.3, 28: 0.3, 32: 0.1, 33: 0.15, 34: 0.1, 35: 0.3, 36: 0.3, 37: 1.0, 38: 1.0}
BESIDE = 0.085  # m, the policy thinks its target spot is this far in front of the empty beaker, not inside it

ckpt = torch.load(args.side_policy, map_location="cpu", weights_only=False)
m = ckpt["model_state_dict"]
for net in ("actor", "critic"):
    old_w, norm = m[f"{net}.0.weight"], f"{net}_obs_normalizer."
    w = torch.zeros(old_w.shape[0], SIZE)
    w[:, NEW] = old_w[:, OLD]
    mean, std = torch.zeros(1, SIZE), torch.ones(1, SIZE)
    mean[:, NEW], std[:, NEW] = m[norm + "_mean"][:, OLD], m[norm + "_std"][:, OLD]
    for i in MEAN:
        mean[0, i], std[0, i] = MEAN[i], STD[i]
    mean[0, 30] -= BESIDE  # y of the empty beaker
    # wrist_3 does the pouring: its action counts double in the new task, and it moves much further
    mean[0, WRIST_3_ACTION] /= 2
    std[0, WRIST_3_ACTION] /= 2
    w[:, WRIST_3] *= 0.6 / std[0, WRIST_3]
    std[0, WRIST_3] = 0.6
    m[f"{net}.0.weight"] = w
    m[norm + "_mean"], m[norm + "_std"], m[norm + "_var"] = mean, std, std.square()
    m[norm + "count"] = torch.full_like(m[norm + "count"], 20_000_000)  # lower, so it can adapt to the new task
m["actor.6.weight"][WRIST_3] /= 2
m["actor.6.bias"][WRIST_3] /= 2
m["std"] = torch.tensor([0.3, 0.3, 0.3, 0.4, 0.4, 0.4, 0.1])
ckpt["optimizer_state_dict"], ckpt["iter"] = {}, 0
torch.save(ckpt, args.out)
print("saved", args.out)
