"""Start policies for the weighing skills, from the finished side grasp and pouring policies.

    python scripts/transfer_to_weighing.py place  policies/ur7e_side_grasp.pt logs/start_weigh_place.pt
    python scripts/transfer_to_weighing.py return policies/ur7e_side_grasp.pt logs/start_weigh_return.pt
    python scripts/transfer_to_weighing.py pour   policies/ur7e_pouring.pt    logs/start_weigh_pour.pt

"return" gets a new, untrained network of the same size. The old policy only knows carrying from left to right, here it is right to left,
and it opened the gripper at the start. The new network only gets one hint: the gripper action starts on the closed side.

For the others the observations are the same, but the target is 39 mm higher on the balance. And the action of wrist_3 counts double for
the side grasp policy (that joint does the pouring, and all skills use the same actions).

For "place" the beaker stands 22 deg further to the right than in the side grasp project. The arm can do exactly the same
movement with the first joint turned by 22 deg, so this is built into the first and the last layer of the network.
"""
import argparse
import math

import torch

parser = argparse.ArgumentParser()
parser.add_argument("skill", choices=["place", "return", "pour"])
parser.add_argument("old_policy")
parser.add_argument("out")
parser.add_argument("--target", type=float, default=0.0, help="place: 0 = the plate looks like the old target spot, 1 = its real position")
args = parser.parse_args()

WRIST_3, WRIST_3_ACTION = 5, 31  # action, observation of the last action (side grasp)
TARGET_Z = 31 if args.skill == "pour" else 21  # observation
PLATE = 0.039

TURN = math.radians(22) if args.skill == "place" else 0.0
PAN_SCALE = 0.5  # rad per action
PAIRS = ((13, 14), (16, 17), (19, 20))  # x and y of TCP, beaker, target
NEW_TARGET = (0.63, -0.21)  # usual place of the weighing plate

ckpt = torch.load(args.old_policy, map_location="cpu", weights_only=False)
m = ckpt["model_state_dict"]

if args.skill == "return":
    torch.manual_seed(0)
    for k, v in m.items():
        if k.endswith("weight"):
            torch.nn.init.orthogonal_(v, 0.01 if k == "actor.6.weight" else 1.0)
        elif k.endswith("bias"):
            v.zero_()
        elif "normalizer" in k:
            v.fill_(0.0 if k.endswith(("_mean", "count")) else 1.0)
    m["actor.6.bias"][-1] = -0.4
    m["std"][:] = 0.5
    m["std"][-1] = 0.15
    ckpt["optimizer_state_dict"], ckpt["iter"] = {}, 0
    torch.save(ckpt, args.out)
    print("saved a new network", args.out)
    raise SystemExit
for net in ("actor", "critic"):
    norm = f"{net}_obs_normalizer."
    m[norm + "_mean"][0, TARGET_Z] += PLATE
    if args.skill != "pour":
        m[norm + "_mean"][0, WRIST_3_ACTION] /= 2
        m[norm + "_std"][0, WRIST_3_ACTION] /= 2
        m[norm + "_var"][0, WRIST_3_ACTION] /= 4
    if TURN:
        mean, std, w = m[norm + "_mean"], m[norm + "_std"], m[f"{net}.0.weight"]
        mean[0, 0] -= TURN                    # joint angle of the first joint
        mean[0, 26] -= TURN / PAN_SCALE       # its last action
        c, t = math.cos(TURN), math.sin(TURN)
        rot = torch.tensor([[c, -t], [t, c]])  # new to old position
        for pair in PAIRS:
            i = list(pair)
            raw = (w[:, i] / (std[0, i] + 0.01)) @ rot
            old = rot.T @ mean[0, i]
            mean[0, i] = old + (1 - args.target) * (torch.tensor(NEW_TARGET) - old) if pair == PAIRS[-1] else old
            std[0, i] = std[0, i].mean()
            w[:, i] = raw * (std[0, i] + 0.01)
        m[norm + "_var"] = std.square()
    m[norm + "count"] = torch.full_like(m[norm + "count"], 20_000_000)
if args.skill != "pour":
    m["actor.6.weight"][WRIST_3] /= 2
    m["actor.6.bias"][WRIST_3] /= 2
if TURN:
    m["actor.6.bias"][0] -= TURN / PAN_SCALE
print("exploration before:", [round(v, 3) for v in m["std"].tolist()])
# less exploration than at the end of the old training, so it doesn't forget the grasp. The gripper keeps its small value:
# its action sits close to the switching point, and with 0.25 the gripper dropped the beaker all the time
if args.skill != "pour":
    m["std"][WRIST_3] /= 2
m["std"] = m["std"].clamp(max=0.25)
ckpt["optimizer_state_dict"], ckpt["iter"] = {}, 0
torch.save(ckpt, args.out)
print("saved", args.out)
