"""Make a small policy file for publishing, and an ONNX version that runs without Isaac Lab (e.g. on a Jetson).

    python scripts/export_policy.py logs/rsl_rl/<task>/<run>/model_999.pt policies/ur7e_reach

Writes ur7e_reach.pt (for evaluate.py and train.py --init_from, without the optimizer history) and ur7e_reach.onnx.
The ONNX model takes the observations as they come from the environment, the normalization is included. The output
are the raw actions, see policies/README.md.
"""
import argparse

import numpy as np
import onnx
import torch
from onnx.reference import ReferenceEvaluator
from torch import nn


class Policy(nn.Module):
    def __init__(self, weights):
        super().__init__()
        layers = []
        for key in sorted((k for k in weights if k.startswith("actor.") and k.endswith("weight")), key=lambda k: int(k.split(".")[1])):
            w = weights[key]
            layer = nn.Linear(w.shape[1], w.shape[0])
            layer.weight.data, layer.bias.data = w, weights[key.replace("weight", "bias")]
            layers += [layer, nn.ELU()]
        self.net = nn.Sequential(*layers[:-1])
        n = self.net[0].in_features
        # same as rsl_rl's EmpiricalNormalization (eps = 0.01)
        self.register_buffer("mean", weights.get("actor_obs_normalizer._mean", torch.zeros(1, n)))
        self.register_buffer("scale", 1.0 / (weights["actor_obs_normalizer._std"] + 0.01) if "actor_obs_normalizer._std" in weights else torch.ones(1, n))

    def forward(self, obs):
        return self.net((obs - self.mean) * self.scale)


parser = argparse.ArgumentParser()
parser.add_argument("checkpoint")
parser.add_argument("out", help="without file ending")
args = parser.parse_args()

ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
weights = ckpt["model_state_dict"]
groups = ckpt["optimizer_state_dict"].get("param_groups", [])  # empty after DAgger
torch.save({"model_state_dict": weights, "optimizer_state_dict": {"state": {}, "param_groups": groups}, "iter": ckpt["iter"], "infos": None}, args.out + ".pt")

policy = Policy(weights).eval()
obs = torch.randn(1, policy.net[0].in_features)
torch.onnx.export(policy, (obs,), args.out + ".onnx", input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False)
test = np.random.randn(1, obs.shape[1]).astype(np.float32)
difference = np.abs(ReferenceEvaluator(onnx.load(args.out + ".onnx")).run(None, {"obs": test})[0] - policy(torch.from_numpy(test)).detach().numpy()).max()
print(f"{args.out}: {obs.shape[1]} observations, {policy.net[-1].out_features} actions, largest ONNX difference {difference:.1e}")
