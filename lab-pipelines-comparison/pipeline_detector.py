"""Pipeline 2: open-vocabulary detector + IK, one straight script.

The text instruction ("put the blue beaker ...") goes to OWLv2, an
open-vocabulary detector: it gets the camera image and the text "a photo of a
blue beaker" and returns boxes. The depth pixels inside the best box give the
beaker position, then a fixed IK sequence does the pick and place. No grasp
planning, no retries: whatever the detector says goes.

OWLv2 (google/owlv2-base-patch16-ensemble, ~600 MB) downloads on first use.
It runs on CPU too, just slower (a few seconds per image).

--detector oracle uses MuJoCo's segmentation image to make a perfect box.
That's only for testing the rest of the code, not a result.
"""
import re

import numpy as np

from lab_env import HOME_Q, PARK_Q
from perception import backproject, estimate_beaker

APPROACH_HEIGHT = 0.15


class OwlDetector:
    def __init__(self, model_id="google/owlv2-base-patch16-ensemble", device=None):
        import torch
        from transformers import Owlv2ForObjectDetection, Owlv2Processor
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.processor = Owlv2Processor.from_pretrained(model_id)
        self.model = Owlv2ForObjectDetection.from_pretrained(model_id).to(self.device).eval()

    def detect(self, rgb, text, threshold=0.1):
        """Returns (x0, y0, x1, y1, score) of the best box for the text, or None."""
        h, w = rgb.shape[:2]
        inputs = self.processor(text=[[text]], images=rgb, return_tensors="pt").to(self.device)
        with self.torch.no_grad():
            outputs = self.model(**inputs)
        # OWLv2 pads the image to a square, so the boxes are relative to max(h, w)
        size = max(h, w)
        res = self.processor.post_process_object_detection(
            outputs, threshold=threshold, target_sizes=self.torch.tensor([[size, size]]))[0]
        if len(res["scores"]) == 0:
            return None
        i = int(res["scores"].argmax())
        x0, y0, x1, y1 = res["boxes"][i].tolist()
        return (max(0, x0), max(0, y0), min(w, x1), min(h, y1), float(res["scores"][i]))


class OracleDetector:
    """Perfect boxes from the simulator. Only to test the pipeline code."""

    def __init__(self, env):
        self.env = env

    def detect(self, rgb, text, threshold=None):
        import mujoco
        color = re.search(r"a photo of a (\w+) beaker", text).group(1)
        r = self.env._renderer(*rgb.shape[:2])
        r.enable_segmentation_rendering()
        r.update_scene(self.env.data, camera="overhead")
        seg = r.render()[..., 0]
        r.disable_segmentation_rendering()
        gid = mujoco.mj_name2id(self.env.model, mujoco.mjtObj.mjOBJ_GEOM, f"beaker_{color}")
        ys, xs = np.nonzero(seg == gid)
        if len(xs) == 0:
            return None
        return (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1, 1.0)


def box_mask(shape, box, shrink=0.2):
    """Pixels in the inner part of the box (the edges often catch the table or a neighbor)."""
    x0, y0, x1, y1 = box[:4]
    dx, dy = (x1 - x0) * shrink / 2, (y1 - y0) * shrink / 2
    mask = np.zeros(shape[:2], bool)
    mask[int(y0 + dy):int(np.ceil(y1 - dy)), int(x0 + dx):int(np.ceil(x1 - dx))] = True
    return mask


def run_episode(env, instruction, detector):
    log = []
    color = re.search(r"the (\w+) beaker", instruction).group(1)

    rgb, depth = env.render_rgb(), env.render_depth()
    box = detector.detect(rgb, f"a photo of a {color} beaker")
    if box is None:
        log.append("detect: nothing found")
        return {"log": log, "box": None}
    log.append(f"detect: box {[round(v) for v in box[:4]]} score {box[4]:.2f}")
    K, pos, rot = env.camera_intrinsics_extrinsics()
    obj = estimate_beaker(backproject(depth, K, pos, rot), box_mask(rgb.shape, box))
    if obj is None:
        log.append("3D: no points in box")
        return {"log": log, "box": box}

    p = np.append(obj["xy"], obj["top_z"] / 2)
    goal = np.append(env.goal[:2], p[2] + 0.003)
    up = np.array([0, 0, APPROACH_HEIGHT])
    env.move_joints(HOME_Q, 1.5)
    ok = env.move_to(p + up, 0.0, 1.5) and env.move_to(p, 0.0, 1.0)
    env.gripper(close=True)
    ok = ok and env.move_to(p + up, 0.0, 1.0) and env.move_to(goal + up, 0.0, 1.5) and env.move_to(goal, 0.0, 1.0)
    env.gripper(close=False)
    env.move_to(goal + up, 0.0, 1.0)
    env.move_joints(HOME_Q, 1.0)
    env.move_joints(PARK_Q, 1.5)
    log.append("motion: ok" if ok else "motion: IK failed")
    return {"log": log, "box": box}


if __name__ == "__main__":
    import argparse
    from lab_env import CONDITIONS, LabEnv

    parser = argparse.ArgumentParser()
    parser.add_argument("--condition", default="distractors", choices=CONDITIONS)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--detector", default="owlv2", choices=["owlv2", "oracle"])
    args = parser.parse_args()
    env = LabEnv(args.condition)
    det = OwlDetector() if args.detector == "owlv2" else OracleDetector(env)
    rng = np.random.default_rng(0)
    for ep in range(args.episodes):
        instruction = env.reset(rng)
        info = run_episode(env, instruction, det)
        print(ep, env.result(), " | ".join(info["log"]))
