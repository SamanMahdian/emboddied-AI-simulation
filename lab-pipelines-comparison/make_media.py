"""Record one episode per pipeline (front camera) as GIFs into media/.

    MUJOCO_GL=egl python make_media.py --detector oracle
"""
import argparse
import os

import imageio
import numpy as np

from lab_env import LabEnv
import pipeline_detector
import pipeline_learned

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "media")


def record(condition, name, detector, seed, out):
    env = LabEnv(condition)
    instruction = env.reset(np.random.default_rng(seed))
    if name == "overhead":
        imageio.imwrite(out, env.render_rgb())
        return
    env.frames = []
    if name == "learned":
        pipeline_learned.run_episode(env, instruction, pipeline_learned.load_policy())
    else:
        det = pipeline_detector.OwlDetector() if detector == "owlv2" else pipeline_detector.OracleDetector(env)
        pipeline_detector.run_episode(env, instruction, det)
    res = env.result()
    imageio.mimsave(out, env.frames[::2], fps=10, loop=0)
    print(out, instruction, res["success"], res["failure"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--detector", default="owlv2", choices=["owlv2", "oracle"])
    args = parser.parse_args()
    os.makedirs(MEDIA, exist_ok=True)
    record("distractors", "overhead", None, 10_003, os.path.join(MEDIA, "overhead_distractors.png"))
    record("distractors", "learned", None, 10_003, os.path.join(MEDIA, "learned_distractors.gif"))
    record("distractors", "detector", args.detector, 10_003, os.path.join(MEDIA, f"detector_{args.detector}_distractors.gif"))
    record("new_size", "learned", None, 10_003, os.path.join(MEDIA, "learned_new_size.gif"))
    record("new_size", "detector", args.detector, 10_003, os.path.join(MEDIA, f"detector_{args.detector}_new_size.gif"))
