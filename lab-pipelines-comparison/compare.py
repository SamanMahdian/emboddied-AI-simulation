"""Run both pipelines on the same episodes and write results/results.csv.

    python compare.py --episodes 100                       # learned + OWLv2 detector
    python compare.py --episodes 100 --detector oracle     # detector pipeline with perfect boxes

Every pipeline sees the same beaker/target positions (same seed per episode).
Rows are appended per episode, so a crashed run can be continued with --resume.
"""
import argparse
import csv
import os
import time

import numpy as np

from lab_env import CONDITIONS, LabEnv
import pipeline_detector
import pipeline_learned

HERE = os.path.dirname(os.path.abspath(__file__))
FIELDS = ["pipeline", "condition", "episode", "success", "place_err_mm", "failure",
          "sim_time_s", "wall_time_s", "distractor_moved_mm", "log"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    parser.add_argument("--pipelines", nargs="+", default=["learned", "detector"])
    parser.add_argument("--detector", default="owlv2", choices=["owlv2", "oracle"])
    parser.add_argument("--out", default=os.path.join(HERE, "results", "results.csv"))
    parser.add_argument("--model", default=os.path.join(HERE, "models", "bc_policy.pt"))
    parser.add_argument("--label", default="learned", help="name for the learned pipeline in the csv")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    done = set()
    if args.resume and os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r["pipeline"], r["condition"], int(r["episode"])) for r in csv.DictReader(f)}
    new_file = not os.path.exists(args.out) or not args.resume
    f = open(args.out, "w" if new_file else "a", newline="")
    writer = csv.DictWriter(f, FIELDS)
    if new_file:
        writer.writeheader()

    policy = pipeline_learned.load_policy(args.model) if "learned" in args.pipelines else None
    owl = pipeline_detector.OwlDetector() if "detector" in args.pipelines and args.detector == "owlv2" else None

    for condition in args.conditions:
        env = LabEnv(condition)
        for name in args.pipelines:
            label = args.label if name == "learned" else f"detector_{args.detector}"
            det = owl if owl is not None else pipeline_detector.OracleDetector(env)
            wins = 0
            for ep in range(args.episodes):
                if (label, condition, ep) in done:
                    continue
                instruction = env.reset(np.random.default_rng(10_000 + ep))
                t0 = time.time()
                if name == "learned":
                    info = pipeline_learned.run_episode(env, instruction, policy)
                else:
                    info = pipeline_detector.run_episode(env, instruction, det)
                res = env.result()
                wins += res["success"]
                writer.writerow({"pipeline": label, "condition": condition, "episode": ep,
                                 "success": int(res["success"]), "place_err_mm": round(res["place_err_mm"], 2),
                                 "failure": res["failure"], "sim_time_s": round(res["sim_time_s"], 2),
                                 "wall_time_s": round(time.time() - t0, 2),
                                 "distractor_moved_mm": round(res["distractor_moved_mm"], 2),
                                 "log": " | ".join(info["log"])})
                f.flush()
            print(f"{condition:12s} {label:16s} {wins}/{args.episodes}")
    f.close()


if __name__ == "__main__":
    main()
