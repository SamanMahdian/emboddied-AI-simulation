"""Scripted pick and place of the beaker with IK, no learning.

This is the baseline I compare the RL policies against. For every episode the
beaker and the target spot get a random position on the table, then a fixed
sequence runs: above -> down -> close -> lift -> move -> down -> open -> up.

    python scripted_pick.py --episodes 100
    python scripted_pick.py --episodes 3 --gif media/scripted.gif
    python scripted_pick.py --noise-mm 10   # beaker position known only to +-10 mm

--noise-mm adds a random error to the beaker position the script "sees",
like a camera-based pose estimate would have.
"""
import argparse
import os
import sys

import imageio
import mujoco
import numpy as np

SCENE_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ur7e-mujoco-scene")
sys.path.append(SCENE_DIR)
import ik  # noqa: E402  (from ur7e-mujoco-scene)

BEAKER_LOW, BEAKER_HIGH = np.array([0.35, -0.05]), np.array([0.60, 0.30])
TARGET_LOW, TARGET_HIGH = np.array([0.35, -0.30]), np.array([0.60, -0.10])
LIFT_OK = 0.10       # beaker must go at least 10 cm up
PLACE_OK = 0.02      # and end up within 2 cm of the target


class Runner:
    def __init__(self, record=False, noise_mm=0.0):
        self.noise = noise_mm / 1000
        self.model = mujoco.MjModel.from_xml_path(os.path.join(SCENE_DIR, "models", "scene.xml"))
        self.data = mujoco.MjData(self.model)
        self.record = record
        self.renderer = mujoco.Renderer(self.model, 360, 480) if record else None
        self.frames = []
        self.tcp = self.model.site(ik.TCP).id
        self.beaker_qpos = self.model.joint("beaker").qposadr[0]

    def reset(self, rng):
        m, d = self.model, self.data
        mujoco.mj_resetDataKeyframe(m, d, 0)
        xy = rng.uniform(BEAKER_LOW, BEAKER_HIGH)
        d.qpos[self.beaker_qpos:self.beaker_qpos + 3] = [xy[0], xy[1], 0.0475]
        target = np.append(rng.uniform(TARGET_LOW, TARGET_HIGH), 0.001)
        m.site_pos[m.site("target").id] = target
        mujoco.mj_forward(m, d)
        self.down = d.site_xmat[self.tcp].reshape(3, 3).copy()
        return d.body("beaker").xpos.copy(), target

    def move_to(self, pos, gripper, seconds=1.0):
        m, d = self.model, self.data
        q_start = d.ctrl[:6].copy()
        q_goal = ik.solve(m, d.qpos[:6], pos, self.down)
        n = int(seconds / m.opt.timestep)
        for i in range(n):
            s = min(1.0, i / (0.7 * n))
            s = 3 * s**2 - 2 * s**3
            d.ctrl[:6] = q_start + s * (q_goal - q_start)
            d.ctrl[6] = gripper
            mujoco.mj_step(m, d)
            if self.record and i % 33 == 0:
                self.renderer.update_scene(d, camera="front")
                self.frames.append(self.renderer.render())

    def run_episode(self, rng):
        beaker, target = self.reset(rng)
        z0 = beaker[2]
        # what the script thinks the beaker position is (error only in x/y)
        beaker = beaker + np.append(rng.uniform(-self.noise, self.noise, size=2), 0.0)
        up = np.array([0, 0, 0.15])
        place = np.array([target[0], target[1], z0 + 0.002])

        self.move_to(beaker + up, 0.0)
        self.move_to(beaker, 0.0)
        self.move_to(beaker, 0.7, 0.8)
        self.move_to(beaker + up, 0.7)
        lifted = self.data.body("beaker").xpos[2] - z0
        self.move_to(place + up, 0.7)
        self.move_to(place, 0.7)
        self.move_to(place, 0.0, 0.8)
        self.move_to(place + up, 0.0)

        final = self.data.body("beaker").xpos
        place_err = np.linalg.norm(final[:2] - target[:2])
        upright = self.data.body("beaker").xmat.reshape(3, 3)[2, 2] > 0.95
        return {
            "lifted": lifted > LIFT_OK,
            "placed": lifted > LIFT_OK and place_err < PLACE_OK and upright,
            "place_err_mm": place_err * 1000,
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gif", default=None)
    parser.add_argument("--noise-mm", type=float, default=0.0)
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)
    runner = Runner(record=args.gif is not None, noise_mm=args.noise_mm)
    results = []
    for ep in range(args.episodes):
        r = runner.run_episode(rng)
        results.append(r)
        if not args.quiet:
            print(f"ep {ep:3d}  lifted={r['lifted']!s:5}  placed={r['placed']!s:5}  error={r['place_err_mm']:.1f} mm")

    lifted = np.mean([r["lifted"] for r in results]) * 100
    placed = np.mean([r["placed"] for r in results]) * 100
    errs = np.array([r["place_err_mm"] for r in results if r["lifted"]])
    print(f"\n{args.episodes} episodes, seed {args.seed}, position noise +-{args.noise_mm:.0f} mm")
    print(f"lift success:  {lifted:.0f} %")
    print(f"place success: {placed:.0f} % (within {PLACE_OK * 1000:.0f} mm and upright)")
    if len(errs):
        print(f"place error:   median {np.median(errs):.1f} mm, max {errs.max():.1f} mm")

    if args.gif:
        os.makedirs(os.path.dirname(args.gif) or ".", exist_ok=True)
        imageio.mimsave(args.gif, runner.frames, fps=15, loop=0)
        print(f"saved {args.gif}")
