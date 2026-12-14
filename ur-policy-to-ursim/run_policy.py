"""Run the MuJoCo reach policy (ur7e-reach-mujoco-ppo) on a UR robot through ur_rtde.

Meant for URSim (the free offline UR simulator), not a real arm.

    python run_policy.py --robot sim  --goal 0.5 0.1 0.25          # dry run in MuJoCo, no robot
    python run_policy.py --robot 127.0.0.1 --goal 0.5 0.1 0.25      # URSim on this PC

The policy was trained in MuJoCo, where the joint angles and base frame match
the real UR (checked against UR's DH table in ur7e-mujoco-scene). Same 20 Hz loop
and same observation as in training.

Safety checks (also good habits for a real arm):
  - goal must be inside the training range
  - each step can move a joint at most 0.05 rad (same as training)
  - stops if the TCP would go below the table or the loop is too slow
"""
import argparse
import os
import sys
import time

import mujoco
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(HERE, "..", "ur7e-reach-mujoco-ppo"))
from reach_env import ACTION_SCALE, TARGET_HIGH, TARGET_LOW, UR7eReachEnv  # noqa: E402

DT = 0.05            # 20 Hz, same as training
MIN_TCP_Z = 0.03     # m above the table
HOME = [3.1416, -1.5708, 1.5708, -1.5708, -1.5708, 0.0]


class SimRobot:
    """Stand-in for the UR, backed by the MuJoCo env. Lets you test the loop without URSim."""

    def __init__(self):
        self.env = UR7eReachEnv()
        self.env.reset(seed=0)
        self.d = self.env.data

    def move_home(self):
        mujoco.mj_resetDataKeyframe(self.env.model, self.d, 0)
        mujoco.mj_forward(self.env.model, self.d)

    def get_q(self):
        return self.d.qpos[:6].copy()

    def get_qd(self):
        return self.d.qvel[:6].copy()

    def servo_j(self, q):
        self.d.ctrl[:6] = q
        mujoco.mj_step(self.env.model, self.d, nstep=int(DT / self.env.model.opt.timestep))

    def stop(self):
        pass


class URRobot:
    """Real UR / URSim through ur_rtde."""

    def __init__(self, ip):
        import rtde_control
        import rtde_receive
        self.ctrl = rtde_control.RTDEControlInterface(ip)
        self.recv = rtde_receive.RTDEReceiveInterface(ip)

    def move_home(self):
        self.ctrl.moveJ(HOME, 0.5, 0.5)  # rad/s, rad/s^2

    def get_q(self):
        return np.array(self.recv.getActualQ())

    def get_qd(self):
        return np.array(self.recv.getActualQd())

    def servo_j(self, q):
        t0 = self.ctrl.initPeriod()
        # speed/acc are ignored by servoJ, lookahead 0.1 s, gain 300 (UR defaults are 0.1 / 300)
        self.ctrl.servoJ(list(q), 0.0, 0.0, DT, 0.1, 300)
        self.ctrl.waitPeriod(t0)

    def stop(self):
        self.ctrl.servoStop()
        self.ctrl.stopScript()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot", default="sim", help='"sim" or the robot / URSim IP')
    parser.add_argument("--policy", default=os.path.join(HERE, "..", "ur7e-reach-mujoco-ppo", "runs", "ppo_seed0", "policy.zip"))
    parser.add_argument("--goal", type=float, nargs=3, required=True, help="x y z in the robot base frame, m")
    parser.add_argument("--seconds", type=float, default=5.0)
    parser.add_argument("--log", default="run_log.csv")
    args = parser.parse_args()

    goal = np.array(args.goal)
    if np.any(goal < TARGET_LOW) or np.any(goal > TARGET_HIGH):
        sys.exit(f"goal {goal} is outside the training range {TARGET_LOW} - {TARGET_HIGH}")

    from stable_baselines3 import PPO
    policy = PPO.load(args.policy, device="cpu")

    # MuJoCo model only for forward kinematics (TCP position from joint angles)
    fk = UR7eReachEnv()
    fk_data = fk.data

    robot = SimRobot() if args.robot == "sim" else URRobot(args.robot)
    robot.move_home()
    q_cmd = robot.get_q()
    home_q = np.array(HOME)

    log = []
    try:
        for step in range(int(args.seconds / DT)):
            t_start = time.time()
            q, qd = robot.get_q(), robot.get_qd()
            fk_data.qpos[:6] = q
            mujoco.mj_kinematics(fk.model, fk_data)
            tcp = fk_data.site_xpos[fk.tcp].copy()

            obs = np.concatenate([q - home_q, qd * 0.1, tcp, goal, goal - tcp]).astype(np.float32)
            action, _ = policy.predict(obs, deterministic=True)
            q_cmd = q_cmd + ACTION_SCALE * np.clip(action, -1, 1)

            # check where that command would put the TCP before sending it
            fk_data.qpos[:6] = q_cmd
            mujoco.mj_kinematics(fk.model, fk_data)
            if fk_data.site_xpos[fk.tcp][2] < MIN_TCP_Z:
                print("stop: TCP would go below the table")
                break

            robot.servo_j(q_cmd)
            dist = np.linalg.norm(goal - tcp)
            log.append([step * DT, *q, *tcp, dist])
            if args.robot != "sim" and time.time() - t_start > 2 * DT:
                print(f"stop: loop took {time.time() - t_start:.3f} s")
                break
    finally:
        robot.stop()

    log = np.array(log)
    np.savetxt(args.log, log, delimiter=",", fmt="%.5f",
               header="t,q0,q1,q2,q3,q4,q5,tcp_x,tcp_y,tcp_z,dist", comments="")
    print(f"final distance to goal: {log[-1, -1] * 1000:.1f} mm (log in {args.log})")


if __name__ == "__main__":
    main()
