"""Scripted experts, one per task. Same code for both robots: they only use
Env.move_to and Env.gripper, the robot specific parts live in robots.py.
Object positions come from Env.sense (true position + optional error), the
bin position is assumed known (a fixed fixture)."""
import numpy as np

UP = 0.12


def pick(env, name, half):
    p = env.sense(name)
    grasp = np.array([p[0], p[1], half])
    env.gripper("open", 0.3)
    env.move_to(grasp + [0, 0, UP])
    env.move_to(grasp, speed=0.15)
    env.gripper("closed")
    env.move_to(grasp + [0, 0, UP])


def lift(env):
    pick(env, "cube", 0.02)
    env.move_to(env.tcp_pos() + [0, 0, 0.05])
    env.step(1.0)


def stack(env):
    pick(env, "cube", 0.02)
    b = env.sense("block")
    above = np.array([b[0], b[1], 0.05 + 0.02 + 0.004])
    env.move_to(above + [0, 0, UP])
    env.move_to(above, speed=0.1)
    env.gripper("open")
    env.move_to(above + [0, 0, UP])
    env.step(0.5)


def bin(env):
    pick(env, "cube", 0.02)
    b = env.model.body("bin").pos
    env.move_to([b[0], b[1], 0.15])
    env.gripper("open")
    env.move_to([b[0], b[1], 0.25])
    env.step(0.5)


def push(env):
    c, goal = env.sense("cube")[:2], env.info["goal"]
    u = (goal - c) / np.linalg.norm(goal - c)
    yaw = np.arctan2(u[1], u[0]) + np.pi / 2  # closed fingers side by side across the push direction
    z = 0.03
    env.gripper("closed", 0.3)
    behind = c - u * (0.025 + 0.03)
    env.move_to([*behind, z + UP], yaw)
    env.move_to([*behind, z], yaw, speed=0.15)
    # push until the cube center is on the goal: TCP stops one half cube + finger before it
    env.move_to([*(goal - u * (0.025 + 0.01)), z], yaw, speed=0.08)
    env.move_to([*(goal - u * 0.06), z + UP], yaw)
    env.step(0.5)


def drawer(env):
    h = env.sense("handle", geom=True)
    env.gripper("half", 0.3)
    env.move_to(h + [0, 0, UP])
    env.move_to(h, speed=0.1)
    env.gripper("closed")
    env.move_to(h + [-0.16, 0, 0], speed=0.1)
    env.gripper("half")
    env.move_to(env.tcp_pos() + [0, 0, UP])
    env.step(0.5)


EXPERTS = {"lift": lift, "push": push, "stack": stack, "drawer": drawer, "bin": bin}
