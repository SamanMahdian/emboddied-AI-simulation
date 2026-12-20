"""The whole task: put the empty beaker on the balance, read it, pour, put the other beaker back, read again, compare.

    python scripts/weigh_run.py --headless                                    # 100 runs at the same time, without cameras
    python scripts/weigh_run.py --camera --runs 20 --out videos/weigh --headless   # one after the other, reads the display
    python scripts/weigh_run.py --camera --runs 1 --video --out videos/weigh --headless

A behavior tree decides what comes next. Every movement comes from a trained policy. Without --camera the weight
comes straight from the balance and not from the picture, that is only for testing the movements.
"""
import argparse
import csv
import os
import sys

from isaaclab.app import AppLauncher

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
parser = argparse.ArgumentParser()
for skill in ("place", "look", "ready", "pour", "return"):
    parser.add_argument("--" + skill, default=os.path.join(ROOT, "policies", f"ur7e_weigh_{skill}.pt"), help=f"policy for {skill}")
parser.add_argument("--camera", action="store_true", help="read the display with the wrist camera")
parser.add_argument("--video", action="store_true")
parser.add_argument("--detector", nargs="?", const=os.path.join(ROOT, "policies", "zed_detector.pt"), default=None,
                    help="find the beakers and the balance with the ZED 2i, needs --camera")
parser.add_argument("--errors", default=None, help="test without pictures: position errors from this list, made by train_detector.py")
parser.add_argument("--error_mm", type=float, default=None, help="test: the robot sees every position wrong by this distance")
parser.add_argument("--error_deg", type=float, default=0.0, help="test: and the direction of the balance by this angle")
parser.add_argument("--runs", type=int, default=100)
parser.add_argument("--seed", type=int, default=1)
parser.add_argument("--out", default="videos/weigh")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = args.camera
app = AppLauncher(args).app

import cv2  # noqa: E402
import imageio.v2 as imageio  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402

from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402

from ur7e_tasks import balance, mdp, perception, pour_mdp, reader, weigh_mdp, weigh_skills  # noqa: E402
from ur7e_tasks.behavior_tree import FAILURE, RUNNING, SUCCESS, Node, Retry, Sequence  # noqa: E402
from ur7e_tasks.weigh_env_cfg import PLACES, WeighAllEnvCfg, WeighAllEnvCfg_PLAY  # noqa: E402

WANTED_G = pour_mdp.TARGET * 10.0
TOLERANCE_G = 10.0
NAMES = {"place": "put the empty beaker on the balance", "look": "look at the display", "ready": "get ready to pour", "pour": f"pour {WANTED_G:.0f} g",
         "return": "put the beaker back"}
# how each step was made, shown in the video
KIND = {"put the empty beaker on the balance": "trained policy (PPO)", "look at the display": "trained policy (PPO)",
        "get ready to pour": "trained policy (PPO)", f"pour {WANTED_G:.0f} g": "policy that learned from a script",
        "put the beaker back": "trained policy (PPO)", "read the display": "open source model (PARSeq)", "compare": "script"}
GROUP = {"place": "place", "look": "look", "ready": "look", "pour": "pour", "return": "put_back"}  # observation group
TIME_LIMIT = {"place": 18.0, "look": 12.0, "ready": 10.0, "pour": 26.0, "return": 16.0}  # s


class Policy(nn.Module):
    """Only the network from the checkpoint, with its normalization."""

    def __init__(self, path, device):
        super().__init__()
        w = torch.load(path, map_location=device, weights_only=False)["model_state_dict"]
        keys = sorted((k for k in w if k.startswith("actor.") and k.endswith("weight")), key=lambda k: int(k.split(".")[1]))
        layers = []
        for k in keys:
            layer = nn.Linear(w[k].shape[1], w[k].shape[0], device=device)
            layer.weight.data, layer.bias.data = w[k], w[k.replace("weight", "bias")]
            layers += [layer, nn.ELU()]
        self.net = nn.Sequential(*layers[:-1])
        self.mean, self.std = w["actor_obs_normalizer._mean"], w["actor_obs_normalizer._std"]

    def forward(self, obs):
        return self.net((obs - self.mean) / (self.std + 0.01))


# ---------- environment ----------

cfg = WeighAllEnvCfg_PLAY() if args.camera else WeighAllEnvCfg()
cfg.seed = args.seed
if not args.camera:
    cfg.scene.num_envs = args.runs
elif not args.video:  # only the cameras the robot uses, 2 to 3 times faster
    for k in ("view_front", "view_side", "view_display", "view_cart", "zed_right", *(() if args.detector else ("zed_left",))):
        if hasattr(cfg.scene, k):
            setattr(cfg.scene, k, None)
env = ManagerBasedRLEnv(cfg)
n, dev, dt = env.num_envs, env.device, env.step_dt
policies = {s: Policy(getattr(args, s), dev) for s in NAMES}
scene = env.scene
VIEWS = [k for k in ("view_front", "view_side", "orbbec", "view_display", "view_cart") if args.camera and (args.video or k == "orbbec")]
if args.detector:
    VIEWS.append("zed_left")
for k in {*VIEWS, "zed_left"} if args.video else VIEWS:
    scene[k]._view._use_fabric = False  # see record_views.py
os.makedirs(args.out, exist_ok=True)
read_model = reader.Reader() if args.camera else None
display = balance.Display(env) if args.camera else None
# what the robot believes: exact positions from the simulator, or what a detector tells
world = env
if args.error_mm is not None:
    world = perception.Believed(env, perception.FixedError(env, args.error_mm, args.error_deg))
elif args.errors:
    world = perception.Believed(env, perception.MeasuredError(env, args.errors))


def render():
    """New pictures of the current state. Two passes, because the renderer mixes a few frames."""
    for _ in range(4):
        env.sim.render()
    for k in VIEWS:
        scene[k].update(0.0, force_recompute=True)


def picture(name):
    return scene[name].data.output["rgb"][0, ..., :3].cpu().numpy().copy()


def zed_picture():
    render()
    return picture("zed_left")


if args.detector:
    world = perception.Believed(env, perception.ZedDetector(env, args.detector, PLACES, zed_picture))


# ---------- tree nodes ----------

class Skill(Node):
    """Runs one policy until its goal is reached and stays reached for a moment."""

    def __init__(self, robot, skill, hold=0.6):
        super().__init__(NAMES[skill])
        self.robot, self.skill, self.hold = robot, skill, hold

    def start(self):
        self.robot.active = self.skill
        self.robot.fresh = True
        self.time = self.reached = 0.0

    def tick(self):
        self.time += dt
        self.reached = self.reached + dt if self.robot.sees[self.skill] else 0.0
        if self.reached >= self.hold:
            return SUCCESS
        if self.time > TIME_LIMIT[self.skill] or self.robot.sees["fallen"]:
            self.robot.log(f"failed: {self.name} ({'something fell over' if self.robot.sees['fallen'] else 'too slow'})")
            return FAILURE
        return RUNNING


class Read(Node):
    """Reads the display once per second until it shows the same value twice, like a person would wait."""

    def __init__(self, robot, key, limit=12.0):
        super().__init__("read the display")
        self.robot, self.key, self.limit = robot, key, limit

    def start(self):
        self.time, self.last, self.next = 0.0, None, 0.5
        if world is not env:  # the arm may have pushed the balance on its way, so find it again before cutting out the display
            world.look(torch.arange(n, device=dev) == self.robot.i)

    def tick(self):
        self.time += dt
        if self.time < self.next:
            return RUNNING
        self.next = self.time + 1.0
        value = self.robot.read()
        if value is not None and self.last is not None and abs(value - self.last) <= 0.5:
            self.robot.values[self.key] = value
            return SUCCESS
        self.last = value
        if self.time > self.limit:
            self.robot.log("failed: the display could not be read")
            return FAILURE
        return RUNNING


class Compare(Node):
    """Only reports, the robot does not correct anything."""

    def __init__(self, robot):
        super().__init__("compare")
        self.robot = robot

    def tick(self):
        v = self.robot.values
        v["poured"] = round(v["after"] - v["before"], 1)
        v["ok"] = abs(v["poured"] - WANTED_G) <= TOLERANCE_G + 0.5  # one bead is 10 g, 0.5 g for the balance
        self.robot.log(f"wanted {WANTED_G:.0f} g, balance {v['before']:.1f} -> {v['after']:.1f} g, poured {v['poured']:.1f} g: {'OK' if v['ok'] else 'NOT OK'}")
        return SUCCESS


class Robot:
    """One environment with its tree and what it knows."""

    def __init__(self, i):
        self.i, self.active, self.fresh, self.values, self.result, self.sees, self.lines = i, "place", True, {}, RUNNING, {}, []
        self.reads = []
        self.tree = Sequence(
            "pour and weigh",
            Skill(self, "place"),
            Retry(2, Sequence("read empty", Skill(self, "look"), Read(self, "before"))),
            Skill(self, "ready"),
            Skill(self, "pour"),
            Skill(self, "return"),
            Retry(2, Sequence("read full", Skill(self, "look"), Read(self, "after"))),
            Compare(self),
        )
        self.tree.start()

    def log(self, text):
        self.lines.append(text)
        print(f"RESULT run {run if args.camera else self.i}: {text}", flush=True)

    def step_name(self):
        node = self.tree
        while hasattr(node, "children") or hasattr(node, "child"):
            node = node.children[min(node.i, len(node.children) - 1)] if hasattr(node, "children") else node.child
        return node.name

    def read(self):
        shown = balance_grams()[self.i].item()
        if not args.camera:
            return round(shown, 1)
        render()
        pixels, depth = reader.corner_pixels(world)
        inside = depth > 0 and (pixels > 2).all() and (pixels[:, 0] < 1278).all() and (pixels[:, 1] < 798).all()
        if not inside:
            return None
        cut = reader.cut_out(picture("orbbec"), pixels)
        text, sure = read_model.read([cut])[0]
        self.reads.append((display.text, text, sure))
        self.cut, self.text = cut, text
        imageio.imwrite(f"{args.out}/read_{run}_{len(self.reads)}.png", cut)
        print(f"RESULT run {run}: display shows {display.text}, camera reads {text} ({sure * 100:.0f} % sure)", flush=True)
        return reader.to_grams(text) if sure > 0.5 else None


def balance_grams():
    if args.camera:
        return torch.tensor([display.grams], device=dev)
    on = pour_mdp.inside(env, "receiver").sum(1).float() * 10.0
    return on + 160.0


def look_around(robots):
    """What the tree may ask for, for all environments at once."""
    s = {
        "place": weigh_skills.placed(world, "receiver"), "look": weigh_mdp.sees_display(world), "ready": weigh_mdp.at_start_pose(env),
        "pour": weigh_skills.finished_pouring(env), "return": weigh_skills.returned(world, "spot"),
        "fallen": weigh_skills.fallen(env, "object") & (torch.tensor([r.active != "pour" for r in robots], device=dev)) | weigh_skills.fallen(env, "receiver"),
    }
    s = {k: v.tolist() for k, v in s.items()}
    for i, r in enumerate(robots):
        r.sees = {k: v[i] for k, v in s.items()}


# ---------- video ----------

def tile(img, w, h, text):
    s = max(w / img.shape[1], h / img.shape[0])
    img = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    y, x = (img.shape[0] - h) // 2, (img.shape[1] - w) // 2
    img = img[y:y + h, x:x + w].copy()
    if not text:
        return img
    cv2.rectangle(img, (0, 0), (20 + 11 * len(text), 34), (25, 25, 25), -1)
    cv2.putText(img, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def zed_view():
    """The last picture the robot used to find the objects, with the found points."""
    img = world.detector.image.copy()
    for _, kind, points in world.detector.labels:
        for u, v in points:
            cv2.circle(img, (round(u), round(v)), 4, (230, 40, 40) if kind == 1 else (0, 170, 0), -1, cv2.LINE_AA)
    x0, y0, k = 470, 323, 640 / 420
    img = cv2.resize(img[y0:y0 + 158, x0:x0 + 420], (640, 240), interpolation=cv2.INTER_CUBIC)
    for text, kind, points in world.detector.labels:
        u, v = (points[0] if kind == 1 else np.mean(points[:2], axis=0)) - (x0, y0)
        w = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)[0][0]
        # beaker 1 to the right of its bottom, the others below
        x, y = (u * k + 42, v * k) if text.startswith("beaker 1") else (u * k - w / 2, v * k + 34)
        x, y = int(np.clip(x, 6, 634 - w)), int(y)
        cv2.rectangle(img, (x - 4, y - 13), (x + w + 4, y + 5), (255, 255, 255), -1)
        cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (20, 20, 20), 1, cv2.LINE_AA)
    return tile(img, 640, 240, "ZED 2i, trained detector, in cm")


def frame(robot):
    for k in VIEWS:
        scene[k].update(0.0, force_recompute=True)
    big = tile(picture("view_front"), 1280, 720, "")
    h = 240 if args.detector else 360
    side = np.vstack([*([zed_view()] if args.detector else []), *(tile(picture(k), 640, h, t) for k, t in (("orbbec", "Wrist camera"), ("view_display", "Balance")))])
    bar = np.full((88, 1920, 3), 25, np.uint8)
    v = robot.values
    step = robot.step_name()
    left = f"Now: {step}" if robot.result == RUNNING else "Done" if robot.result == SUCCESS else f"Stopped: {step}"
    right = "   ".join([f"wanted {WANTED_G:.0f} g"] + [f"{k} {v[k]:.1f} g" for k in ("before", "after", "poured") if k in v])
    kind = KIND[step] if robot.result == RUNNING else ""
    cv2.putText(bar, left, (24, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(bar, f"{kind}   (order of the steps: behavior tree, script)".strip(), (24, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (240, 200, 120), 1, cv2.LINE_AA)
    cv2.putText(bar, right, (900, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (150, 230, 160), 2, cv2.LINE_AA)
    return np.vstack([np.hstack([big, side]), bar])


# ---------- run ----------

rows = []


def run_once(robots, writer=None):
    obs, _ = env.reset()
    if world is not env:
        world.reset()
    if display:
        display.grams = None
    actions = torch.zeros(n, env.action_manager.total_action_dim, device=dev)
    start = torch.zeros(n, dtype=torch.long)
    for step in range(int(130 / dt)):
        look_around(robots)
        for r in robots:
            if r.result == RUNNING:
                r.result = r.tree.tick()
        if all(r.result != RUNNING for r in robots):
            break
        fresh = torch.tensor([r.fresh for r in robots], device=dev)
        if fresh.any():  # a new skill doesn't know the action of the old one, as in its training
            env.action_manager._action[fresh] = 0.0
            if world is not env:
                world.look(fresh.to(dev))
            obs = env.observation_manager.compute()
            for r in robots:
                r.fresh = False
        for skill, policy in policies.items():
            mine = torch.tensor([r.active == skill for r in robots], device=dev)
            if mine.any():
                actions[mine] = policy(obs[GROUP[skill]][mine])
        obs = env.step(actions)[0]
        if world is not env:
            world.update([r.active for r in robots])
            obs = env.observation_manager.compute()
        if display:
            display.update(dt)
        if writer and step > 5:
            writer.append_data(frame(robots[0]))
    if writer:
        for _ in range(50):
            writer.append_data(frame(robots[0]))
    beads = pour_mdp.poured(env).tolist()
    spilled = (pour_mdp.beads_spilled(env) * pour_mdp.BEADS).round().tolist()
    for i, r in enumerate(robots):
        rows.append({"run": run if args.camera else i, "finished": r.result == SUCCESS, "time_s": round(step * dt, 1), "wanted_g": WANTED_G,
                     **{k: r.values.get(k, "") for k in ("before", "after", "poured", "ok")}, "beads": int(beads[i]), "spilled": int(spilled[i]),
                     "stopped_at": "" if r.result == SUCCESS else r.step_name(), "reads": len(r.reads),
                     "read_right": sum(a == b for a, b, _ in r.reads)})


with torch.inference_mode():
    if args.camera:
        for run in range(args.runs):
            writer = imageio.get_writer(f"{args.out}/run_{run}.mp4", fps=25, quality=8, macro_block_size=8) if args.video else None
            run_once([Robot(0)], writer)
            if writer:
                writer.close()
    else:
        run_once([Robot(i) for i in range(n)])

with open(f"{args.out}/runs.csv", "w", newline="") as f:
    w = csv.DictWriter(f, rows[0].keys())
    w.writeheader()
    w.writerows(rows)
done = [r for r in rows if r["finished"]]
ok = [r for r in done if r["ok"] and not r["spilled"]]
print(f"RESULT {len(rows)} runs: finished {len(done)}, within {TOLERANCE_G:.0f} g and nothing spilled {len(ok)} ({100 * len(ok) / len(rows):.0f} %)")
stops = {}
for r in rows:
    if r["stopped_at"]:
        stops[r["stopped_at"]] = stops.get(r["stopped_at"], 0) + 1
print("RESULT stopped at", stops)
if args.camera:
    print(f"RESULT display read right {sum(r['read_right'] for r in rows)} of {sum(r['reads'] for r in rows)} times")
if args.detector:
    for name in ("receiver", "object", "balance"):
        e = [(f, mm) for k, f, mm in world.detector.log if k == name]
        mm = sorted(x for f, x in e if f)
        print(f"RESULT {name} found {len(mm)} of {len(e)} times, error median {mm[len(mm) // 2]:.1f} mm, largest {mm[-1]:.1f} mm")
sys.stdout.flush()
os._exit(0)
