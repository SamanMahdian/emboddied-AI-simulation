# Test tube from one rack into another (Franka Panda, Isaac Lab)

The Panda takes a 15 ml centrifuge tube out of a rack and puts it into a given hole of a second rack. My other
projects put a beaker down somewhere within 2 cm. Here the tube has 1.7 mm of room on each side.
Task code: [isaaclab_ur7e/lab_tasks](../isaaclab_ur7e/lab_tasks) (`Panda-Tube-Rack-v0`).

![tube](media/tube.gif)

**At a glance**

| | |
|---|---|
| Goal | tube all the way down in the right hole, upright, gripper open |
| Method | PPO, straight-line gripper control with a speed limit, rewards added step by step |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO, 4096 envs |
| Result | 99.3 % and 99.7 % success in two tests with 1000 episodes each, top speed 0.19 m/s |

## Task

- **Tube:** 16.6 mm body, 22 mm cap, 118 mm long, 20 g. The gripper takes it by the cap.
- **Racks:** 2 x 3 square holes, 20 mm wide. Both racks stand at random places (+-5 cm, +-4 cm), start and goal hole are random.
- **Action:** speed of the gripper in x, y, z and open/close, 25 times per second. The gripper always points down. The controller
  ([actions.py](../isaaclab_ur7e/lab_tasks/actions.py)) limits speed (0.2 m/s) and acceleration (1 m/s²) and solves the
  inverse kinematics.
- **Observations (26):** gripper position and speed, finger opening, cap from gripper, tube axis, goal hole from tube, the two
  distances again magnified for the last 3 cm, last action.

## Reward

```math
\begin{aligned} r = {} & r_{reach} + 3\,c + 12\,L - 20\,Z \\ & + \underbrace{m\,L\,\Big[15\,\big(1-\tfrac{e}{0.45}\big) + 10\,\big(1-\tanh\tfrac{e}{0.08}\big) + 10\,\big(1-\tanh\tfrac{e}{0.015}\big)\Big]}_{to\ the\ hole} \\ & + 30\,I + 20\,O + 30\,P + 10\,W - r_{cost} \end{aligned}
```

$`d`$ = gripper to cap, $`e`$ = horizontal distance from the tube to the goal hole, $`h`$ = how far the tube is out of its seat (all in m). $`m`$ = 1 once the tube was completely out of
the first rack. $`u = \mathrm{clip}((\cos\theta-0.9)/0.1,0,1)`$ is the upright factor, stricter than for the beaker (0 from 26 deg on). $`o`$ = how far the gripper is open (0 to 1).
7.5 cm is the height where the tube is out of the rack with 1.5 cm of room.

```math
r_{reach} = \big(1-\tanh\tfrac{d}{0.15}\big) + 2\,\big(1-\tanh\tfrac{d}{0.02}\big), \qquad c = [\,d<0.012\,]\,(1-o)
```

```math
G = \mathrm{clip}\big(\tfrac{0.010-e}{0.004},0,1\big)\,m, \qquad
L = u\,\max\Big(\mathrm{clip}\big(\tfrac{h}{0.075},0,1\big),\ G\Big), \qquad
Z = \mathrm{clip}\big(\tfrac{h-0.095}{0.10},0,1\big)
```

```math
I = G\,u\,\Big(1-\tfrac12\,\mathrm{clip}\big(\tfrac{h}{0.22},0,1\big)-\tfrac12\,\mathrm{clip}\big(\tfrac{h}{0.075},0,1\big)\Big)
```

```math
O = [\,e<0.008,\ h<0.03,\ m=1\,]\ \frac{o+[\,a_g\ge0\,]}{2}, \qquad W = P\ \mathrm{clip}\big(\tfrac{z_{gripper}-z_{cap}}{0.08},0,1\big)
```

$`P = 1`$ when the tube is placed (within 6 mm, all the way down, upright, gripper open).

| part | weight | in plain words | why |
|---|---|---|---|
| reach | 1 + 2 | gripper to the cap, the last 2 cm extra | the cap has to be between the fingers within about 1 cm |
| close $`c`$ | 3 | close, only at the cap | see the [lift](../ur7e-beaker-lift-isaaclab#reward) |
| out of the rack $`L`$ | 12 | pull it up 7.5 cm | over the goal hole it may go down again without losing this |
| too high $`Z`$ | -20 | not more than 2 cm higher than needed | it carried the tube 21 cm up and stayed there |
| to the hole | 15 + 10 + 10 | the whole way, the last 10 cm, the last 2 cm | with only the first and the last one it got to the rack, but not over the hole |
| over the hole $`G`$ | factor | full within 6 mm, nothing from 10 mm on | going down beside the hole must not pay. The tube would hit the rack |
| insert $`I`$ | 30 | lower is better, only in the hole | 0 at 22 cm, so staying up there pays nothing |
| release $`O`$ | 20 | open once it is 3 cm deep in the hole, half for the command | then the hole holds the tube |
| placed $`P`$ | 30 | everything right | the real goal |
| go away $`W`$ | 10 | 8 cm up after letting go | leaves the tube alone afterwards |

**Costs:**

```math
r_{cost} = 3\sum_{i=x,y,z}\mathrm{clip}(|a_i|-1,\,0,\,5)^2 + 5\,\max(0,\,|a_g|-0.3)^2 + w_a\,\lVert a_t-a_{t-1}\rVert^2
```

$`w_a`$ is 0.01, and 0.2 after 15000 steps.

- **Outputs above 1 cost something.** 1 is already full speed. Further out the gradient is useless: the policy changes its output and nothing happens. With weight 0.2 the outputs
  grew anyway, and it flew past the hole at full speed. With 3 it could learn to slow down.
- **The open/close output stays near its switching point**, otherwise random actions never open the gripper.

**Check of the stages** (pay per step, ideal case, hole 36 cm away):

| stage | pays |
|---|---|
| closed around the cap, tube in the rack | 6 |
| out of the first rack | 21 |
| over the hole, 21 cm up (where it got stuck before) | 14, without the cost for too high 34 |
| over the hole, 7.5 cm up | 63 |
| tube in the hole, gripper closed | 83 |
| gripper open, placed | 130 |
| gripper 8 cm away | 137 |

**Exploration is part of this too.** The right reward doesn't help if the policy never gets to it. I started with more random motion (entropy bonus 0.02) until it found the hole, then
less, because the random motion alone was about 5 mm per step and the hole has 1.7 mm of room.

More about the parts they all share: [how the rewards work](../isaaclab_ur7e/README.md#how-the-rewards-work).

## Results

1000 episodes, 250 envs, two seeds:

| | seed 123 | seed 7 |
|---|---|---|
| success | 99.3 % | 99.7 % |
| tube lost (tipped over) | 0.4 % | 0.2 % |
| time until the tube is in and released, median | 5.2 s | 5.2 s |
| top speed, median | 0.19 m/s | 0.19 m/s |

For comparison, a scripted motion ([check_tube.py](../isaaclab_ur7e/scripts/check_tube.py)) gets 98 % on 64 tubes. With exact
positions this task doesn't need a learned policy. I haven't tested yet which of the two copes better with camera errors.

## What went wrong first

The policy learned to pick up the tube in about 10 minutes. The last 3 cm took much longer. Each row is one thing that blocked it:

| what I saw | why | fix |
|---|---|---|
| carries the tube at full speed past the hole | the outputs had grown far beyond full speed, small changes had no effect any more | penalty for outputs above full speed |
| stays 1 cm from the hole and shakes | random motion for the exploration, about 5 mm per step | less exploration once it has found the hole |
| holds the tube 0.8 mm from the middle of the hole, 21 cm up, and stays there | going down paid almost nothing | no reward at the top, penalty for carrying higher than needed |
| puts the tube in, but never lets go | the close command was far from its switching point | penalty that keeps the command near that point |

In the first video the tube stood next to the rack. The simulation was right, only the picture was wrong: the renderer doesn't see when a
fixed object is moved at a reset. I checked it by dropping tubes onto walls and holes of the moved racks. In the videos the
racks now stay in place.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA driver add
`--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/check_tube.py --headless
python isaaclab_ur7e/scripts/evaluate_lab.py --task Panda-Tube-Rack-v0 --checkpoint policies/panda_tube_rack.pt --headless
python isaaclab_ur7e/scripts/record_lab.py --task Panda-Tube-Rack-Play-v0 --checkpoint policies/panda_tube_rack.pt --out videos --headless
python isaaclab_ur7e/scripts/train.py --task Panda-Tube-Rack-v0 --headless --num_envs 4096
```

## Limitations

- The final policy comes from six runs in a row (about 1 hour together on an RTX 4060 Ti), where I changed rewards and exploration in between. I
  haven't tested one run from zero with the final settings.
- The policy gets exact positions from the simulation, not from a camera.
- The racks are fixed to the table. A real one can be pushed away.
- Square holes with 1.7 mm of room. Many real racks are tighter.
- Never tested on a real robot.
