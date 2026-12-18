# How robust is the beaker lift policy? (domain randomization study)

A policy that works in one fixed simulation often breaks when the real
beaker is heavier, more slippery, or not exactly where the camera says. Here
I take the finished [beaker lift](../ur7e-beaker-lift-isaaclab) policy, continue training it
with domain randomization, and test both under the same shifted conditions.
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Lift-DR-v0`).

**At a glance**

| | |
|---|---|
| Goal | does domain randomization make the lift policy robust to heavier, slippery or misplaced beakers? |
| Method | continue the plain lift policy with DR, test both on the same shifted conditions |
| Stack | Isaac Lab 2.3.2 (`UR7e-Beaker-Lift-DR-v0`), `evaluate.py` sweeps |
| Result | with 2 cm position noise the success goes up from 75.8 % to 95.6 % |

## Randomization (only in the DR policy)

| what | range | set in |
|---|---|---|
| beaker mass | 0.05-0.30 kg (plain lift uses 0.10) | every reset |
| beaker friction | 0.4-1.0 (plain lift uses 0.8) | at startup, 64 buckets |
| arm stiffness and damping | x0.8-1.2 | every reset |
| beaker position seen by the policy | +-1 cm noise | every step |
| beaker start | +-15 cm in x and y | every reset |

The critic, which is only used in training, sees the beaker position without noise.

## Reward

The reward is the same as in the [beaker lift](../ur7e-beaker-lift-isaaclab#reward), with one change: the joint speed in the penalty is capped at 6 rad/s.
What changes is the world it is averaged over:

```math
J = \mathbb{E}_{\xi}\Big[\,\mathbb{E}\Big[\sum_t \gamma^t\, r(s_t, a_t)\Big]\Big], \qquad \xi = (\text{mass},\ \text{friction},\ \text{arm gains})
```

In plain words: the goal is still "lift the beaker to the goal". But each episode has another beaker and a slightly different arm, so only a
behaviour that works for all of them gets a high average. A different reward would also make the comparison with the plain policy unfair.

**Why the reward uses the real beaker position, not the noisy one.** The policy sees $`\tilde p = p + n`$ with up to 1 cm noise $`n`$ per axis. The reward is calculated from the
true $`p`$. Otherwise the policy would be paid for following the noise instead of grasping the beaker.

**Why the entropy bonus is smaller.** PPO maximises $`J + \beta H`$, where $`H`$ is the randomness of the policy. With $`\beta = 0.004`$ the randomness kept growing and
the finished policy got worse, most likely because the bonus for being random was stronger than what it could learn. It is 0.0005 now.

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA
driver add `--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Lift-DR-v0 --headless --num_envs 4096 --init_from logs/rsl_rl/ur7e_beaker_lift/<run>/model_1499.pt
beaker-lift-robustness\run_tests.bat logs\rsl_rl\ur7e_beaker_lift\<run>\model_1499.pt logs\rsl_rl\ur7e_beaker_lift_dr\<run>\model_999.pt
python beaker-lift-robustness/plot_results.py beaker-lift-robustness/results.csv
```

`run_tests.bat` runs `evaluate.py` for both policies under each test
condition and appends to `results.csv` (delete the old one first).

## Results

Success rate in %, 1000 episodes per cell, one seed per policy:

| test condition | plain lift policy (no DR) | DR policy |
|---|---|---|
| nominal (0.1 kg, friction 0.8, no noise) | 99.4 | 100.0 |
| heavy beaker, 0.25 kg | 99.8 | 100.0 |
| slippery, friction 0.4 | 99.8 | 100.0 |
| position noise +-2 cm | 75.8 | 95.6 |

![results](media/robustness.png)

| | |
|---|---|
| GPU / num_envs | RTX 4060 Ti (8 GB) / 4096 |
| training time | 41 min for the plain lift (1500 iterations), then 24 min with randomization (1000 iterations) |

- **Position noise is what matters.** With +-2 cm noise the plain policy drops to 75.8 % and tips
  5.7 % of the beakers, the DR policy keeps 95.6 % and tips 1.7 %. It only saw +-1 cm in training.
- **Weight and friction are no problem**, also without randomization.
- **It costs some precision.** Without noise the DR policy ends 2.1 mm from the goal (median), the plain
  one 1.1 mm.

Training with randomization from zero didn't work (7 % and 28 % success). Why, and what fixed it,
is in the [training notes](../isaaclab_ur7e/TRAINING_NOTES.md).

![training](media/training.png)

## Limitations

- The DR policy also trained 1000 iterations longer. I didn't train the plain policy that long to
  compare, so part of the gain may come from that.
- The friction test is mild. PhysX averages the beaker and finger friction (0.5), so 0.4
  instead of 0.8 only means 0.45 instead of 0.65 at the contact.
- The noise is new random noise at every step. A real camera can also be off in the same direction all the
  time, which is harder. Not tested here.
