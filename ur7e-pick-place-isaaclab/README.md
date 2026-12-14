# Beaker pick and place with RL (UR7e, Isaac Lab)

Extends the [beaker lift](../ur7e-beaker-lift-isaaclab): pick the beaker,
carry it to a spot on the other side of the table, put it down upright and
let go. Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-PickPlace-v0`).

<!-- media/pick_place.gif: from play.py --video -->

**At a glance**

| | |
|---|---|
| Goal | pick the beaker, place it upright on a target spot and release |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO (`UR7e-Beaker-PickPlace-v0`) |
| Status | code complete, not trained yet (needs an NVIDIA GPU) |

## What's different from the lift

| | |
|---|---|
| beaker start | x 0.40-0.60 m, y 0.05-0.20 m |
| target spot | x 0.40-0.60 m, y -0.30 to -0.10 m, on the table |
| success | beaker within 2 cm of the spot, standing on the table, upright (tilt < 18 deg), gripper open |
| episode | 10 s, ends early on success |
| training | 3000 iterations |

### Reward

| term | weight |
|---|---|
| TCP close to beaker | 1 |
| beaker lifted > 3 cm | 5 |
| beaker close to the spot (std 0.3 m), only while lifted | 10 |
| beaker x/y close to the spot (std 0.05 m) | 5 |
| placed (success) | 30 |
| tilt | -2 |
| action rate, joint velocity | small |

Placing is harder than lifting because the policy has to learn to *open* the
gripper at the right moment. If it learns to hover over the spot holding the
beaker, the placed bonus is the thing to tune.

## Run

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-PickPlace-v0 --headless --num_envs 512
python isaaclab_ur7e/scripts/play.py --task UR7e-Beaker-PickPlace-Play-v0 --video --video_length 500
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-PickPlace-v0 --checkpoint logs/rsl_rl/ur7e_beaker_pick_place/<run>/model_2999.pt --headless
```

## Results

Not trained yet.

| | |
|---|---|
| GPU / num_envs | |
| training time | |
| place success, 1000 episodes | |
