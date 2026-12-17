# Pick and place over a barrier, on a mobile cart (UR7e, Isaac Lab)

Extends the [pick and place](../ur7e-pick-place-isaaclab): the robot stands on a mobile cart and has to
carry the beaker over a 12 cm barrier without touching it. A wrist camera and a camera on a stand film
the scene. Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Obstacle-v0`).

![views](media/views.gif)

**At a glance**

| | |
|---|---|
| Goal | carry a beaker over a barrier and place it upright, without touching the barrier |
| Method | start from the finished pick and place policy, let the barrier rise slowly, then end the episode on contact |
| Stack | Isaac Lab 2.3.2, rsl_rl PPO |
| Result | 99.2 % success over 1000 episodes, barrier touched in 0.0 % |

## Scene

| | |
|---|---|
| cart | front plate 0.90 x 0.70 m with two side wings, 0.95 m above the floor. Simple boxes, sizes estimated from a photo |
| barrier | 50 cm long, 12 cm high, 2 cm thick |
| beaker start / target spot | x 0.40-0.60 m, y 0.17 to 0.28 m / y -0.28 to -0.17 m |
| wrist camera | Orbbec Gemini 335L, RGB 94 x 68 deg, next to the gripper, looks at the fingertips. NVIDIA's 3D model |
| camera on a stand | ZED 2i with the 2.1 mm lens, 110 deg horizontal, 60 cm in front of the cart. Modelled as a box |
| joint speed | limited to 1 rad/s in the simulation |

The body of the wrist camera is part of the collision model, so the robot also has to keep it away from
the barrier. The policy does not use the images. It gets the beaker position from the simulation, like in
the other projects.

## Training

The pick and place policy handles the new table and the new start positions without training (99 to 100 % in
a short test). With the speed limit at once it only got 10 %, with the barrier at once 0 %, and training
from there made it forget the grasp. So I split it up:

| stage | what changes | iterations |
|---|---|---|
| 1 `UR7e-Beaker-Obstacle-v0` | from iteration 300 to 900 the barrier rises from 0 to 12 cm and the joint speed limit goes from 3.14 to 1 rad/s. Penalties for contact and for more than 0.5 m/s after that | 2000 |
| 2 `UR7e-Beaker-Obstacle-Strict-v0` | touching the barrier ends the episode, the speed penalty gets 15 times stronger | 800 |

The rewards are the ones from pick and place, with the full lift reward at 16 cm instead of 5 cm.

## Results

1000 episodes each, 250 envs:

| | after stage 1 | after stage 2 |
|---|---|---|
| success (placed and never touched the barrier) | 88.4 % | 99.2 % |
| barrier touched (> 1 N) | 11.6 % | 0.0 % |
| beaker placed | 97.2 % | 99.2 % |
| distance to the spot, median | 2.3 mm | 2.3 mm |
| beaker tipped over | 2.7 % | 0.4 % |
| gap between beaker and barrier, median | 19 mm | 16 mm |
| top gripper speed, median | 1.27 m/s | 1.06 m/s |

| | |
|---|---|
| GPU / num_envs | RTX 4060 Ti (8 GB) / 4096 |
| training time | 54 min for stage 1, about 20 min for stage 2, on top of the 59 min for pick and place |

Stage 2 ran for 1500 iterations, but after about 800 it got worse again: to go slower it started to tip
the beaker over (17.6 % at the end). I tested 6 checkpoints, took the best one, and measured the numbers
in the table again with another seed.

![training](media/training.png)

## Run

From the repo root, after installing [isaaclab_ur7e](../isaaclab_ur7e). With a newer NVIDIA
driver add `--kit_args=--/app/vulkan=false`, see there.

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Obstacle-v0 --headless --num_envs 4096 --init_from logs/rsl_rl/ur7e_beaker_pick_place/<run>/model_2499.pt
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Obstacle-Strict-v0 --headless --num_envs 4096 --max_iterations 800 --init_from logs/rsl_rl/ur7e_beaker_obstacle/<run>/model_1999.pt
python isaaclab_ur7e/scripts/evaluate.py --task UR7e-Beaker-Obstacle-v0 --checkpoint logs/rsl_rl/ur7e_beaker_obstacle/<run>/model_799.pt --headless
python isaaclab_ur7e/scripts/record_views.py --checkpoint logs/rsl_rl/ur7e_beaker_obstacle/<run>/model_799.pt --steps 300 --out videos --headless
```

## Limitations

- The speed limit isn't reached: 1.06 m/s instead of 0.5 m/s. A penalty alone is the wrong tool, because being
  early on the spot pays more. The limit belongs in the controller.
- My stage 2 run was interrupted at iteration 650 and continued with a new optimizer, so one run with 800
  iterations can come out a bit different.
- A PhysX buffer (`gpu_total_aggregate_pairs_capacity`) was too small in my training runs, so the simulation missed
  some contacts there. It is larger now. The tests don't show the warning, they use fewer envs.
- The barrier is always in the same place, and the policy doesn't see it.
- Cart size and camera positions are estimated.
