# Two ways to do a lab pick and place: learned policy vs. detector + IK

A robot in a lab gets the instruction "put the blue beaker on the target spot".
Beakers stand at random places on the table, the target spot is fixed for
the episode (like a rack position). I built the same task with two pipelines
and tested both on things they were **not** developed for: other beakers on
the table, a different target color and a smaller beaker.

| | learned policy | detector + IK |
|---|---|---|
| finds the beaker | color segmentation (hand-tuned HSV ranges) + depth | OWLv2 open-vocabulary detector + depth |
| moves the arm | behavior cloning policy with action chunks, outputs TCP positions | fixed IK script (above, down, close, up, over, down, open) |
| built from | 200 scripted demos, nominal condition only | tuned on the nominal condition only |

![distractors, learned policy](media/learned_distractors.gif)

*Learned policy, distractors condition. Overhead camera image the pipelines get:*

<img src="media/overhead_distractors.png" width="320">

**At a glance**

| | |
|---|---|
| Goal | compare an end-to-end learned policy with a modular detector + IK pipeline |
| Pipelines | BC with action chunks (200 demos) vs. OWLv2 open-vocabulary detector + scripted IK |
| Tests | nominal, distractors, new target color, new object size; 100 episodes each |
| Key result | learned 92-95 % in-distribution, 0 % on the smaller beaker; detector pipeline 99-100 % with perfect boxes |
| Status | OWLv2 numbers still to be run on a PC with Hugging Face access |

## Scene

- UR7e + Robotiq 2F-140 from [ur7e-mujoco-scene](../ur7e-mujoco-scene), MuJoCo
- Overhead RGB-D camera 1 m above the table, 640x480
- Beaker: cylinder, 70 mm wide, 95 mm tall, 100 g
- Success: target beaker within 20 mm of the spot, upright, standing on the table, gripper open, no other beaker knocked over

| condition | what changes |
|---|---|
| nominal | one blue beaker |
| distractors | blue beaker + red, orange and purple beakers |
| new_color | the red beaker is the target, with the other three around |
| new_size | one smaller blue beaker, 50 mm wide, 80 mm tall |

## No reward here

The learned policy copies 200 scripted demos (behavior cloning). It minimises the squared difference between its next actions and those of the expert:

```math
\min_\theta\ \frac1N\sum_{n=1}^N \lVert \pi_\theta(o_n) - A_n\rVert^2
```

The other pipeline, detector and IK, doesn't learn the motion at all. Why a loss and not a reward: see the [imitation project](../beaker-lift-imitation#loss-instead-of-a-reward).

## Results

100 episodes per pipeline and condition, the same beaker/target positions for
both pipelines (seeds 10000-10099). Median placement error of the successful
episodes in brackets.

![success by condition](media/success_by_condition.png)

| condition | learned | detector + IK (perfect boxes) |
|---|---|---|
| nominal | 95/100 (7.6 mm) | 100/100 (5.6 mm) |
| distractors | 94/100 (8.0 mm) | 99/100 (5.7 mm) |
| new_color | 92/100 (7.8 mm) | 99/100 (5.6 mm) |
| new_size | 0/100 | 100/100 (5.3 mm) |

**About the detector column:** OWLv2 needs a download from Hugging Face that
didn't work on the machine I ran this on, so the detector pipeline here gets
perfect boxes from MuJoCo's segmentation image (`--detector oracle`). That
tests everything after the detector (box -> depth -> 3D position -> IK) and is
an upper bound for the pipeline, not the OWLv2 result. OWLv2 numbers will be
added from `python compare.py --detector owlv2`.

Failures:

| | learned | detector (perfect boxes) |
|---|---|---|
| nominal | 3 tipped over, 2 placed off target | - |
| distractors | 4 tipped over, 1 off target, 1 knocked a distractor | 1 knocked a distractor |
| new_color | 5 tipped over, 2 off target, 1 knocked a distractor | 1 knocked a distractor |
| new_size | 55 not picked, 44 tipped over, 1 off target | - |

### What I take from it

- **The learned policy doesn't handle the smaller beaker at all.** It only saw
  one beaker size in the demos. Two inputs are then outside anything it was
  trained on: the beaker height (constant in all 200 demos) and the finger
  joint angle while holding (0.38 rad on the normal beaker, 0.48 rad on the
  small one, measured with the scripted expert). The scripted expert itself does the
  small beaker fine, so it is the policy, not the task.
- The beaker height had zero spread in the demos, so input normalization
  divided it by ~1e-6. I thought that was the whole problem and retrained
  with a minimum std of 0.01 (`--std-floor 0.01`): still 0/100 on new_size
  (51 tipped, 47 not picked, 2 off target) and the same as before on the other
  conditions (93, 95, 95). So it is a real coverage problem; it needs demos
  with different beaker sizes. Results in `results/ablation_std_floor.csv`.
- Distractors and a new target color are not a problem for either pipeline
  here, because the learned policy only gets the beaker position, never the
  image. Its color segmentation knows all four colors. A policy that takes
  images directly would be a different story.
- The script places more precisely (5.6 vs. 7.6 mm median). Most learned
  failures are the beaker tipping over; I haven't looked at each one, my
  guess is it gets released too high or while the arm is still moving.
- Both "knocked a distractor" failures of the detector pipeline come from the
  straight-line move between pick and place passing a neighbor beaker. There is
  no collision checking in the script.

### Getting the learned policy to place accurately

The first version output TCP *moves* (dx, dy, dz) instead of positions and
placed 5/10 nominal episodes, with 14-37 mm errors. Two things fixed it:

1. Output absolute TCP positions, so errors don't add up over the episode
2. No temporal ensembling for the gripper: averaging a 0/1 signal over the
   chunk made the gripper open before the beaker was down. Position is still
   ensembled, the gripper uses the newest prediction.

## Run

```
pip install -r requirements.txt
python pipeline_learned.py make-demos --n 200     # ~2 min
python pipeline_learned.py train                  # ~1 min on CPU
python compare.py --episodes 100 --detector oracle
python plot_results.py
python make_media.py --detector oracle
```

`python compare.py --detector owlv2` runs the real detector (downloads ~600 MB
the first time, much faster with a GPU). On Linux without a display use
`MUJOCO_GL=egl`.

## Files

- `lab_env.py` scene, conditions, motion helpers, success check
- `perception.py` depth back-projection, color segmentation, beaker position
- `pipeline_learned.py` scripted expert, demos, BC policy with action chunks
- `pipeline_detector.py` OWLv2 (or perfect boxes) + IK script
- `compare.py` runs both on the same episodes -> `results/results.csv`
- `plot_results.py`, `make_media.py` plot, table and GIFs
