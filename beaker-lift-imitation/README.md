# Imitation learning for the beaker lift (behavior cloning vs. action chunking)

How many demonstrations does a simple policy need to lift the beaker, and
does predicting chunks of actions (the main idea behind ACT) help? Small
version of the question from my master thesis, here with low-dimensional
state instead of camera images so it trains on a CPU.

![BC policy](media/bc_policy.gif)

*Action chunking policy trained on 50 demos, on beaker positions it never saw.*

**At a glance**

| | |
|---|---|
| Goal | how many demos does behavior cloning need, and does action chunking help? |
| Data | 200 scripted demos, subsets of 10/25/50/100/200 |
| Policies | MLP (single step) vs. action chunking K=10 with temporal ensembling |
| Experiment | 2 policies x 5 dataset sizes x 3 seeds, 50 test episodes each |
| Key result | both reach 100 % from 100 demos; chunking gave no gain on scripted data |

## Setup

- Demos: the scripted expert from [mujoco-demo-recording](../mujoco-demo-recording), 200 successful demos, seed 0
- Observation (16): joint angles, finger angle, TCP xyz, beaker xyz, beaker - TCP
- Action (7): joint target changes + gripper
- Policies, both a 3x256 MLP, 4000 Adam steps, batch 256:
  - **mlp**: observation -> next action
  - **chunk (K=10)**: observation -> next 10 actions, executed with temporal ensembling (every step averages all predictions made for it, older ones weigh more)
- Evaluation: 50 episodes with new random beaker positions (seed 1000, demos use seed 0), success = beaker lifted 10 cm

## Run

```
pip install -r requirements.txt
python ../mujoco-demo-recording/scripted_demos.py --n 200 --out ../mujoco-demo-recording/data/scripted_200.npz
python run_experiment.py
python train_one.py --n-demos 50 --chunk 10
```

The full experiment trains 30 policies (2 variants x 5 dataset sizes x 3
seeds) and took about 10 min on a 4-core CPU.

## Results

![success vs demos](media/success_vs_demos.png)

Lift success in %, 3 training seeds each:

| demos | mlp | chunk (K=10) |
|---|---|---|
| 10 | 92 / 92 / 78 | 82 / 78 / 82 |
| 25 | 90 / 92 / 92 | 92 / 96 / 88 |
| 50 | 94 / 100 / 100 | 98 / 100 / 100 |
| 100 | 100 / 100 / 100 | 100 / 100 / 100 |
| 200 | 100 / 100 / 100 | 100 / 100 / 100 |

Raw numbers in `media/results.json`.

## What I take from it

- With clean scripted demos, 50 are enough for both policies, and from 100
  on every seed gets 100 %.
- Action chunking did **not** help here. With 10 demos it was even a bit
  worse. My guess is the scripted expert is too easy: it always does the
  same thing in the same situation, so there's nothing for chunking to
  smooth out. ACT's advantage is reported for human demos, which are noisy
  and have pauses.
- Next step: record demos by hand with `teleop_record.py` and run the same
  comparison. That's closer to real teleoperation data.
