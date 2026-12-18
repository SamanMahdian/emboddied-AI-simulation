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

## Loss instead of a reward

This project has no reward. The policy sees what the expert did and learns to give the same actions. It minimises the mean squared difference:

```math
\min_\theta\ \frac1N\sum_{n=1}^N \lVert \pi_\theta(o_n) - A_n\rVert^2, \qquad
A_n = a_n \ \ \text{(mlp)} \quad\text{or}\quad A_n = (a_n, a_{n+1}, \dots, a_{n+9}) \ \ \text{(chunk)}
```

The actions are scaled to the same range first, so no joint counts more than another.

- **In plain words:** "do what the expert did here". Nobody tells the policy what the goal is.
- **Why:** good demos are easy to make in this task, and learning from them takes minutes on a CPU. With a reward the policy would have to find the grasp by trying.
- **Why the squared difference:** small errors hardly matter for the grasp, large ones do. The weak point: if the demos show two different ways, it learns the average of both. My
  scripted demos always use the same way.
- **Why chunks:** one decision for 10 steps means fewer chances to drift away from the demos.
- **What is missing:** the loss only knows the situations from the demos. The [handover](../openarm-handover-isaaclab) uses DAgger for that.

The [lift with a reward](../ur7e-beaker-lift-isaaclab#reward) is the other way to learn the same skill.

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
