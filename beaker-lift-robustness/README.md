# How robust is the beaker lift policy? (domain randomization study)

A policy that works in one fixed simulation often breaks when the real
beaker is heavier, more slippery, or not exactly where the camera says. Here
I train the [beaker lift](../ur7e-beaker-lift-isaaclab) twice, without and
with domain randomization, and test both under the same shifted conditions.
Task code: [isaaclab_ur7e](../isaaclab_ur7e) (`UR7e-Beaker-Lift-DR-v0`).

**At a glance**

| | |
|---|---|
| Goal | does domain randomization make the lift policy robust to heavier, slippery or misplaced beakers? |
| Method | train with and without DR, test both on the same shifted conditions |
| Stack | Isaac Lab 2.3.2 (`UR7e-Beaker-Lift-DR-v0`), `evaluate.py` sweeps |
| Status | code complete, not trained yet (needs an NVIDIA GPU) |

## Randomization (only in the DR policy)

| what | range | set in |
|---|---|---|
| beaker mass | 0.05-0.30 kg (plain lift uses 0.10) | every reset |
| beaker friction | 0.4-1.0 (plain lift uses 0.8) | at startup, 64 buckets |
| arm stiffness and damping | x0.8-1.2 | every reset |
| beaker position seen by the policy | +-1 cm noise | every step |
| beaker start | +-15 cm in x and y | every reset |

## Run

```
python isaaclab_ur7e/scripts/train.py --task UR7e-Beaker-Lift-DR-v0 --headless --num_envs 512
beaker-lift-robustness\run_tests.bat logs\rsl_rl\ur7e_beaker_lift\<run>\model_1499.pt logs\rsl_rl\ur7e_beaker_lift_dr\<run>\model_1999.pt
python beaker-lift-robustness/plot_results.py beaker-lift-robustness/results.csv
```

`run_tests.bat` runs `evaluate.py` for both policies under each test
condition and appends to `results.csv`.

## Results

Not trained yet. Success rate in %, 1000 episodes per cell:

| test condition | plain lift policy (no DR) | DR policy |
|---|---|---|
| nominal (0.1 kg, friction 0.8, no noise) | | |
| heavy beaker, 0.25 kg | | |
| slippery, friction 0.4 | | |
| position noise +-2 cm | | |
