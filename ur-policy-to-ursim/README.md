# Running the reach policy on URSim (ur_rtde)

The last step before a real robot: take the reach policy trained in MuJoCo
([reach-mujoco-ppo](../reach-mujoco-ppo)) and run it on URSim, Universal Robots'
own offline simulator, through the [ur_rtde](https://sdurobotics.gitlab.io/ur_rtde/)
interface. That's the same software path a real UR would use.

**At a glance**

| | |
|---|---|
| Goal | run a policy trained in MuJoCo through the real UR control interface |
| Stack | Stable-Baselines3 policy -> 20 Hz loop -> ur_rtde servoJ -> URSim |
| Dry run | built-in simulated robot: final error 1.9 mm and 3.0 mm on two goals |
| Status | URSim run needs Docker on a PC; the dry run ran here |

## How it works

`run_policy.py` runs a 20 Hz loop, like in training:

1. read joint angles and speeds from the robot (`getActualQ`, `getActualQd`)
2. compute the TCP position with the MuJoCo model (forward kinematics only)
3. build the same 21-number observation as in training, ask the policy
4. add the action (max 0.05 rad per joint) to the joint command
5. check the TCP stays above the table, then `servoJ` to the robot

The MuJoCo model uses the exact UR DH parameters and the same base frame as
the controller (checked in [ur7e-mujoco-scene](../ur7e-mujoco-scene)), so joint angles go
over 1:1, no conversion.

Safety checks: the goal must be inside the training range, joint steps are
limited, the TCP may not go below 3 cm, and the loop stops if one cycle takes
more than 2x the period.

## Reward

Nothing is trained here. The policy comes from [reach-mujoco-ppo](../reach-mujoco-ppo#reward), where its reward is explained:

```math
r = -d - 0.1\,\varphi - 0.01\,\lVert a\rVert^2 + 0.5\,[\,d<0.02\,]
```

For the robot only the $`-0.01\,\lVert a\rVert^2`$ matters directly: smaller steps per cycle. It is not a safety limit. That is done by the checks in `run_policy.py`.

## Run

Dry run without a robot (MuJoCo stands in for the robot, same loop):

```
pip install -r requirements.txt
python run_policy.py --robot sim --goal 0.5 0.1 0.25
```

URSim in Docker (Docker Desktop on Windows):

```
docker run --rm -it -p 5900:5900 -p 6080:6080 -p 29999:29999 -p 30001-30004:30001-30004 -e ROBOT_MODEL=UR5 universalrobots/ursim_e-series
```

Open http://localhost:6080/vnc.html, power on the robot and release the
brakes, then:

```
python run_policy.py --robot 127.0.0.1 --goal 0.5 0.1 0.25 --log ursim_log.csv
python plot_log.py run_log.csv ursim_log.csv --labels MuJoCo URSim
```

URSim has no UR7e, but the UR5e has the same kinematics, so `ROBOT_MODEL=UR5`.

## Results

Dry run in MuJoCo (no robot):

| goal (m) | final distance |
|---|---|
| 0.50, 0.10, 0.25 | 1.9 mm |
| 0.40, -0.20, 0.15 | 3.0 mm |

URSim: not run yet.

## Things that differ on a real robot
- `servoJ` at 20 Hz is coarse. UR recommends 500 Hz, so a real setup should
  interpolate between policy steps.
- The policy never saw sensor delay. On URSim the read-act-send loop adds a
  few ms, which is worth measuring (the log has timestamps).
- No gripper here. The Robotiq 2F-140 would need the URCap or a separate
  Modbus/RS-485 connection.
