# Training notes: what failed and how I fixed it

A policy does exactly what the reward pays for, not what I meant. Most of these
failures are a loophole in the reward, 5 and 6 are problems in the simulation and 7 and 8 are about how to continue training a finished policy.
Left is the policy from the failed run, right is the final one.

Clips 1 to 4 are replays of the saved checkpoints in the current scene. In clip 5 the joint
angles of one robot were saved and played back, still with the gripper from before fix 6.

## 1. The beaker is carried tilted

![tilt](media/tilt.gif)

- **What happened:** the arm lifted the beaker, but wedged in at an angle. A full beaker would spill.
- **Cause:** tilt was only a small separate penalty (-2), lifting and carrying paid more than 20.
  Accepting the tilt was the better deal.
- **Fix:** the lift and carry rewards are multiplied by an upright factor. It is 1 when the beaker
  stands straight and 0 from 37 degrees on, so a tilted beaker earns nothing (`upright_factor`).

## 2. Sliding instead of lifting

![slide](media/slide.gif)

- **What happened:** the gripper pushed the beaker over the table to the spot.
- **Cause:** the reward only looked at where the beaker ends up. Pushing is easier than grasping.
- **Fix:** all placing rewards need the beaker to have been at least 4 cm up in this
  episode (`was_lifted`). The success check in `evaluate.py` asks for the same.

## 3. Hovering over the spot

![hover](media/hover.gif)

- **What happened:** the policy held the beaker a few cm over the spot until the episode ended.
- **Cause:** a local optimum. Holding it up earned a steady reward, and going down the first few cm
  gave little or even cost something.
- **Fix:** the lift reward stays on over the spot while the beaker goes down
  (`beaker_lifted_or_on_spot`), and lowering pays at every height (`beaker_lowered`).

## 4. Never letting go

![hold](media/hold.gif)

- **What happened:** the beaker stood on the spot, but the gripper stayed closed.
- **Cause:** exploration. Opening takes several steps in a row. The policy was so sure about
  "closed" that random actions never opened the gripper long enough to find the release reward.
- **Fix:** half of the release reward is for the open command itself (`beaker_released`), and a penalty keeps
  the open/close action near its switching point (`gripper_action_excess`). The strong version of
  that penalty only starts after 500 iterations, otherwise the policy doesn't learn to grasp.

## 5. The simulation throws a robot around

![glitch](media/glitch.gif)

- **What happened:** training looked fine, then the reward collapsed. Reach ended at 0 %
  success, one pick and place run at 22 %.
- **Cause:** now and then the physics gets unstable and one robot moves at huge speed (over 1000 rad/s, a real
  UR7e joint does about 3). The joint velocity penalty is squared, so these few robots dominated
  the loss: the value loss went from below 0.001 to over 30,000. In reach the reset only restored the arm joints and
  not the gripper, so broken robots stayed broken. In a test with 1024 robots, 8 were
  still thrashing after 56 s of simulated time.
- **Fix:** the joint speed is capped at 6 rad/s in the reward (`joint_vel_l2_capped`) and in the
  observation, and every reset restores the whole robot.
- **Result:** reach 100 %, pick and place 98.6 %. The value loss stayed below 0.01 in reach.
- **How I found it:** the value loss and the joint velocity reward in tensorboard. A value loss
  that jumps by orders of magnitude points to outliers in the reward, not to a bad policy.

## 6. Extra parts on the gripper

![gripper](media/gripper.gif)

- **What happened:** in the videos the gripper had bars sticking out backwards.
- **Cause:** NVIDIA's UR10e file has leftover copies of six finger parts, rotated by 90 degrees. They
  are hidden as long as the parts are instanced (USD's way to share one mesh). My build script
  turns instancing off to merge the two robots, and the copies appeared, with collision.
- **Fix:** `build_robot_usd.py` only keeps the parts an instance really has.
- **Effect:** tested again on the corrected gripper (1000 episodes each), the policies have
  the same success: reach 100 %, lift 99.4 %, pick and place 98.6 %. They were trained before this fix.
  The extra parts also made point 5 worse: with the failed reach policy and random motions, 40 of 2048 robots
  glitched within 40 s, with the extra parts it was 79.

## 7. Training with randomization makes the policy worse

![randomization](media/randomization.gif)

- **What happened:** the lift with domain randomization learned from zero only got to 7 %, and 28 % after
  fixes 5 and 6. Starting from the finished lift policy was worse too: the 99.4 % policy went down to 22 %.
- **Not the cause:** the simulation. I tested the finished lift policy with each randomization
  alone (97.5 to 99.7 % success) and with all of them (82 %). So the task can be solved.
- **Cause (most likely):** the exploration noise grew from 0.15 to 0.22 during that training, so the bonus for
  exploration (entropy) was stronger than what the policy could learn from the noisy rewards. The critic
  also only saw the noisy beaker position.
- **Fix:** start from the finished policy (`train.py --init_from`), entropy bonus 0.0005 instead of 0.004,
  and a critic that sees the beaker position without noise. I changed the last two together, so I
  can't say which one helped more.
- **Result:** 100 % without noise and 95.6 % with 2 cm position noise, where the plain policy gets 75.8 %.

## 8. A new obstacle makes the policy forget the grasp

- **What happened:** I continued the pick and place policy with a barrier on the table and a joint speed limit. Within
  a few iterations it tipped the beaker over in 70 % of the episodes and didn't grasp anymore.
- **Cause:** I tested the old policy with each change alone. New table and start positions: 99 to 100 %. Speed limit: 10 %.
  Barrier: 0 %. Failing all the time, it only learned from bad episodes.
- **Fix:** the barrier rises slowly out of the table while the speed limit goes down, over 600 iterations.
- **Result:** 99.2 % success without touching the barrier, after a second stage where a contact ends the episode.
- **Also wrong, my test:** it first reported 35 % barrier contact instead of 11.6 %. The contact sensor shows a wrong force
  before the first simulation step. I noticed because every policy got exactly 50 % in a shorter test.

## 9. The slow robot holds the beaker up and doesn't move

- **What happened:** with the speed limited to 0.25 m/s, the policy learned to grasp and lift, then stayed there for 300
  iterations.
- **Cause:** the carrying reward `1 - tanh(distance / 0.3)` is almost flat 48 cm away from the spot.
- **Fix:** a reward that pays the same for every centimetre.
- **Result:** 97.5 % success at 0.31 m/s. I made the same mistake again in the pouring task: there the beaker stopped
  20 cm before the second one, until I added a reward for the medium distance.

## 10. Pouring: the policy keeps one fixed tilt and waits

- **What happened:** the policy poured 100 ml on average, but only 39 % of the tries were within 10 ml, and it never turned
  the beaker upright again. Success 0 %. A higher reward for turning back changed little in 270 iterations.
- **Cause (most likely):** it had found a tilt (76 deg) where about 10 beads fall out on their own. From there to a
  policy that watches the beads and reacts is a big step, and the learning rate was small.
- **Check:** I added a simple rule on top of the same policy: turn back when enough has come out. That worked
  in about 45 % of the tries, so the task itself was fine.
- **Fix:** the controller tilts slowly while pouring (0.025 rad/s), and the policy learned the rule from examples (DAgger,
  `scripts/teach_turn_back.py`). This part is imitation, not reinforcement learning.
- **Also wrong, my test:** it first said 86.6 % success, the right number was 79.9 %. Spilled beads were not counted when
  the first beaker hung over the second one. I noticed because two beads were on the table in the video.

## What I do now

1. Watch a video of every policy, close up. The sliding and the gripper bug don't show in the reward curve.
2. Add up what each stage pays per step. Finishing has to beat waiting.
3. Multiply a reward by its condition (upright, was lifted) instead of adding a small penalty.
4. Cap every squared term that comes from the physics.
5. Look at the value loss and the exploration noise as well as the reward.
6. Test the finished policy in the new conditions first. That shows if the task or the training is the problem.
7. Bring in new difficulties slowly, not all at once.
