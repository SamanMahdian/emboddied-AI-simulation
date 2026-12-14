"""Train PPO on the reach task.

    python train.py --robot ur7e                  # default 1M steps
    python train.py --robot panda --steps 300000  # shorter run
"""
import argparse
import os

from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import SubprocVecEnv

from reach_env import ROBOTS, ReachEnv

parser = argparse.ArgumentParser()
parser.add_argument("--robot", default="ur7e", choices=list(ROBOTS))
parser.add_argument("--steps", type=int, default=1_000_000)
parser.add_argument("--envs", type=int, default=4)
parser.add_argument("--seed", type=int, default=0)
args = parser.parse_args()

if __name__ == "__main__":
    run_dir = os.path.join("runs", f"{args.robot}_ppo_seed{args.seed}")
    env = make_vec_env(ReachEnv, n_envs=args.envs, seed=args.seed, vec_env_cls=SubprocVecEnv,
                       env_kwargs={"robot": args.robot})

    model = PPO(
        "MlpPolicy", env,
        n_steps=256, batch_size=512, n_epochs=10,
        learning_rate=3e-4, gamma=0.98, gae_lambda=0.95, ent_coef=0.0,
        policy_kwargs=dict(net_arch=[128, 128]),
        tensorboard_log=run_dir, seed=args.seed, verbose=1,
    )
    model.learn(total_timesteps=args.steps)
    model.save(os.path.join(run_dir, "policy"))
    print(f"saved {run_dir}/policy.zip")
