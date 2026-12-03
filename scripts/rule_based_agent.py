# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to an environment with random action agent."""

"""Launch Isaac Sim Simulator first."""

import argparse
import sys

from isaaclab.app import AppLauncher

# add argparse arguments
parser = argparse.ArgumentParser(description="Random agent for Isaac Lab environments.")
parser.add_argument(
    "--disable_fabric", action="store_true", default=False, help="Disable fabric and use USD I/O operations."
)
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, help="Name of the task.")
parser.add_argument("--no_action", action="store_true", default=False, help="Do not apply actions to the robot.")
parser.add_argument(
    "--fast_physics", action="store_true",
    help="Use 32/8 solver iterations for R1Pro, R1 Lite or PiPER (default 128/128); keeps timestep and cameras unchanged.",
)
parser.add_argument(
    "--keep_failed",
    nargs="?",
    const=0,
    default=None,
    type=int,
    metavar="MIN_SCORE",
    help=(
        "Save failed episodes whose final score is at least MIN_SCORE. "
        "A bare --keep_failed is equivalent to --keep_failed 0."
    ),
)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli = parser.parse_args()

if args_cli.keep_failed is not None and not 0 <= args_cli.keep_failed <= 5:
    parser.error("--keep_failed MIN_SCORE must be an integer in the range 0..5")

print(f"args_cli: {args_cli}")
print(f"Python path: {sys.path}")

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Rest everything follows."""

import gymnasium as gym
import torch

import isaaclab_tasks
from isaaclab_tasks.utils import parse_env_cfg

import Galaxea_Lab_External.tasks
from Galaxea_Lab_External.robots.physics_profiles import use_fast_physics


def main():
    """Random actions agent with Isaac Lab environment."""
    # create environment configuration
    env_cfg = parse_env_cfg(
        args_cli.task, device=args_cli.device, num_envs=args_cli.num_envs, use_fabric=not args_cli.disable_fabric
    )
    # Keep this as an environment-level option so the default behavior of
    # saving successful episodes only is unchanged for all other entrypoints.
    env_cfg.keep_failed = args_cli.keep_failed
    if args_cli.fast_physics:
        use_fast_physics(env_cfg)
        print(f"[INFO]: {env_cfg.robot_bundle.name} fast physics: 32 position / 8 velocity solver iterations")
    # create environment
    env = gym.make(args_cli.task, cfg=env_cfg, use_action=not args_cli.no_action)

    # sample_every_n_steps = max(int(sample_period / env.step_dt), 1)
    print("env type: ", type(env))

    # print info (this is vectorized environment)
    print(f"[INFO]: Gym observation space: {env.observation_space}")
    print(f"[INFO]: Gym action space: {env.action_space}")
    # reset environment
    env.reset()
    # simulate environment
    while simulation_app.is_running():
        # run everything in inference mode
        with torch.inference_mode():
            # sample actions from -1 to 1
            actions = 2 * torch.rand(env.action_space.shape, device=env.unwrapped.device) - 1
            # apply actions
            obs, reward, terminated, truncated, info = env.step(actions)

            if bool(torch.any(terminated | truncated).item()):
                print(f"[episode] terminated={terminated.tolist()} truncated={truncated.tolist()}")
            # env.step(actions)
            # if terminated or truncated:
            #     env.reset()

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
