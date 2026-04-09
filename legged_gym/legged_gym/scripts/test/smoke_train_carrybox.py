#!/usr/bin/env python3
"""Small smoke runner for carrybox variants.

This script exists because the current registered task configs are not all
directly trainable:

- `carrybox` enables Sonic by default but still keeps `env.num_actions = 29`
  in the checked-in config, so env construction fails before training starts.
- `carrybox_resume` can build the env, but its runner config sets
  `resume = True` with `resume_path = None`, so runner creation fails.

The script applies the minimum config fixes in-memory, then runs a short PPO
smoke test so we can verify the end-to-end training path before touching the
main configs.
"""

from __future__ import annotations

import argparse
import copy
from pathlib import Path

import isaacgym  # noqa: F401

from legged_gym.envs import *  # noqa: F401,F403 - registers tasks
from legged_gym.utils.carrybox_train_utils import (
    build_runtime_args,
    make_env,
    patch_env_cfg,
    patch_train_cfg,
)
from legged_gym.utils.helpers import class_to_dict, set_seed
from legged_gym.utils.task_registry import task_registry
from rsl_rl.runners import HIMOnPolicyRunner


def main():
    parser = argparse.ArgumentParser(description="Smoke-test carrybox training variants.")
    # parser.add_argument("--mode", choices=["baseline", "sonic_zeros", "sonic_onnx", "resume_fixed"], default="sonic_onnx")
    parser.add_argument("--mode", choices=["baseline", "sonic_zeros", "sonic_onnx", "resume_fixed"], default="baseline")
    
    parser.add_argument("--num-envs", type=int, default=1000)
    parser.add_argument("--iterations", type=int, default=10000)
    parser.add_argument("--rl-device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument(
        "--log-dir",
        default=None,
        help="Optional exact directory used by the runner. Defaults to legged_gym/logs/sonic/<timestamp_mode_env_iteration>.",
    )
    args = parser.parse_args()

    task_name = "carrybox_resume" if args.mode == "resume_fixed" else "carrybox"
    env_cfg, train_cfg = task_registry.get_cfgs(task_name)
    env_cfg = copy.deepcopy(env_cfg)
    train_cfg = copy.deepcopy(train_cfg)

    build = build_runtime_args(args.num_envs, args.rl_device, args.headless, args.iterations)
    env_cfg = patch_env_cfg(task_name, env_cfg, "baseline" if args.mode == "resume_fixed" else args.mode, args.num_envs)
    train_cfg = patch_train_cfg(train_cfg, args.iterations)

    set_seed(env_cfg.seed)
    env = make_env(task_name, env_cfg, build)
    if args.log_dir is None:
        runner, train_cfg = task_registry.make_alg_runner(
            env=env,
            name=task_name,
            args=build,
            train_cfg=train_cfg,
            log_root="sonic",
        )
    else:
        log_dir = Path(args.log_dir).resolve()
        log_dir.mkdir(parents=True, exist_ok=True)
        runner = HIMOnPolicyRunner(
            env,
            class_to_dict(train_cfg),
            log_dir=str(log_dir),
            device=args.rl_device,
        )

    print("Smoke config:")
    print(f"  task={task_name}")
    print(f"  mode={args.mode}")
    print(f"  num_envs={env.num_envs}")
    print(f"  num_actions={env.num_actions}")
    print(f"  num_obs={env.num_obs}")
    print(f"  num_privileged_obs={env.num_privileged_obs}")
    print(f"  num_amp_obs={env.num_amp_obs}")
    print(f"  sonic_enabled={getattr(env_cfg.sonic, 'enabled', False) if hasattr(env_cfg, 'sonic') else False}")
    if hasattr(env_cfg, "sonic"):
        print(f"  sonic_backend={env_cfg.sonic.backend}")
    print(f"  log_dir={runner.log_dir}")

    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)


if __name__ == "__main__":
    main()
