#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import onnx

import isaacgym  # noqa: F401

from legged_gym.envs import *  # noqa: F401,F403 - task registration side effects
from legged_gym.utils.carrybox_train_utils import (
    build_runtime_args,
    make_env,
    patch_env_cfg,
    patch_train_cfg,
)
from legged_gym.utils.helpers import class_to_dict, set_seed
from legged_gym.utils.task_registry import task_registry
from legged_gym.utils.training_runtime import get_gpu_memory_snapshot
from rsl_rl.runners import HIMOnPolicyRunner


def count_trainable_params(module) -> int:
    return sum(param.numel() for param in module.parameters() if param.requires_grad)


def count_onnx_initializers(model_path: str) -> int:
    model = onnx.load(model_path, load_external_data=False)
    return int(sum(np.prod(initializer.dims, dtype=np.int64) for initializer in model.graph.initializer))


def run_single_mode(mode: str, num_envs: int, iterations: int, rl_device: str, headless: bool) -> dict:
    task_name = "carrybox"
    env_cfg, train_cfg = task_registry.get_cfgs(task_name)
    env_cfg = copy.deepcopy(env_cfg)
    train_cfg = copy.deepcopy(train_cfg)

    runtime_args = build_runtime_args(num_envs, rl_device, headless, iterations)
    env_cfg = patch_env_cfg(task_name, env_cfg, mode, num_envs)
    train_cfg = patch_train_cfg(train_cfg, iterations)

    set_seed(env_cfg.seed)
    env = make_env(task_name, env_cfg, runtime_args)
    runner = HIMOnPolicyRunner(
        env,
        class_to_dict(train_cfg),
        log_dir=None,
        device=rl_device,
    )

    actor_critic_params = count_trainable_params(runner.alg.actor_critic)
    amp_params = count_trainable_params(runner.alg.amp)
    sonic_decoder_params = 0
    if getattr(env_cfg.sonic, "enabled", False) and getattr(env_cfg.sonic, "backend", "") == "onnx":
        sonic_decoder_params = count_onnx_initializers(env_cfg.sonic.decoder_model)

    gpu_memory_before = get_gpu_memory_snapshot(rl_device)
    runner.learn(num_learning_iterations=iterations, init_at_random_ep_len=False)

    return {
        "mode": mode,
        "num_envs": env.num_envs,
        "iterations": iterations,
        "num_obs": env.num_obs,
        "num_privileged_obs": env.num_privileged_obs,
        "num_actions": env.num_actions,
        "actor_critic_trainable_params": actor_critic_params,
        "amp_trainable_params": amp_params,
        "total_trainable_params": actor_critic_params + amp_params,
        "sonic_decoder_frozen_params": sonic_decoder_params,
        "total_runtime_params": actor_critic_params + amp_params + sonic_decoder_params,
        "gpu_memory_before": gpu_memory_before,
        "fps": runner.last_fps,
        "collection_time_s": runner.last_collection_time,
        "learning_time_s": runner.last_learn_time,
        "iteration_time_s": runner.last_iteration_time,
    }


def _require_result(stdout: str) -> dict:
    for line in stdout.splitlines()[::-1]:
        if line.startswith("RESULT_JSON:"):
            return json.loads(line.split("RESULT_JSON:", 1)[1].strip())
    raise RuntimeError(f"Failed to parse RESULT_JSON from subprocess output:\n{stdout}")


def run_driver(num_envs: int, iterations: int, rl_device: str, headless: bool, output_json: Path | None):
    script_path = Path(__file__).resolve()
    results = {}
    for mode in ("baseline", "sonic_onnx"):
        cmd = [
            sys.executable,
            str(script_path),
            "--single-mode",
            mode,
            "--num-envs",
            str(num_envs),
            "--iterations",
            str(iterations),
            "--rl-device",
            rl_device,
        ]
        if headless:
            cmd.append("--headless")

        proc = subprocess.run(
            cmd,
            cwd=str(Path(__file__).resolve().parents[4]),
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Mode {mode} failed with exit code {proc.returncode}\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        print(proc.stdout)
        results[mode] = _require_result(proc.stdout)

    baseline = results["baseline"]
    sonic = results["sonic_onnx"]
    comparison = {
        "baseline": baseline,
        "sonic": sonic,
        "delta": {
            "trainable_params_abs": sonic["total_trainable_params"] - baseline["total_trainable_params"],
            "trainable_params_pct": (
                (sonic["total_trainable_params"] / baseline["total_trainable_params"] - 1.0) * 100.0
            ),
            "runtime_params_abs": sonic["total_runtime_params"] - baseline["total_runtime_params"],
            "runtime_params_pct": (
                (sonic["total_runtime_params"] / baseline["total_runtime_params"] - 1.0) * 100.0
            ),
            "collection_time_abs_s": sonic["collection_time_s"] - baseline["collection_time_s"],
            "collection_time_pct": (
                (sonic["collection_time_s"] / baseline["collection_time_s"] - 1.0) * 100.0
            ),
            "iteration_time_abs_s": sonic["iteration_time_s"] - baseline["iteration_time_s"],
            "iteration_time_pct": (
                (sonic["iteration_time_s"] / baseline["iteration_time_s"] - 1.0) * 100.0
            ),
            "fps_abs": sonic["fps"] - baseline["fps"],
            "fps_pct": ((sonic["fps"] / baseline["fps"] - 1.0) * 100.0),
        },
        "setup": {
            "num_envs": num_envs,
            "iterations": iterations,
            "rl_device": rl_device,
            "headless": headless,
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(comparison, indent=2), encoding="utf-8")
    print("RESULT_JSON:", json.dumps(comparison))


def main():
    parser = argparse.ArgumentParser(description="Compare carrybox baseline and sonic training modes.")
    parser.add_argument("--single-mode", choices=["baseline", "sonic_onnx"])
    parser.add_argument("--num-envs", type=int, default=1000)
    parser.add_argument("--iterations", type=int, default=1)
    parser.add_argument("--rl-device", default="cuda:0")
    parser.add_argument("--headless", action="store_true", default=True)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=Path("/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/carrybox_mode_comparison.json"),
    )
    args = parser.parse_args()

    if args.single_mode is not None:
        result = run_single_mode(args.single_mode, args.num_envs, args.iterations, args.rl_device, args.headless)
        print("RESULT_JSON:", json.dumps(result))
        return

    run_driver(args.num_envs, args.iterations, args.rl_device, args.headless, args.output_json)


if __name__ == "__main__":
    main()
