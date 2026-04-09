from __future__ import annotations

from types import SimpleNamespace

from isaacgym import gymapi

from legged_gym.utils.helpers import class_to_dict, parse_sim_params
from legged_gym.utils.task_registry import task_registry


def build_runtime_args(num_envs: int, rl_device: str, headless: bool, max_iterations: int):
    return SimpleNamespace(
        physics_engine=gymapi.SIM_PHYSX,
        device="cuda",
        use_gpu=True,
        subscenes=0,
        use_gpu_pipeline=True,
        num_threads=0,
        sim_device=rl_device,
        rl_device=rl_device,
        headless=headless,
        num_envs=num_envs,
        seed=1,
        max_iterations=max_iterations,
        play_dataset=False,
        resume=False,
        resume_path=None,
        experiment_name=None,
        run_name=None,
        load_run=None,
        checkpoint=None,
    )


def recompute_obs_dims(env_cfg):
    env_cfg.env.num_proprio_obs = 6 + env_cfg.env.num_dofs * 2 + env_cfg.env.num_actions + 3 * 5
    env_cfg.env.num_actor_obs = env_cfg.env.num_actor_history * (env_cfg.env.num_proprio_obs + env_cfg.env.num_task_obs)
    env_cfg.env.num_privileged_obs = env_cfg.env.num_proprio_obs + 3 + env_cfg.env.num_task_obs


def patch_env_cfg(task_name: str, env_cfg, mode: str, num_envs: int):
    env_cfg.env.num_envs = num_envs
    env_cfg.play_dataset = False

    if task_name == "carrybox_resume":
        return env_cfg

    if mode.startswith("sonic"):
        env_cfg.sonic.enabled = True
        env_cfg.sonic.backend = "onnx" if mode == "sonic_onnx" else "zeros"
        env_cfg.env.num_actions = int(env_cfg.sonic.upper_action_dim)
        recompute_obs_dims(env_cfg)
    elif mode == "baseline":
        env_cfg.sonic.enabled = False
        env_cfg.env.num_actions = env_cfg.env.num_dofs
        recompute_obs_dims(env_cfg)
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return env_cfg


def patch_train_cfg(train_cfg, iterations: int, save_interval: int = 2000):
    train_cfg.runner.resume = False
    train_cfg.runner.resume_path = None
    train_cfg.runner.max_iterations = iterations
    train_cfg.runner.save_interval = save_interval
    train_cfg.runner.logger = "tensorboard"
    return train_cfg


def make_env(task_name: str, env_cfg, args):
    task_class = task_registry.get_task_class(task_name)
    sim_params = parse_sim_params(args, {"sim": class_to_dict(env_cfg.sim)})
    return task_class(
        cfg=env_cfg,
        sim_params=sim_params,
        physics_engine=args.physics_engine,
        sim_device=args.sim_device,
        headless=args.headless,
    )
