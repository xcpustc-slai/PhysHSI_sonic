#!/usr/bin/env python3
"""Validate a dynamic-batch Sonic decoder against the original batch=1 model.

Validation has two parts:
1. Batch-1 equivalence: same single-sample input through both models.
2. Batch-N equivalence: stack many real decoder inputs and compare the
   dynamic-batch model output row-by-row against the original model run one
   sample at a time.
"""

import argparse
import csv
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

LOCAL_SONIC_RELEASE = Path(__file__).resolve().parents[3] / "resources" / "sonic" / "policy" / "release"

DEFAULT_ORIGINAL_MODEL = str(LOCAL_SONIC_RELEASE / "model_decoder.onnx")
DEFAULT_DYNAMIC_MODEL = str(LOCAL_SONIC_RELEASE / "model_decoder_dynamic_batch.onnx")
DEFAULT_LOG_DIR = (
    "/home/xcp/workspace/GR00T-WholeBodyControl/"
    "gear_sonic_deploy/logs/test_decoder_run"
)
DEFAULT_OBS_CONFIG = str(LOCAL_SONIC_RELEASE / "observation_config.yaml")

REQUIRED_FILES = {
    "token_state": "token_state.csv",
    "base_ang_vel": "base_ang_vel.csv",
    "base_quat": "base_quat.csv",
    "q": "q.csv",
    "dq": "dq.csv",
    "action": "action.csv",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Validate dynamic-batch Sonic decoder ONNX.")
    parser.add_argument("--log-dir", default=DEFAULT_LOG_DIR, help="Sonic log directory used to rebuild real decoder inputs.")
    parser.add_argument("--original-model", default=DEFAULT_ORIGINAL_MODEL, help="Original fixed-batch decoder ONNX.")
    parser.add_argument("--dynamic-model", default=DEFAULT_DYNAMIC_MODEL, help="Dynamic-batch decoder ONNX.")
    parser.add_argument("--observation-config", default=DEFAULT_OBS_CONFIG, help="Sonic observation config.")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider.")
    parser.add_argument("--warmup-frames", type=int, default=10, help="Initial rows reserved for history warmup.")
    parser.add_argument("--max-frames", type=int, default=512, help="Maximum number of frames to validate.")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size used for batch-N validation.")
    parser.add_argument("--save-report", default="", help="Optional CSV path for per-batch report.")
    return parser.parse_args()


def load_controller_modules():
    package_root = Path(__file__).resolve().parents[2]
    controllers_root = package_root / "envs" / "controllers"

    sys.modules.setdefault("legged_gym", types.ModuleType("legged_gym"))
    sys.modules.setdefault("legged_gym.envs", types.ModuleType("legged_gym.envs"))
    sys.modules.setdefault("legged_gym.envs.controllers", types.ModuleType("legged_gym.envs.controllers"))

    modules = {}
    for mod_name, file_name in [
        ("legged_gym.envs.controllers.sonic_constants", "sonic_constants.py"),
        ("legged_gym.envs.controllers.sonic_tracker", "sonic_tracker.py"),
    ]:
        spec = importlib.util.spec_from_file_location(mod_name, controllers_root / file_name)
        module = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = module
        spec.loader.exec_module(module)
        modules[mod_name] = module
    return modules


def load_numeric_csv(path):
    data = np.loadtxt(path, delimiter=",", skiprows=1, ndmin=2)
    indices = data[:, 0].astype(np.int64)
    values = data[:, 5:].astype(np.float64)
    return indices, values


def align_signals(log_dir):
    raw = {}
    for key, rel_path in REQUIRED_FILES.items():
        path = Path(log_dir) / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Missing required Sonic log file: {path}")
        raw[key] = load_numeric_csv(path)

    common_indices = None
    for indices, _ in raw.values():
        idx_set = set(indices.tolist())
        common_indices = idx_set if common_indices is None else (common_indices & idx_set)
    common_indices = np.array(sorted(common_indices), dtype=np.int64)
    if common_indices.size == 0:
        raise ValueError("No common indices found across required Sonic log files.")

    aligned = {}
    for key, (indices, values) in raw.items():
        index_to_row = {int(idx): row for idx, row in zip(indices.tolist(), values)}
        aligned[key] = np.stack([index_to_row[int(idx)] for idx in common_indices], axis=0)
    return common_indices, aligned


def quat_conjugate_wxyz(quat):
    quat = quat.copy()
    quat[..., 1:] *= -1.0
    return quat


def quat_rotate_wxyz(quat, vec):
    q_vec = quat[..., 1:]
    q_w = quat[..., :1]
    uv = np.cross(q_vec, vec)
    uuv = np.cross(q_vec, uv)
    return vec + 2.0 * (q_w * uv + uuv)


def compute_gravity_dir_from_base_quat(base_quat_wxyz):
    gravity_world = np.zeros((base_quat_wxyz.shape[0], 3), dtype=np.float64)
    gravity_world[:, 2] = -1.0
    inv_quat = quat_conjugate_wxyz(base_quat_wxyz)
    return quat_rotate_wxyz(inv_quat, gravity_world)


def reconstruct_body_q_isaac(q_mujoco, default_angles_mujoco, mujoco_to_isaaclab):
    return q_mujoco[:, mujoco_to_isaaclab] - default_angles_mujoco[mujoco_to_isaaclab]


def reconstruct_body_dq_isaac(dq_mujoco, mujoco_to_isaaclab):
    return dq_mujoco[:, mujoco_to_isaaclab]


def build_decoder_inputs(log_dir, observation_config, provider, warmup_frames, max_frames):
    modules = load_controller_modules()
    SonicTracker = modules["legged_gym.envs.controllers.sonic_tracker"].SonicTracker
    sonic_constants = modules["legged_gym.envs.controllers.sonic_constants"]

    common_indices, signals = align_signals(log_dir)

    default_angles = np.asarray(sonic_constants.SONIC_DEFAULT_ANGLES, dtype=np.float64)
    mujoco_to_isaaclab = np.asarray(sonic_constants.MUJOCO_TO_ISAACLAB, dtype=np.int64)

    body_q_isaac = reconstruct_body_q_isaac(signals["q"], default_angles, mujoco_to_isaaclab)
    body_dq_isaac = reconstruct_body_dq_isaac(signals["dq"], mujoco_to_isaaclab)
    gravity_dir = compute_gravity_dir_from_base_quat(signals["base_quat"])
    logged_last_actions = signals["action"]
    token_state = signals["token_state"]

    cfg = types.SimpleNamespace(
        enabled=True,
        backend="onnx",
        upper_action_dim=64,
        lower_action_dim=29,
        token_action_dim=64,
        history_length=10,
        upper_action_hold_steps=1,
        decoder_model="unused",
        observation_config=observation_config,
        decoder_provider=provider,
        strict_model_load=False,
    )
    tracker = SonicTracker(cfg, num_envs=1, device="cpu")

    start_pos = max(warmup_frames - 1, tracker.history_length - 1)
    end_pos = len(common_indices) - 1
    if max_frames is not None:
        end_pos = min(end_pos, start_pos + max_frames)
    if end_pos <= start_pos:
        raise ValueError("Not enough aligned rows to validate.")

    decoder_inputs = []
    compare_indices = []
    for pos in range(start_pos, end_pos):
        hist_slice = slice(pos - tracker.history_length + 1, pos + 1)
        tracker.base_ang_vel_hist[0] = torch.from_numpy(signals["base_ang_vel"][hist_slice]).to(dtype=torch.float32)
        tracker.projected_gravity_hist[0] = torch.from_numpy(gravity_dir[hist_slice]).to(dtype=torch.float32)
        tracker.dof_pos_hist[0] = torch.from_numpy(body_q_isaac[hist_slice]).to(dtype=torch.float32)
        tracker.dof_vel_hist[0] = torch.from_numpy(body_dq_isaac[hist_slice]).to(dtype=torch.float32)
        tracker.last_actions_hist[0] = torch.from_numpy(logged_last_actions[hist_slice]).to(dtype=torch.float32)
        upper_action = torch.from_numpy(token_state[pos : pos + 1]).to(dtype=torch.float32)
        decoder_obs = tracker._build_decoder_observation(upper_action).detach().cpu().numpy().astype(np.float32, copy=False)
        decoder_inputs.append(decoder_obs[0])
        compare_indices.append(int(common_indices[pos]))

    return np.stack(decoder_inputs, axis=0), np.asarray(compare_indices, dtype=np.int64)


def run_single(session, x):
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    return session.run([output_name], {input_name: x})[0]


def summarize(name, arr):
    return (
        f"{name}: mean={arr.mean():.8f}, std={arr.std():.8f}, "
        f"max={arr.max():.8f}, p95={np.percentile(arr, 95):.8f}"
    )


def save_report(path, rows):
    if not path:
        return
    fieldnames = ["batch_start", "batch_end", "batch_size", "mae", "rmse", "max_abs"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    decoder_inputs, indices = build_decoder_inputs(
        log_dir=args.log_dir,
        observation_config=args.observation_config,
        provider=args.provider,
        warmup_frames=args.warmup_frames,
        max_frames=args.max_frames,
    )

    providers = [args.provider]
    original = ort.InferenceSession(args.original_model, providers=providers)
    dynamic = ort.InferenceSession(args.dynamic_model, providers=providers)

    print("Original IO:", [(i.name, i.shape) for i in original.get_inputs()], "->", [(o.name, o.shape) for o in original.get_outputs()])
    print("Dynamic  IO:", [(i.name, i.shape) for i in dynamic.get_inputs()], "->", [(o.name, o.shape) for o in dynamic.get_outputs()])
    print(f"Prepared {decoder_inputs.shape[0]} real decoder inputs from logs.")

    # Part 1: batch-1 equivalence
    original_single = []
    dynamic_single = []
    for i in range(decoder_inputs.shape[0]):
        x = np.ascontiguousarray(decoder_inputs[i : i + 1])
        original_single.append(run_single(original, x))
        dynamic_single.append(run_single(dynamic, x))
    original_single = np.concatenate(original_single, axis=0)
    dynamic_single = np.concatenate(dynamic_single, axis=0)

    single_abs = np.abs(original_single - dynamic_single)
    single_mae = single_abs.mean(axis=1)
    single_rmse = np.sqrt(np.mean((original_single - dynamic_single) ** 2, axis=1))
    single_max = single_abs.max(axis=1)

    print("\nBatch-1 equivalence")
    print(summarize("action_mae", single_mae))
    print(summarize("action_rmse", single_rmse))
    print(summarize("action_max_abs", single_max))

    # Part 2: batch-N equivalence
    batch_rows = []
    batch_mae = []
    batch_rmse = []
    batch_max = []
    all_dynamic_batch = []
    for start in range(0, decoder_inputs.shape[0], args.batch_size):
        end = min(start + args.batch_size, decoder_inputs.shape[0])
        x = np.ascontiguousarray(decoder_inputs[start:end])
        y = run_single(dynamic, x)
        ref = original_single[start:end]
        all_dynamic_batch.append(y)
        abs_err = np.abs(y - ref)
        mae = float(abs_err.mean())
        rmse = float(np.sqrt(np.mean((y - ref) ** 2)))
        max_abs = float(abs_err.max())
        batch_mae.append(mae)
        batch_rmse.append(rmse)
        batch_max.append(max_abs)
        batch_rows.append(
            {
                "batch_start": int(indices[start]),
                "batch_end": int(indices[end - 1]),
                "batch_size": int(end - start),
                "mae": mae,
                "rmse": rmse,
                "max_abs": max_abs,
            }
        )
    dynamic_batch = np.concatenate(all_dynamic_batch, axis=0)

    cross_abs = np.abs(dynamic_batch - original_single)
    cross_mae = cross_abs.mean(axis=1)
    cross_rmse = np.sqrt(np.mean((dynamic_batch - original_single) ** 2, axis=1))
    cross_max = cross_abs.max(axis=1)

    print("\nBatch-N equivalence")
    print(summarize("action_mae", cross_mae))
    print(summarize("action_rmse", cross_rmse))
    print(summarize("action_max_abs", cross_max))

    save_report(args.save_report, batch_rows)
    if args.save_report:
        print(f"\nSaved batch report to: {args.save_report}")


if __name__ == "__main__":
    main()
