#!/usr/bin/env python3
"""Decoder-only validation for the integrated Sonic decoder.

This script rebuilds the Sonic decoder input from original Sonic CSV logs and
compares:

1. The original Sonic raw decoder action (logged on the next row).
2. The decoder output produced by our integrated Python-side decoder path.
3. The corresponding joint position targets `q_target`.

Why "next row"?
The Sonic runtime logs robot state first, then gathers observations, then runs
the decoder. Therefore:
  - row t contains the state / token used to compute action_t
  - row t+1 stores action_t in `action.csv`

Usage example:
  cd /home/xcp/workspace/PhysHSI-main/legged_gym
  conda run -n physhsi python legged_gym/scripts/test/validate_sonic_decoder.py \
      --log-dir /path/to/sonic/log_dir
"""

import argparse
import csv
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import torch

LOCAL_SONIC_RELEASE = Path(__file__).resolve().parents[3] / "resources" / "sonic" / "policy" / "release"

DEFAULT_DECODER_MODEL = str(LOCAL_SONIC_RELEASE / "model_decoder.onnx")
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
    parser = argparse.ArgumentParser(description="Validate the integrated Sonic decoder against original Sonic logs.")
    parser.add_argument("--log-dir", required=True, help="Path to a Sonic log directory containing token_state.csv, q.csv, action.csv, etc.")
    parser.add_argument("--decoder-model", default=DEFAULT_DECODER_MODEL, help="Path to Sonic decoder ONNX.")
    parser.add_argument("--observation-config", default=DEFAULT_OBS_CONFIG, help="Path to Sonic observation_config.yaml.")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider. Default: CPUExecutionProvider")
    parser.add_argument("--warmup-frames", type=int, default=10, help="Number of initial rows reserved for history warmup. Default: 10")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional cap on the number of compared frames.")
    parser.add_argument("--top-k", type=int, default=5, help="How many worst frames to print.")
    parser.add_argument("--save-report", default="", help="Optional path to save per-frame error report CSV.")
    parser.add_argument("--strict", action="store_true", help="Raise instead of falling back if the decoder cannot be loaded.")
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
    if data.shape[1] < 6:
        raise ValueError(f"CSV file has too few columns: {path}")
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
        raise ValueError("No common indices were found across the required Sonic log files.")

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
    """Rotate vec by quat. quat format: (w, x, y, z)."""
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


def compute_q_target_mujoco(action_isaac, default_angles_mujoco, action_scale_mujoco, isaaclab_to_mujoco):
    return default_angles_mujoco + action_isaac[:, isaaclab_to_mujoco] * action_scale_mujoco


def write_report_csv(path, rows):
    if not path:
        return
    fieldnames = [
        "input_index",
        "target_index",
        "action_mae",
        "action_rmse",
        "action_max_abs",
        "qtarget_mae",
        "qtarget_rmse",
        "qtarget_max_abs",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize_metric(name, arr):
    return (
        f"{name}: mean={arr.mean():.6f}, std={arr.std():.6f}, "
        f"max={arr.max():.6f}, p95={np.percentile(arr, 95):.6f}"
    )


def main():
    args = parse_args()
    modules = load_controller_modules()
    SonicTracker = modules["legged_gym.envs.controllers.sonic_tracker"].SonicTracker
    sonic_constants = modules["legged_gym.envs.controllers.sonic_constants"]

    common_indices, signals = align_signals(args.log_dir)

    default_angles = np.asarray(sonic_constants.SONIC_DEFAULT_ANGLES, dtype=np.float64)
    action_scale = np.asarray(sonic_constants.SONIC_ACTION_SCALE, dtype=np.float64)
    isaaclab_to_mujoco = np.asarray(sonic_constants.ISAACLAB_TO_MUJOCO, dtype=np.int64)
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
        decoder_model=args.decoder_model,
        observation_config=args.observation_config,
        decoder_provider=args.provider,
        strict_model_load=args.strict,
    )
    tracker = SonicTracker(cfg, num_envs=1, device="cpu")

    if tracker.decoder_input_dim != 994 or tracker.decoder_output_dim != 29:
        print(
            f"[warn] decoder shape is {tracker.decoder_input_dim}->{tracker.decoder_output_dim}, "
            "not the expected 994->29."
        )

    start_pos = max(args.warmup_frames - 1, tracker.history_length - 1)
    end_pos = len(common_indices) - 1  # one extra row is needed because target action is on row t+1
    if args.max_frames is not None:
        end_pos = min(end_pos, start_pos + args.max_frames)

    if end_pos <= start_pos:
        raise ValueError(
            f"Not enough aligned log rows. Need more than {start_pos + 1} rows, got {len(common_indices)}."
        )

    action_mae_list = []
    action_rmse_list = []
    action_max_list = []
    qtarget_mae_list = []
    qtarget_rmse_list = []
    qtarget_max_list = []
    report_rows = []

    print("Active Sonic observations:")
    for spec in tracker.active_obs_specs:
        print(f"  - {spec['name']}: {spec['dim']}")
    print(f"Aligned rows: {len(common_indices)}")
    print(f"Validation range: positions [{start_pos}, {end_pos}) => {end_pos - start_pos} compared frames")
    print("Note: row t input is compared to row t+1 action/q_target because Sonic logs action one cycle later.")

    for pos in range(start_pos, end_pos):
        target_pos = pos + 1
        hist_slice = slice(pos - tracker.history_length + 1, pos + 1)

        tracker.base_ang_vel_hist[0] = torch.from_numpy(signals["base_ang_vel"][hist_slice]).to(dtype=torch.float32)
        tracker.projected_gravity_hist[0] = torch.from_numpy(gravity_dir[hist_slice]).to(dtype=torch.float32)
        tracker.dof_pos_hist[0] = torch.from_numpy(body_q_isaac[hist_slice]).to(dtype=torch.float32)
        tracker.dof_vel_hist[0] = torch.from_numpy(body_dq_isaac[hist_slice]).to(dtype=torch.float32)
        tracker.last_actions_hist[0] = torch.from_numpy(logged_last_actions[hist_slice]).to(dtype=torch.float32)

        upper_action = torch.from_numpy(token_state[pos : pos + 1]).to(dtype=torch.float32)
        decoder_obs = tracker._build_decoder_observation(upper_action)
        pred_action = tracker._decode_lower_actions_onnx(decoder_obs).detach().cpu().numpy()

        ref_action = logged_last_actions[target_pos : target_pos + 1]

        pred_qtarget = compute_q_target_mujoco(pred_action, default_angles, action_scale, isaaclab_to_mujoco)
        ref_qtarget = compute_q_target_mujoco(ref_action, default_angles, action_scale, isaaclab_to_mujoco)

        action_abs = np.abs(pred_action - ref_action)
        qtarget_abs = np.abs(pred_qtarget - ref_qtarget)

        action_mae = float(action_abs.mean())
        action_rmse = float(np.sqrt(np.mean((pred_action - ref_action) ** 2)))
        action_max = float(action_abs.max())
        qtarget_mae = float(qtarget_abs.mean())
        qtarget_rmse = float(np.sqrt(np.mean((pred_qtarget - ref_qtarget) ** 2)))
        qtarget_max = float(qtarget_abs.max())

        action_mae_list.append(action_mae)
        action_rmse_list.append(action_rmse)
        action_max_list.append(action_max)
        qtarget_mae_list.append(qtarget_mae)
        qtarget_rmse_list.append(qtarget_rmse)
        qtarget_max_list.append(qtarget_max)

        report_rows.append(
            {
                "input_index": int(common_indices[pos]),
                "target_index": int(common_indices[target_pos]),
                "action_mae": action_mae,
                "action_rmse": action_rmse,
                "action_max_abs": action_max,
                "qtarget_mae": qtarget_mae,
                "qtarget_rmse": qtarget_rmse,
                "qtarget_max_abs": qtarget_max,
            }
        )

    action_mae_arr = np.asarray(action_mae_list)
    action_rmse_arr = np.asarray(action_rmse_list)
    action_max_arr = np.asarray(action_max_list)
    qtarget_mae_arr = np.asarray(qtarget_mae_list)
    qtarget_rmse_arr = np.asarray(qtarget_rmse_list)
    qtarget_max_arr = np.asarray(qtarget_max_list)

    print("\nSummary")
    print(summarize_metric("action_mae", action_mae_arr))
    print(summarize_metric("action_rmse", action_rmse_arr))
    print(summarize_metric("action_max_abs", action_max_arr))
    print(summarize_metric("qtarget_mae", qtarget_mae_arr))
    print(summarize_metric("qtarget_rmse", qtarget_rmse_arr))
    print(summarize_metric("qtarget_max_abs", qtarget_max_arr))

    top_k = min(args.top_k, len(report_rows))
    if top_k > 0:
        print(f"\nTop {top_k} worst frames by qtarget_max_abs")
        worst_rows = sorted(report_rows, key=lambda row: row["qtarget_max_abs"], reverse=True)[:top_k]
        for row in worst_rows:
            print(
                f"  input_index={row['input_index']}, target_index={row['target_index']}, "
                f"action_mae={row['action_mae']:.6f}, action_max={row['action_max_abs']:.6f}, "
                f"qtarget_mae={row['qtarget_mae']:.6f}, qtarget_max={row['qtarget_max_abs']:.6f}"
            )

    if args.save_report:
        write_report_csv(args.save_report, report_rows)
        print(f"\nSaved per-frame report to: {args.save_report}")


if __name__ == "__main__":
    main()
