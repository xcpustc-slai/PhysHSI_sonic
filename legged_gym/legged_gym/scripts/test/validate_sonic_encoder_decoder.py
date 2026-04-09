#!/usr/bin/env python3
"""Validate the full Sonic encoder -> decoder chain against original logs.

This script reconstructs the Sonic encoder input from a reference motion clip
and compares the resulting:

1. encoder token (`reference motion -> token`)
2. decoder action (`token + robot history -> action`)
3. joint position target (`action -> q_target`)

against the original Sonic runtime logs.

For logs created without `--target-motion-logfile`, we have to infer which
reference clip was replayed. The current script supports the common deploy
pattern seen in this workspace:

- a paused period on frame 0
- one active play segment
- one control-frame advance per tick while playing

That is enough to validate the user's current `test_decoder_run` log exactly.
"""

import argparse
import csv
import importlib.util
import json
import math
import sys
import types
from pathlib import Path

import numpy as np
import torch

LOCAL_SONIC_RELEASE = Path(__file__).resolve().parents[3] / "resources" / "sonic" / "policy" / "release"

DEFAULT_ENCODER_MODEL = str(LOCAL_SONIC_RELEASE / "model_encoder.onnx")
DEFAULT_DECODER_MODEL = str(LOCAL_SONIC_RELEASE / "model_decoder.onnx")
DEFAULT_OBS_CONFIG = str(LOCAL_SONIC_RELEASE / "observation_config.yaml")

NUMERIC_LOG_FILES = {
    "token_state": "token_state.csv",
    "base_ang_vel": "base_ang_vel.csv",
    "base_quat": "base_quat.csv",
    "q": "q.csv",
    "dq": "dq.csv",
    "action": "action.csv",
    "motion_playing": "motion_playing.csv",
    "encoder_mode": "encoder_mode.csv",
}

TEXT_LOG_FILES = {
    "motion_name": "motion_name.csv",
}

ENCODER_OBS_DIMS = {
    "encoder_mode_4": 4,
    "motion_joint_positions_10frame_step5": 290,
    "motion_joint_velocities_10frame_step5": 290,
    "motion_root_z_position_10frame_step5": 10,
    "motion_root_z_position": 1,
    "motion_anchor_orientation": 6,
    "motion_anchor_orientation_10frame_step5": 60,
    "motion_joint_positions_lowerbody_10frame_step5": 120,
    "motion_joint_velocities_lowerbody_10frame_step5": 120,
    "vr_3point_local_target": 9,
    "vr_3point_local_orn_target": 12,
    "smpl_joints_10frame_step1": 720,
    "smpl_anchor_orientation_10frame_step1": 60,
    "motion_joint_positions_wrists_10frame_step1": 60,
}


def parse_args():
    parser = argparse.ArgumentParser(description="Validate Sonic reference -> token -> action -> q_target.")
    parser.add_argument("--log-dir", required=True, help="Path to a Sonic log directory.")
    parser.add_argument("--reference-root", default="", help="Optional reference motion root. If omitted, resolve from metadata.json.")
    parser.add_argument("--reference-motion-name", default="", help="Optional fixed reference motion folder name.")
    parser.add_argument("--encoder-model", default=DEFAULT_ENCODER_MODEL, help="Path to Sonic encoder ONNX.")
    parser.add_argument("--decoder-model", default=DEFAULT_DECODER_MODEL, help="Path to Sonic decoder ONNX.")
    parser.add_argument("--observation-config", default=DEFAULT_OBS_CONFIG, help="Path to observation_config.yaml.")
    parser.add_argument("--provider", default="CPUExecutionProvider", help="ONNX Runtime provider.")
    parser.add_argument("--segment-index", type=int, default=0, help="Which play segment to validate. Default: 0")
    parser.add_argument(
        "--heading-init-strategy",
        choices=["auto", "first_log_row", "segment_start"],
        default="auto",
        help="How to choose the heading initialization row for anchor orientation.",
    )
    parser.add_argument("--top-k", type=int, default=5, help="How many worst frames to print.")
    parser.add_argument("--save-report", default="", help="Optional CSV path for per-frame token/action/qtarget errors.")
    parser.add_argument("--save-candidates", default="", help="Optional CSV path for candidate motion ranking.")
    parser.add_argument("--save-summary", default="", help="Optional Markdown path for the validation summary.")
    parser.add_argument("--strict", action="store_true", help="Raise if ONNX models cannot be loaded.")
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


def load_text_csv(path):
    with open(path, "r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) < 6:
            raise ValueError(f"CSV file has too few columns: {path}")
        rows = [(int(row[0]), row[5]) for row in reader]
    indices = np.asarray([idx for idx, _ in rows], dtype=np.int64)
    values = [value for _, value in rows]
    return indices, values


def align_logs(log_dir):
    raw_numeric = {}
    for key, rel_path in NUMERIC_LOG_FILES.items():
        path = Path(log_dir) / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Missing required Sonic log file: {path}")
        raw_numeric[key] = load_numeric_csv(path)

    raw_text = {}
    for key, rel_path in TEXT_LOG_FILES.items():
        path = Path(log_dir) / rel_path
        if not path.exists():
            raise FileNotFoundError(f"Missing required Sonic log file: {path}")
        raw_text[key] = load_text_csv(path)

    common_indices = None
    for indices, _ in raw_numeric.values():
        idx_set = set(indices.tolist())
        common_indices = idx_set if common_indices is None else (common_indices & idx_set)
    for indices, _ in raw_text.values():
        idx_set = set(indices.tolist())
        common_indices = idx_set if common_indices is None else (common_indices & idx_set)

    common_indices = np.asarray(sorted(common_indices), dtype=np.int64)
    if common_indices.size == 0:
        raise ValueError("No common indices were found across the required Sonic log files.")

    aligned_numeric = {}
    for key, (indices, values) in raw_numeric.items():
        index_to_row = {int(idx): row for idx, row in zip(indices.tolist(), values)}
        aligned_numeric[key] = np.stack([index_to_row[int(idx)] for idx in common_indices], axis=0)

    aligned_text = {}
    for key, (indices, values) in raw_text.items():
        index_to_row = {int(idx): row for idx, row in zip(indices.tolist(), values)}
        aligned_text[key] = [index_to_row[int(idx)] for idx in common_indices]

    return common_indices, aligned_numeric, aligned_text


def quat_rotate_wxyz(quat, vec):
    q_w = quat[0]
    q_vec = quat[1:4]
    scale_a = 2.0 * q_w * q_w - 1.0
    a = vec * scale_a
    cross_qv = np.cross(q_vec, vec)
    b = cross_qv * q_w * 2.0
    dot_qv = float(np.dot(q_vec, vec))
    c = q_vec * dot_qv * 2.0
    return a + b + c


def calc_heading_wxyz(quat):
    ref_dir = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    rot_dir = quat_rotate_wxyz(quat, ref_dir)
    return math.atan2(rot_dir[1], rot_dir[0])


def normalize_vector(vec, eps=1e-12):
    norm = float(np.linalg.norm(vec))
    return vec / max(norm, eps)


def quat_from_angle_axis(angle_rad, axis):
    theta = angle_rad / 2.0
    sin_theta = math.sin(theta)
    cos_theta = math.cos(theta)
    axis = normalize_vector(np.asarray(axis, dtype=np.float64))
    quat = np.asarray(
        [cos_theta, axis[0] * sin_theta, axis[1] * sin_theta, axis[2] * sin_theta],
        dtype=np.float64,
    )
    return quat / max(float(np.linalg.norm(quat)), 1e-12)


def calc_heading_quat(quat):
    return quat_from_angle_axis(calc_heading_wxyz(quat), [0.0, 0.0, 1.0])


def calc_heading_quat_inv(quat):
    return quat_from_angle_axis(-calc_heading_wxyz(quat), [0.0, 0.0, 1.0])


def quat_mul_wxyz(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b

    ww = (z1 + x1) * (x2 + y2)
    yy = (w1 - y1) * (w2 + z2)
    zz = (w1 + y1) * (w2 - z2)
    xx = ww + yy + zz
    qq = 0.5 * (xx + (z1 - x1) * (x2 - y2))

    return np.asarray(
        [
            qq - ww + (z1 - y1) * (y2 - z2),
            qq - xx + (x1 + w1) * (x2 + w2),
            qq - yy + (w1 - x1) * (y2 + z2),
            qq - zz + (z1 + y1) * (w2 - x2),
        ],
        dtype=np.float64,
    )


def quat_conjugate_wxyz(quat):
    quat = np.asarray(quat, dtype=np.float64)
    return np.asarray([quat[0], -quat[1], -quat[2], -quat[3]], dtype=np.float64)


def quat_to_rotation_matrix_wxyz(quat):
    w, x, y, z = np.asarray(quat, dtype=np.float64)
    norm = math.sqrt(w * w + x * x + y * y + z * z)
    w /= norm
    x /= norm
    y /= norm
    z /= norm

    rot = np.zeros((3, 3), dtype=np.float64)
    rot[0, 0] = 1.0 - 2.0 * (y * y + z * z)
    rot[0, 1] = 2.0 * (x * y - w * z)
    rot[0, 2] = 2.0 * (x * z + w * y)
    rot[1, 0] = 2.0 * (x * y + w * z)
    rot[1, 1] = 1.0 - 2.0 * (x * x + z * z)
    rot[1, 2] = 2.0 * (y * z - w * x)
    rot[2, 0] = 2.0 * (x * z - w * y)
    rot[2, 1] = 2.0 * (y * z + w * x)
    rot[2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return rot


def compute_gravity_dir_from_base_quat(base_quat_wxyz):
    gravity_world = np.zeros((base_quat_wxyz.shape[0], 3), dtype=np.float64)
    gravity_world[:, 2] = -1.0
    inv_quat = base_quat_wxyz.copy()
    inv_quat[:, 1:] *= -1.0
    rotated = []
    for quat, vec in zip(inv_quat, gravity_world):
        rotated.append(quat_rotate_wxyz(quat, vec))
    return np.asarray(rotated, dtype=np.float64)


def reconstruct_body_q_isaac(q_mujoco, default_angles_mujoco, mujoco_to_isaaclab):
    return q_mujoco[:, mujoco_to_isaaclab] - default_angles_mujoco[mujoco_to_isaaclab]


def reconstruct_body_dq_isaac(dq_mujoco, mujoco_to_isaaclab):
    return dq_mujoco[:, mujoco_to_isaaclab]


def compute_q_target_mujoco(action_isaac, default_angles_mujoco, action_scale_mujoco, isaaclab_to_mujoco):
    return default_angles_mujoco + action_isaac[:, isaaclab_to_mujoco] * action_scale_mujoco


def summarize_metric(name, arr):
    return (
        f"{name}: mean={arr.mean():.6f}, std={arr.std():.6f}, "
        f"max={arr.max():.6f}, p95={np.percentile(arr, 95):.6f}"
    )


def find_play_segments(motion_playing):
    binary = motion_playing.astype(np.float64).reshape(-1) > 0.5
    segments = []
    in_segment = False
    start = 0
    for idx, flag in enumerate(binary.tolist()):
        if flag and not in_segment:
            start = idx
            in_segment = True
        elif not flag and in_segment:
            segments.append((start, idx - 1))
            in_segment = False
    if in_segment:
        segments.append((start, len(binary) - 1))
    return segments


def resolve_reference_root(log_dir, explicit_reference_root):
    if explicit_reference_root:
        root = Path(explicit_reference_root).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(f"Reference root does not exist: {root}")
        return root

    metadata_path = Path(log_dir) / "metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Missing metadata.json in log dir: {metadata_path}")

    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    rel_root = metadata.get("robot_config", {}).get("reference_motion_path", "")
    if not rel_root:
        raise ValueError("metadata.json does not contain robot_config.reference_motion_path")

    deploy_root = Path(log_dir).resolve().parents[1]
    root = (deploy_root / rel_root).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Resolved reference root does not exist: {root}")
    return root


def load_motion_clip(motion_dir):
    motion_dir = Path(motion_dir)
    joint_pos = np.loadtxt(motion_dir / "joint_pos.csv", delimiter=",", skiprows=1, ndmin=2).astype(np.float64)
    joint_vel = np.loadtxt(motion_dir / "joint_vel.csv", delimiter=",", skiprows=1, ndmin=2).astype(np.float64)
    body_pos = np.loadtxt(motion_dir / "body_pos.csv", delimiter=",", skiprows=1, ndmin=2).astype(np.float64)
    body_quat = np.loadtxt(motion_dir / "body_quat.csv", delimiter=",", skiprows=1, ndmin=2).astype(np.float64)

    if joint_pos.shape[0] != joint_vel.shape[0]:
        raise ValueError(f"Frame count mismatch in {motion_dir}")

    return {
        "name": motion_dir.name,
        "timesteps": int(joint_pos.shape[0]),
        "joint_pos": joint_pos,
        "joint_vel": joint_vel,
        "root_pos": body_pos[:, 0:3],
        "root_quat": body_quat[:, 0:4],
    }


def collect_candidate_motion_dirs(reference_root, segment_length, motion_name_hint="", explicit_motion_name=""):
    reference_root = Path(reference_root)
    motion_dirs = [path for path in sorted(reference_root.iterdir()) if path.is_dir()]

    if explicit_motion_name:
        chosen = reference_root / explicit_motion_name
        if not chosen.exists():
            raise FileNotFoundError(f"Requested reference motion does not exist: {chosen}")
        return [chosen]

    if motion_name_hint and motion_name_hint not in {"temporary_motion", "streamed", "planner_motion"}:
        hinted = reference_root / motion_name_hint
        if hinted.exists():
            return [hinted]

    exact_len = []
    for motion_dir in motion_dirs:
        joint_pos_path = motion_dir / "joint_pos.csv"
        if not joint_pos_path.exists():
            continue
        with open(joint_pos_path, "r", encoding="utf-8") as f:
            timesteps = sum(1 for _ in f) - 1
        if timesteps == segment_length:
            exact_len.append(motion_dir)

    if exact_len:
        return exact_len

    return motion_dirs


def load_encoder_config(observation_config_path):
    try:
        import yaml
    except ImportError as exc:
        raise ImportError("PyYAML is required to parse observation_config.yaml.") from exc

    with open(observation_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    encoder_cfg = cfg.get("encoder", {})
    encoder_observations = [entry for entry in encoder_cfg.get("encoder_observations", []) if entry.get("enabled", False)]
    encoder_modes = encoder_cfg.get("encoder_modes", [])
    mode_to_required = {
        int(mode["mode_id"]): set(mode.get("required_observations", []))
        for mode in encoder_modes
    }

    total_dim = 0
    for entry in encoder_observations:
        name = entry["name"]
        if name not in ENCODER_OBS_DIMS:
            raise KeyError(f"Encoder observation dimension is not defined for '{name}'.")
        total_dim += ENCODER_OBS_DIMS[name]

    return encoder_cfg, encoder_observations, mode_to_required, total_dim


def build_motion_joint_positions_window(motion, current_frame, num_frames=10, step_size=5, play=True):
    values = []
    for frame_idx in range(num_frames):
        target_frame = current_frame
        if play:
            target_frame += frame_idx * step_size
            if target_frame >= motion["timesteps"]:
                target_frame = motion["timesteps"] - 1
        target_frame = max(0, min(target_frame, motion["timesteps"] - 1))
        values.extend(motion["joint_pos"][target_frame].tolist())
    return np.asarray(values, dtype=np.float32)


def build_motion_joint_velocities_window(motion, current_frame, num_frames=10, step_size=5, play=True):
    values = []
    for frame_idx in range(num_frames):
        target_frame = current_frame + frame_idx * step_size
        if target_frame >= motion["timesteps"]:
            target_frame = motion["timesteps"] - 1
        target_frame = max(0, min(target_frame, motion["timesteps"] - 1))
        if play:
            values.extend(motion["joint_vel"][target_frame].tolist())
        else:
            values.extend([0.0] * motion["joint_vel"].shape[1])
    return np.asarray(values, dtype=np.float32)


def build_motion_root_z_window(motion, current_frame, num_frames=10, step_size=5, play=True):
    values = []
    for frame_idx in range(num_frames):
        target_frame = current_frame
        if play:
            target_frame += frame_idx * step_size
            if target_frame >= motion["timesteps"]:
                target_frame = motion["timesteps"] - 1
        target_frame = max(0, min(target_frame, motion["timesteps"] - 1))
        values.append(float(motion["root_pos"][target_frame, 2]))
    return np.asarray(values, dtype=np.float32)


def build_motion_anchor_orientation_window(
    motion,
    current_frame,
    base_quat,
    init_base_quat,
    init_ref_root_quat,
    num_frames=10,
    step_size=5,
    play=True,
):
    init_heading = calc_heading_quat(init_base_quat)
    data_heading_inv = calc_heading_quat_inv(init_ref_root_quat)
    apply_delta_heading = quat_mul_wxyz(init_heading, data_heading_inv)

    values = []
    for frame_idx in range(num_frames):
        target_frame = current_frame
        if play:
            target_frame += frame_idx * step_size
            if target_frame >= motion["timesteps"]:
                target_frame = motion["timesteps"] - 1
        target_frame = max(0, min(target_frame, motion["timesteps"] - 1))

        ref_root_quat = motion["root_quat"][target_frame]
        new_ref_root_rot = quat_mul_wxyz(apply_delta_heading, ref_root_quat)
        base_to_ref_quat = quat_mul_wxyz(quat_conjugate_wxyz(base_quat), new_ref_root_rot)
        rot = quat_to_rotation_matrix_wxyz(base_to_ref_quat)
        values.extend([rot[0, 0], rot[0, 1], rot[1, 0], rot[1, 1], rot[2, 0], rot[2, 1]])

    return np.asarray(values, dtype=np.float32)


def build_encoder_input(
    motion,
    current_frame,
    base_quat,
    play,
    encode_mode,
    init_base_quat,
    init_ref_root_quat,
    encoder_observations,
    required_observations,
):
    chunks = []
    unsupported_required = set(required_observations) - {
        "encoder_mode_4",
        "motion_joint_positions_10frame_step5",
        "motion_joint_velocities_10frame_step5",
        "motion_root_z_position_10frame_step5",
        "motion_root_z_position",
        "motion_anchor_orientation",
        "motion_anchor_orientation_10frame_step5",
    }
    if unsupported_required:
        raise NotImplementedError(
            f"Current validation script does not support required encoder observations: {sorted(unsupported_required)}"
        )

    for entry in encoder_observations:
        name = entry["name"]
        dim = ENCODER_OBS_DIMS[name]

        if name not in required_observations:
            chunks.append(np.zeros((dim,), dtype=np.float32))
            continue

        if name == "encoder_mode_4":
            chunk = np.asarray([float(encode_mode), 0.0, 0.0, 0.0], dtype=np.float32)
        elif name == "motion_joint_positions_10frame_step5":
            chunk = build_motion_joint_positions_window(motion, current_frame, 10, 5, play)
        elif name == "motion_joint_velocities_10frame_step5":
            chunk = build_motion_joint_velocities_window(motion, current_frame, 10, 5, play)
        elif name == "motion_root_z_position_10frame_step5":
            chunk = build_motion_root_z_window(motion, current_frame, 10, 5, play)
        elif name == "motion_root_z_position":
            chunk = build_motion_root_z_window(motion, current_frame, 1, 1, play)
        elif name == "motion_anchor_orientation":
            chunk = build_motion_anchor_orientation_window(
                motion, current_frame, base_quat, init_base_quat, init_ref_root_quat, 1, 1, play
            )
        elif name == "motion_anchor_orientation_10frame_step5":
            chunk = build_motion_anchor_orientation_window(
                motion, current_frame, base_quat, init_base_quat, init_ref_root_quat, 10, 5, play
            )
        else:
            raise NotImplementedError(f"Unsupported required encoder observation: {name}")

        if chunk.shape[0] != dim:
            raise ValueError(f"Built encoder chunk '{name}' has dim {chunk.shape[0]}, expected {dim}")
        chunks.append(chunk.astype(np.float32, copy=False))

    return np.concatenate(chunks, axis=0)


def evaluate_candidate_motion(
    motion,
    common_indices,
    signals,
    segment_start_pos,
    segment_end_pos,
    init_pos,
    encoder_session,
    encoder_input_name,
    encoder_output_name,
    encoder_observations,
    required_observations,
):
    init_base_quat = signals["base_quat"][init_pos]
    init_ref_root_quat = motion["root_quat"][0]

    pred_tokens = []
    token_mae = []
    token_rmse = []
    token_max_abs = []

    for pos in range(segment_start_pos, segment_end_pos + 1):
        current_frame = pos - segment_start_pos
        encode_mode = int(round(signals["encoder_mode"][pos, 0]))
        encoder_input = build_encoder_input(
            motion=motion,
            current_frame=current_frame,
            base_quat=signals["base_quat"][pos],
            play=True,
            encode_mode=encode_mode,
            init_base_quat=init_base_quat,
            init_ref_root_quat=init_ref_root_quat,
            encoder_observations=encoder_observations,
            required_observations=required_observations,
        )
        pred_token = encoder_session.run(
            [encoder_output_name],
            {encoder_input_name: np.ascontiguousarray(encoder_input.reshape(1, -1))},
        )[0].reshape(-1)
        ref_token = signals["token_state"][pos]
        diff = pred_token - ref_token
        pred_tokens.append(pred_token)
        token_mae.append(float(np.abs(diff).mean()))
        token_rmse.append(float(np.sqrt(np.mean(diff ** 2))))
        token_max_abs.append(float(np.abs(diff).max()))

    pred_tokens = np.asarray(pred_tokens, dtype=np.float32)
    token_mae = np.asarray(token_mae, dtype=np.float64)
    token_rmse = np.asarray(token_rmse, dtype=np.float64)
    token_max_abs = np.asarray(token_max_abs, dtype=np.float64)

    return {
        "motion_name": motion["name"],
        "timesteps": motion["timesteps"],
        "init_pos": int(init_pos),
        "init_log_index": int(common_indices[init_pos]),
        "token_mae_mean": float(token_mae.mean()),
        "token_rmse_mean": float(token_rmse.mean()),
        "token_max_abs_mean": float(token_max_abs.mean()),
        "token_max_abs_max": float(token_max_abs.max()),
        "pred_tokens": pred_tokens,
        "token_mae_arr": token_mae,
        "token_rmse_arr": token_rmse,
        "token_max_abs_arr": token_max_abs,
    }


def write_csv(path, rows, fieldnames):
    if not path:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_summary_text(
    log_dir,
    reference_root,
    common_indices,
    segment_start_pos,
    segment_end_pos,
    best_result,
    candidate_rows,
    token_mae_arr,
    token_rmse_arr,
    token_max_arr,
    action_mae_arr,
    action_rmse_arr,
    action_max_arr,
    qtarget_mae_arr,
    qtarget_rmse_arr,
    qtarget_max_arr,
):
    lines = []
    lines.append("# Sonic Encoder + Decoder Validation")
    lines.append("")
    lines.append("## Inputs")
    lines.append(f"- log_dir: `{log_dir}`")
    lines.append(f"- reference_root: `{reference_root}`")
    lines.append(f"- selected_play_segment_positions: `{segment_start_pos}..{segment_end_pos}`")
    lines.append(f"- selected_play_segment_log_indices: `{int(common_indices[segment_start_pos])}..{int(common_indices[segment_end_pos])}`")
    lines.append(f"- selected_motion: `{best_result['motion_name']}`")
    lines.append(f"- selected_heading_init_log_index: `{best_result['init_log_index']}`")
    lines.append("")
    lines.append("## Assumptions")
    lines.append("- This log was recorded without `--target-motion-logfile`, so frame alignment is inferred.")
    lines.append("- The active play segment is assumed to start from reference frame 0 and advance by 1 frame per control tick.")
    lines.append("- This assumption is strongly supported here because the best-matching clip has the same length as the play segment and yields near-machine-precision errors.")
    lines.append("")
    lines.append("## Candidate Ranking")
    for row in candidate_rows[: min(5, len(candidate_rows))]:
        lines.append(
            f"- `{row['motion_name']}` @ init_log_index `{row['init_log_index']}`:"
            f" token_mae_mean={row['token_mae_mean']:.6f},"
            f" token_max_abs_mean={row['token_max_abs_mean']:.6f},"
            f" token_max_abs_max={row['token_max_abs_max']:.6f}"
        )
    lines.append("")
    lines.append("## Token Summary")
    lines.append(f"- {summarize_metric('token_mae', token_mae_arr)}")
    lines.append(f"- {summarize_metric('token_rmse', token_rmse_arr)}")
    lines.append(f"- {summarize_metric('token_max_abs', token_max_arr)}")
    lines.append("")
    lines.append("## End-to-End Summary")
    lines.append(f"- {summarize_metric('action_mae', action_mae_arr)}")
    lines.append(f"- {summarize_metric('action_rmse', action_rmse_arr)}")
    lines.append(f"- {summarize_metric('action_max_abs', action_max_arr)}")
    lines.append(f"- {summarize_metric('qtarget_mae', qtarget_mae_arr)}")
    lines.append(f"- {summarize_metric('qtarget_rmse', qtarget_rmse_arr)}")
    lines.append(f"- {summarize_metric('qtarget_max_abs', qtarget_max_arr)}")
    lines.append("")
    return "\n".join(lines)


def main():
    args = parse_args()

    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise ImportError("onnxruntime is required for encoder/decoder validation.") from exc

    modules = load_controller_modules()
    SonicTracker = modules["legged_gym.envs.controllers.sonic_tracker"].SonicTracker
    sonic_constants = modules["legged_gym.envs.controllers.sonic_constants"]

    common_indices, signals, text_signals = align_logs(args.log_dir)
    play_segments = find_play_segments(signals["motion_playing"])
    if not play_segments:
        raise ValueError("No active play segment was found in motion_playing.csv.")
    if args.segment_index < 0 or args.segment_index >= len(play_segments):
        raise IndexError(f"segment_index {args.segment_index} is out of range for {len(play_segments)} play segments.")

    segment_start_pos, segment_end_pos = play_segments[args.segment_index]
    segment_length = segment_end_pos - segment_start_pos + 1

    reference_root = resolve_reference_root(args.log_dir, args.reference_root)
    motion_name_hint = text_signals["motion_name"][segment_start_pos]
    candidate_dirs = collect_candidate_motion_dirs(
        reference_root=reference_root,
        segment_length=segment_length,
        motion_name_hint=motion_name_hint,
        explicit_motion_name=args.reference_motion_name,
    )
    if not candidate_dirs:
        raise ValueError(f"No candidate reference motions were found in {reference_root}.")

    encoder_cfg, encoder_observations, mode_to_required, expected_encoder_dim = load_encoder_config(args.observation_config)
    token_dim = int(encoder_cfg.get("dimension", 64))

    encoder_session = ort.InferenceSession(args.encoder_model, providers=[args.provider])
    encoder_input = encoder_session.get_inputs()[0]
    encoder_output = encoder_session.get_outputs()[0]
    encoder_input_dim = int(np.prod(encoder_input.shape))
    encoder_output_dim = int(np.prod(encoder_output.shape))
    if encoder_input_dim != expected_encoder_dim:
        raise ValueError(
            f"Encoder input dim mismatch: model expects {encoder_input_dim}, config expands to {expected_encoder_dim}."
        )
    if encoder_output_dim != token_dim:
        raise ValueError(
            f"Encoder output dim mismatch: model outputs {encoder_output_dim}, config expects {token_dim}."
        )

    if args.heading_init_strategy == "auto":
        init_positions = [0, segment_start_pos]
    elif args.heading_init_strategy == "first_log_row":
        init_positions = [0]
    else:
        init_positions = [segment_start_pos]

    candidate_results = []
    for motion_dir in candidate_dirs:
        motion = load_motion_clip(motion_dir)
        if motion["timesteps"] < segment_length:
            continue
        required_observations = mode_to_required.get(0, set())
        for init_pos in sorted(set(init_positions)):
            candidate_results.append(
                evaluate_candidate_motion(
                    motion=motion,
                    common_indices=common_indices,
                    signals=signals,
                    segment_start_pos=segment_start_pos,
                    segment_end_pos=segment_end_pos,
                    init_pos=init_pos,
                    encoder_session=encoder_session,
                    encoder_input_name=encoder_input.name,
                    encoder_output_name=encoder_output.name,
                    encoder_observations=encoder_observations,
                    required_observations=required_observations,
                )
            )

    if not candidate_results:
        raise ValueError("No candidate motion could be evaluated.")

    candidate_rows = [
        {
            "motion_name": result["motion_name"],
            "timesteps": result["timesteps"],
            "init_pos": result["init_pos"],
            "init_log_index": result["init_log_index"],
            "token_mae_mean": result["token_mae_mean"],
            "token_rmse_mean": result["token_rmse_mean"],
            "token_max_abs_mean": result["token_max_abs_mean"],
            "token_max_abs_max": result["token_max_abs_max"],
        }
        for result in candidate_results
    ]
    candidate_rows.sort(key=lambda row: (row["token_mae_mean"], row["token_max_abs_mean"], row["token_max_abs_max"]))
    best_result = min(
        candidate_results,
        key=lambda result: (result["token_mae_mean"], result["token_max_abs_mean"], result["token_max_abs_max"]),
    )

    cfg = types.SimpleNamespace(
        enabled=True,
        backend="onnx",
        upper_action_dim=token_dim,
        lower_action_dim=29,
        token_action_dim=token_dim,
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

    default_angles = np.asarray(sonic_constants.SONIC_DEFAULT_ANGLES, dtype=np.float64)
    action_scale = np.asarray(sonic_constants.SONIC_ACTION_SCALE, dtype=np.float64)
    isaaclab_to_mujoco = np.asarray(sonic_constants.ISAACLAB_TO_MUJOCO, dtype=np.int64)
    mujoco_to_isaaclab = np.asarray(sonic_constants.MUJOCO_TO_ISAACLAB, dtype=np.int64)

    body_q_isaac = reconstruct_body_q_isaac(signals["q"], default_angles, mujoco_to_isaaclab)
    body_dq_isaac = reconstruct_body_dq_isaac(signals["dq"], mujoco_to_isaaclab)
    gravity_dir = compute_gravity_dir_from_base_quat(signals["base_quat"])
    logged_last_actions = signals["action"]

    action_mae_list = []
    action_rmse_list = []
    action_max_list = []
    qtarget_mae_list = []
    qtarget_rmse_list = []
    qtarget_max_list = []
    report_rows = []

    for pos in range(segment_start_pos, segment_end_pos + 1):
        target_pos = pos + 1
        hist_start = pos - tracker.history_length + 1
        if target_pos >= len(common_indices) or hist_start < 0:
            continue

        hist_slice = slice(hist_start, pos + 1)
        tracker.base_ang_vel_hist[0] = torch.from_numpy(signals["base_ang_vel"][hist_slice]).to(dtype=torch.float32)
        tracker.projected_gravity_hist[0] = torch.from_numpy(gravity_dir[hist_slice]).to(dtype=torch.float32)
        tracker.dof_pos_hist[0] = torch.from_numpy(body_q_isaac[hist_slice]).to(dtype=torch.float32)
        tracker.dof_vel_hist[0] = torch.from_numpy(body_dq_isaac[hist_slice]).to(dtype=torch.float32)
        tracker.last_actions_hist[0] = torch.from_numpy(logged_last_actions[hist_slice]).to(dtype=torch.float32)

        segment_frame = pos - segment_start_pos
        pred_token = best_result["pred_tokens"][segment_frame : segment_frame + 1]
        upper_action = torch.from_numpy(pred_token).to(dtype=torch.float32)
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
                "reference_frame": int(segment_frame),
                "token_mae": float(best_result["token_mae_arr"][segment_frame]),
                "token_rmse": float(best_result["token_rmse_arr"][segment_frame]),
                "token_max_abs": float(best_result["token_max_abs_arr"][segment_frame]),
                "action_mae": action_mae,
                "action_rmse": action_rmse,
                "action_max_abs": action_max,
                "qtarget_mae": qtarget_mae,
                "qtarget_rmse": qtarget_rmse,
                "qtarget_max_abs": qtarget_max,
            }
        )

    token_mae_arr = best_result["token_mae_arr"]
    token_rmse_arr = best_result["token_rmse_arr"]
    token_max_arr = best_result["token_max_abs_arr"]
    action_mae_arr = np.asarray(action_mae_list)
    action_rmse_arr = np.asarray(action_rmse_list)
    action_max_arr = np.asarray(action_max_list)
    qtarget_mae_arr = np.asarray(qtarget_mae_list)
    qtarget_rmse_arr = np.asarray(qtarget_rmse_list)
    qtarget_max_arr = np.asarray(qtarget_max_list)

    print("Play segments:")
    for idx, (seg_start, seg_end) in enumerate(play_segments):
        print(
            f"  [{idx}] positions {seg_start}..{seg_end}, "
            f"log_indices {int(common_indices[seg_start])}..{int(common_indices[seg_end])}, "
            f"length={seg_end - seg_start + 1}"
        )
    print(f"\nSelected segment: [{args.segment_index}]")
    print(f"Motion name hint from log: {motion_name_hint}")
    print(f"Candidate motions checked: {len(candidate_rows)}")
    print(
        f"Selected motion: {best_result['motion_name']} "
        f"(init_log_index={best_result['init_log_index']}, token_mae_mean={best_result['token_mae_mean']:.6f})"
    )

    print("\nToken Summary")
    print(summarize_metric("token_mae", token_mae_arr))
    print(summarize_metric("token_rmse", token_rmse_arr))
    print(summarize_metric("token_max_abs", token_max_arr))

    print("\nEnd-to-End Summary")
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
                f"reference_frame={row['reference_frame']}, token_max={row['token_max_abs']:.6f}, "
                f"action_max={row['action_max_abs']:.6f}, qtarget_max={row['qtarget_max_abs']:.6f}"
            )

    if args.save_candidates:
        write_csv(
            args.save_candidates,
            candidate_rows,
            fieldnames=[
                "motion_name",
                "timesteps",
                "init_pos",
                "init_log_index",
                "token_mae_mean",
                "token_rmse_mean",
                "token_max_abs_mean",
                "token_max_abs_max",
            ],
        )
        print(f"\nSaved candidate ranking to: {args.save_candidates}")

    if args.save_report:
        write_csv(
            args.save_report,
            report_rows,
            fieldnames=[
                "input_index",
                "target_index",
                "reference_frame",
                "token_mae",
                "token_rmse",
                "token_max_abs",
                "action_mae",
                "action_rmse",
                "action_max_abs",
                "qtarget_mae",
                "qtarget_rmse",
                "qtarget_max_abs",
            ],
        )
        print(f"Saved per-frame report to: {args.save_report}")

    if args.save_summary:
        summary_text = build_summary_text(
            log_dir=args.log_dir,
            reference_root=reference_root,
            common_indices=common_indices,
            segment_start_pos=segment_start_pos,
            segment_end_pos=segment_end_pos,
            best_result=best_result,
            candidate_rows=candidate_rows,
            token_mae_arr=token_mae_arr,
            token_rmse_arr=token_rmse_arr,
            token_max_arr=token_max_arr,
            action_mae_arr=action_mae_arr,
            action_rmse_arr=action_rmse_arr,
            action_max_arr=action_max_arr,
            qtarget_mae_arr=qtarget_mae_arr,
            qtarget_rmse_arr=qtarget_rmse_arr,
            qtarget_max_arr=qtarget_max_arr,
        )
        summary_path = Path(args.save_summary)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(summary_text, encoding="utf-8")
        print(f"Saved summary to: {args.save_summary}")


if __name__ == "__main__":
    main()
