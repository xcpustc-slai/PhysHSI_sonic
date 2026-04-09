import os
import re
import sys
import site
import ctypes
import warnings
from pathlib import Path

import numpy as np
import torch

from .sonic_constants import build_sonic_tensors


class SonicTracker:
    """Minimal frozen lower-tracker wrapper for carrybox integration.

    This class keeps the lower-level history layout close to Sonic's runtime
    interface, but the initial implementation intentionally supports only simple
    placeholder backends so the environment-side control wiring can be tested
    before integrating the real decoder.
    """

    def __init__(self, cfg, num_envs, device, dtype=torch.float):
        self.cfg = cfg
        self.num_envs = num_envs
        self.device = device
        self.dtype = dtype

        self.enabled = bool(getattr(cfg, "enabled", False))
        self.backend = getattr(cfg, "backend", "zeros")
        self.upper_action_dim = int(getattr(cfg, "upper_action_dim", 29))
        self.lower_action_dim = int(getattr(cfg, "lower_action_dim", 29))
        self.history_length = int(getattr(cfg, "history_length", 10))
        self.upper_action_hold_steps = max(1, int(getattr(cfg, "upper_action_hold_steps", 1)))
        self.token_action_dim = int(getattr(cfg, "token_action_dim", 64))
        self.decoder_model = getattr(cfg, "decoder_model", "")
        self.observation_config = getattr(cfg, "observation_config", "")
        self.decoder_provider = getattr(cfg, "decoder_provider", "CPUExecutionProvider")
        self.strict_model_load = bool(getattr(cfg, "strict_model_load", False))
        self.token_dim = self.token_action_dim
        self.active_obs_specs = []
        self.decoder_input_name = "obs_dict"
        self.decoder_output_name = "action"
        self.decoder_input_dim = None
        self.decoder_output_dim = None
        self.decoder_input_batch_dim = None
        self.decoder_output_batch_dim = None
        self.decoder_supports_batch = False
        self.decoder_uses_cuda_provider = False

        sonic_tensors = build_sonic_tensors(device=device, dtype=dtype)
        self.isaaclab_to_mujoco = sonic_tensors["isaaclab_to_mujoco"]
        self.mujoco_to_isaaclab = sonic_tensors["mujoco_to_isaaclab"]
        self.default_dof_pos = sonic_tensors["default_dof_pos"].unsqueeze(0).repeat(num_envs, 1)
        self.default_dof_pos_isaac = self.default_dof_pos[:, self.mujoco_to_isaaclab]
        self.action_scale = sonic_tensors["action_scale"].unsqueeze(0).repeat(num_envs, 1)
        self.kps = sonic_tensors["kps"]
        self.kds = sonic_tensors["kds"]

        self.held_upper_actions = torch.zeros(num_envs, self.upper_action_dim, device=device, dtype=dtype)
        self.upper_action_hold_counter = torch.zeros(num_envs, device=device, dtype=torch.long)
        self.lower_actions = torch.zeros(num_envs, self.lower_action_dim, device=device, dtype=dtype)
        self.last_lower_actions = torch.zeros(num_envs, self.lower_action_dim, device=device, dtype=dtype)
        self.joint_pos_target = self.default_dof_pos.clone()

        self._decoder_session = None
        self._warned_onnx_stub = False
        self._init_backend()

        self.base_ang_vel_hist = torch.zeros(num_envs, self.history_length, 3, device=device, dtype=dtype)
        self.projected_gravity_hist = torch.zeros(num_envs, self.history_length, 3, device=device, dtype=dtype)
        self.dof_pos_hist = torch.zeros(num_envs, self.history_length, self.lower_action_dim, device=device, dtype=dtype)
        self.dof_vel_hist = torch.zeros(num_envs, self.history_length, self.lower_action_dim, device=device, dtype=dtype)
        self.last_actions_hist = torch.zeros(num_envs, self.history_length, self.lower_action_dim, device=device, dtype=dtype)

    def _init_backend(self):
        if self.backend != "onnx":
            return

        providers = [self.decoder_provider] if isinstance(self.decoder_provider, str) else list(self.decoder_provider)
        self._prepare_cuda_provider_runtime(providers)

        try:
            import onnxruntime as ort
        except ImportError as exc:
            if self.strict_model_load:
                raise ImportError("Sonic ONNX backend requested but onnxruntime is unavailable.") from exc
            warnings.warn("Sonic ONNX backend requested but onnxruntime is unavailable. Falling back to zeros backend.", stacklevel=2)
            self.backend = "zeros"
            return

        if not self.decoder_model:
            if self.strict_model_load:
                raise ValueError("Sonic ONNX backend requested but no decoder_model path was provided.")
            warnings.warn("Sonic ONNX backend requested without a decoder model path. Falling back to zeros backend.", stacklevel=2)
            self.backend = "zeros"
            return

        resolved_obs_config = self._resolve_observation_config_path(self.decoder_model, self.observation_config)
        if not resolved_obs_config:
            if self.strict_model_load:
                raise ValueError("Sonic ONNX backend requested but observation_config could not be resolved.")
            warnings.warn("Sonic ONNX backend requested but observation_config could not be resolved. Falling back to zeros backend.", stacklevel=2)
            self.backend = "zeros"
            return
        self.observation_config = resolved_obs_config
        self._initialize_observation_specs()

        try:
            self._decoder_session = ort.InferenceSession(self.decoder_model, providers=providers)
        except Exception as exc:  # pragma: no cover - depends on runtime environment
            if self.strict_model_load:
                raise RuntimeError(f"Failed to load Sonic decoder from {self.decoder_model}.") from exc
            warnings.warn(f"Failed to load Sonic decoder from {self.decoder_model}. Falling back to zeros backend.", stacklevel=2)
            self.backend = "zeros"
            self._decoder_session = None
            return

        self._validate_decoder_session()
        self.decoder_uses_cuda_provider = "CUDAExecutionProvider" in self._decoder_session.get_providers()
        if self.upper_action_dim != self.token_dim:
            msg = (
                f"Sonic ONNX backend requires upper_action_dim={self.token_dim} "
                f"(token_state dim), but got {self.upper_action_dim}."
            )
            if self.strict_model_load:
                raise ValueError(msg)
            warnings.warn(f"{msg} Falling back to zeros backend.", stacklevel=2)
            self.backend = "zeros"
            self._decoder_session = None

    def _prepare_cuda_provider_runtime(self, providers):
        if "CUDAExecutionProvider" not in providers:
            return

        candidate_roots = []
        try:
            candidate_roots.extend(site.getsitepackages())
        except Exception:
            pass
        try:
            user_site = site.getusersitepackages()
            if user_site:
                candidate_roots.append(user_site)
        except Exception:
            pass
        candidate_roots.append(
            str(Path(sys.executable).resolve().parent.parent / f"lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages")
        )

        lib_paths = []
        seen = set()
        rel_paths = [
            "nvidia/cublas/lib/libcublasLt.so.12",
            "nvidia/cublas/lib/libcublas.so.12",
            "nvidia/cuda_nvrtc/lib/libnvrtc.so.12",
            "nvidia/cudnn/lib/libcudnn.so.9",
            "nvidia/cudnn/lib/libcudnn_ops.so.9",
            "nvidia/cudnn/lib/libcudnn_cnn.so.9",
            "nvidia/cudnn/lib/libcudnn_adv.so.9",
            "nvidia/cudnn/lib/libcudnn_graph.so.9",
            "nvidia/cudnn/lib/libcudnn_heuristic.so.9",
        ]
        for root in candidate_roots:
            for rel_path in rel_paths:
                candidate = Path(root) / rel_path
                if candidate.exists() and str(candidate) not in seen:
                    lib_paths.append(candidate)
                    seen.add(str(candidate))

        if not lib_paths:
            return

        lib_dirs = []
        for path in lib_paths:
            parent = str(path.parent)
            if parent not in lib_dirs:
                lib_dirs.append(parent)
        current_ld = os.environ.get("LD_LIBRARY_PATH", "")
        os.environ["LD_LIBRARY_PATH"] = ":".join(lib_dirs + ([current_ld] if current_ld else []))

        for lib_path in lib_paths:
            try:
                ctypes.CDLL(str(lib_path), mode=ctypes.RTLD_GLOBAL)
            except OSError as exc:
                warnings.warn(
                    f"Failed to preload CUDA dependency '{lib_path}' for Sonic ONNX runtime: {exc}",
                    stacklevel=2,
                )

    def _resolve_observation_config_path(self, decoder_model, configured_path):
        if configured_path and os.path.exists(configured_path):
            return configured_path
        if decoder_model:
            candidate = str(Path(decoder_model).with_name("observation_config.yaml"))
            if os.path.exists(candidate):
                return candidate
        return ""

    def _initialize_observation_specs(self):
        obs_config = self._load_observation_config(self.observation_config)
        observations = obs_config.get("observations", [])
        encoder_cfg = obs_config.get("encoder", {})
        self.token_dim = int(encoder_cfg.get("dimension", self.token_action_dim))
        active_names = [entry["name"] for entry in observations if entry.get("enabled", False)]
        if not active_names:
            raise ValueError(f"No active Sonic observations were found in {self.observation_config}.")

        self.active_obs_specs = []
        required_history_length = self.history_length
        for name in active_names:
            spec = self._build_observation_spec(name)
            self.active_obs_specs.append(spec)
            if spec["kind"] == "history":
                required_history_length = max(required_history_length, 1 + (spec["frames"] - 1) * spec["step"])
        self.history_length = required_history_length

    def _load_observation_config(self, path):
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("PyYAML is required to parse Sonic observation_config.yaml.") from exc

        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f) or {}
        if not isinstance(data, dict):
            raise ValueError(f"Invalid Sonic observation config: {path}")
        return data

    def _build_observation_spec(self, name):
        if name == "token_state":
            return {"name": name, "kind": "token_state", "dim": self.token_dim}

        single_frame = {
            "base_angular_velocity": ("base_ang_vel", 1, 1, 3),
            "body_joint_positions": ("dof_pos", 1, 1, self.lower_action_dim),
            "body_joint_velocities": ("dof_vel", 1, 1, self.lower_action_dim),
            "last_actions": ("last_actions", 1, 1, self.lower_action_dim),
            "gravity_dir": ("gravity_dir", 1, 1, 3),
        }
        if name in single_frame:
            source, frames, step, feature_dim = single_frame[name]
            return {
                "name": name,
                "kind": "history",
                "source": source,
                "frames": frames,
                "step": step,
                "feature_dim": feature_dim,
                "dim": frames * feature_dim,
            }

        pattern = re.match(r"^his_(base_angular_velocity|body_joint_positions|body_joint_velocities|last_actions|gravity_dir)_(\d+)frame_step(\d+)$", name)
        if not pattern:
            raise NotImplementedError(
                f"SonicTracker does not yet support observation '{name}'. "
                "Extend _build_observation_spec() if you want to use a different observation_config."
            )

        source_key, frames_str, step_str = pattern.groups()
        source_map = {
            "base_angular_velocity": ("base_ang_vel", 3),
            "body_joint_positions": ("dof_pos", self.lower_action_dim),
            "body_joint_velocities": ("dof_vel", self.lower_action_dim),
            "last_actions": ("last_actions", self.lower_action_dim),
            "gravity_dir": ("gravity_dir", 3),
        }
        source, feature_dim = source_map[source_key]
        frames = int(frames_str)
        step = int(step_str)
        return {
            "name": name,
            "kind": "history",
            "source": source,
            "frames": frames,
            "step": step,
            "feature_dim": feature_dim,
            "dim": frames * feature_dim,
        }

    def _validate_decoder_session(self):
        inputs = self._decoder_session.get_inputs()
        outputs = self._decoder_session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Sonic decoder must have exactly one input and one output.")
        self.decoder_input_name = inputs[0].name
        self.decoder_output_name = outputs[0].name
        self.decoder_input_batch_dim, self.decoder_input_dim = self._parse_io_shape(
            tensor_name=self.decoder_input_name,
            shape=inputs[0].shape,
        )
        self.decoder_output_batch_dim, self.decoder_output_dim = self._parse_io_shape(
            tensor_name=self.decoder_output_name,
            shape=outputs[0].shape,
        )
        expected_dim = sum(spec["dim"] for spec in self.active_obs_specs)
        if self.decoder_input_dim != expected_dim:
            raise ValueError(
                f"Sonic decoder input dim {self.decoder_input_dim} does not match parsed observation dim {expected_dim}."
            )
        if self.decoder_output_dim != self.lower_action_dim:
            raise ValueError(
                f"Sonic decoder output dim {self.decoder_output_dim} does not match lower_action_dim {self.lower_action_dim}."
            )
        self.decoder_supports_batch = self._is_batch_shape(self.decoder_input_batch_dim) and self._is_batch_shape(self.decoder_output_batch_dim)

    def _parse_io_shape(self, tensor_name, shape):
        shape = list(shape)
        if len(shape) != 2:
            raise ValueError(
                f"Sonic decoder tensor '{tensor_name}' must be rank-2, but got shape {shape}."
            )
        batch_dim, feature_dim = shape
        if not isinstance(feature_dim, (int, np.integer)):
            raise ValueError(
                f"Sonic decoder tensor '{tensor_name}' must have a static feature dim, but got shape {shape}."
            )
        return batch_dim, int(feature_dim)

    def _is_batch_shape(self, dim):
        return dim is None or isinstance(dim, str)

    def reset(self, env_ids, base_ang_vel, projected_gravity, dof_pos, dof_vel):
        if len(env_ids) == 0:
            return

        base_ang_vel_env = base_ang_vel[env_ids]
        projected_gravity_env = projected_gravity[env_ids]
        dof_pos_env = dof_pos[env_ids][:, self.mujoco_to_isaaclab]
        dof_vel_env = dof_vel[env_ids][:, self.mujoco_to_isaaclab]
        dof_pos_rel = dof_pos_env - self.default_dof_pos_isaac[env_ids]

        self.base_ang_vel_hist[env_ids] = base_ang_vel_env.unsqueeze(1).repeat(1, self.history_length, 1)
        self.projected_gravity_hist[env_ids] = projected_gravity_env.unsqueeze(1).repeat(1, self.history_length, 1)
        self.dof_pos_hist[env_ids] = dof_pos_rel.unsqueeze(1).repeat(1, self.history_length, 1)
        self.dof_vel_hist[env_ids] = dof_vel_env.unsqueeze(1).repeat(1, self.history_length, 1)
        self.last_actions_hist[env_ids] = 0.0

        self.held_upper_actions[env_ids] = 0.0
        self.upper_action_hold_counter[env_ids] = 0
        self.lower_actions[env_ids] = 0.0
        self.last_lower_actions[env_ids] = 0.0
        self.joint_pos_target[env_ids] = self.default_dof_pos[env_ids]

    def step(self, upper_actions, base_ang_vel, projected_gravity, dof_pos, dof_vel):
        if upper_actions.shape[-1] != self.upper_action_dim:
            raise ValueError(
                f"SonicTracker expected upper action dim {self.upper_action_dim}, got {upper_actions.shape[-1]}."
            )

        self._push_history(base_ang_vel, projected_gravity, dof_pos, dof_vel, self.lower_actions)
        held_upper_actions = self._hold_upper_actions(upper_actions)
        if self.backend == "onnx":
            decoder_obs = self._build_decoder_observation(held_upper_actions)
            lower_actions = self._decode_lower_actions_onnx(decoder_obs)
        else:
            lower_actions = self._decode_lower_actions(held_upper_actions)

        lower_actions_mujoco = lower_actions[:, self.isaaclab_to_mujoco]
        joint_pos_target = self.default_dof_pos + lower_actions_mujoco * self.action_scale

        self.last_lower_actions.copy_(self.lower_actions)
        self.lower_actions.copy_(lower_actions)
        self.joint_pos_target.copy_(joint_pos_target)
        return self.joint_pos_target, self.lower_actions

    def _hold_upper_actions(self, upper_actions):
        refresh_mask = self.upper_action_hold_counter <= 0
        if torch.any(refresh_mask):
            self.held_upper_actions[refresh_mask] = upper_actions[refresh_mask]
            self.upper_action_hold_counter[refresh_mask] = self.upper_action_hold_steps
        self.upper_action_hold_counter -= 1
        return self.held_upper_actions

    def _decode_lower_actions(self, upper_actions):
        if self.backend == "zeros":
            return torch.zeros(self.num_envs, self.lower_action_dim, device=self.device, dtype=self.dtype)

        if self.backend == "passthrough":
            if self.upper_action_dim != self.lower_action_dim:
                raise ValueError(
                    "Sonic passthrough backend requires upper_action_dim to match lower_action_dim."
                )
            return upper_actions

        raise ValueError(f"Unknown Sonic backend: {self.backend}")

    def _build_decoder_observation(self, held_upper_actions):
        chunks = []
        for spec in self.active_obs_specs:
            if spec["kind"] == "token_state":
                if held_upper_actions.shape[-1] != spec["dim"]:
                    raise ValueError(
                        f"Sonic token_state dim mismatch: expected {spec['dim']}, got {held_upper_actions.shape[-1]}."
                    )
                chunks.append(held_upper_actions)
                continue

            history_map = {
                "base_ang_vel": self.base_ang_vel_hist,
                "dof_pos": self.dof_pos_hist,
                "dof_vel": self.dof_vel_hist,
                "last_actions": self.last_actions_hist,
                "gravity_dir": self.projected_gravity_hist,
            }
            history_tensor = history_map[spec["source"]]
            chunks.append(self._gather_history(history_tensor, spec["frames"], spec["step"]))

        decoder_obs = torch.cat(chunks, dim=-1)
        if self.decoder_input_dim is not None and decoder_obs.shape[-1] != self.decoder_input_dim:
            raise ValueError(
                f"Built Sonic decoder observation dim {decoder_obs.shape[-1]} does not match model input dim {self.decoder_input_dim}."
            )
        return decoder_obs

    def _gather_history(self, history_tensor, frames, step):
        latest_index = self.history_length - 1
        first_index = latest_index - step * (frames - 1)
        if first_index < 0:
            raise ValueError(
                f"History buffer length {self.history_length} is too short for frames={frames}, step={step}."
            )
        indices = torch.arange(first_index, latest_index + 1, step, device=self.device)
        gathered = history_tensor.index_select(1, indices)
        return gathered.reshape(self.num_envs, -1)

    def _decode_lower_actions_onnx(self, decoder_obs):
        if self._decoder_session is None:
            return torch.zeros(self.num_envs, self.lower_action_dim, device=self.device, dtype=self.dtype)

        if self._can_use_cuda_iobinding(decoder_obs):
            return self._decode_lower_actions_onnx_cuda_iobinding(decoder_obs)

        decoder_obs_np = np.ascontiguousarray(
            decoder_obs.detach().cpu().numpy().astype(np.float32, copy=False)
        )

        if self.decoder_supports_batch:
            action_np = self._decoder_session.run(
                [self.decoder_output_name],
                {self.decoder_input_name: decoder_obs_np},
            )[0]
            if action_np.shape != (self.num_envs, self.lower_action_dim):
                raise ValueError(
                    "Batched Sonic decoder returned unexpected shape "
                    f"{action_np.shape}, expected {(self.num_envs, self.lower_action_dim)}."
                )
            return torch.from_numpy(np.ascontiguousarray(action_np)).to(device=self.device, dtype=self.dtype)

        lower_actions = []
        for env_idx in range(self.num_envs):
            obs_np = decoder_obs_np[env_idx : env_idx + 1]
            action_np = self._decoder_session.run(
                [self.decoder_output_name],
                {self.decoder_input_name: obs_np},
            )[0]
            lower_actions.append(torch.from_numpy(action_np.reshape(-1)).to(device=self.device, dtype=self.dtype))
        return torch.stack(lower_actions, dim=0)

    def _can_use_cuda_iobinding(self, decoder_obs):
        return (
            self.decoder_uses_cuda_provider
            and self.decoder_supports_batch
            and torch.is_tensor(decoder_obs)
            and decoder_obs.is_cuda
        )

    def _get_cuda_device_id(self):
        device = torch.device(self.device)
        if device.type != "cuda":
            raise ValueError(f"SonicTracker expected a CUDA device for IOBinding, got {device}.")
        return 0 if device.index is None else int(device.index)

    def _decode_lower_actions_onnx_cuda_iobinding(self, decoder_obs):
        decoder_obs = decoder_obs.contiguous()
        if decoder_obs.dtype != torch.float32:
            decoder_obs = decoder_obs.to(dtype=torch.float32)

        lower_actions = torch.empty(
            (self.num_envs, self.lower_action_dim),
            device=decoder_obs.device,
            dtype=torch.float32,
        )
        io_binding = self._decoder_session.io_binding()
        device_id = self._get_cuda_device_id()
        io_binding.bind_input(
            name=self.decoder_input_name,
            device_type="cuda",
            device_id=device_id,
            element_type=np.float32,
            shape=tuple(decoder_obs.shape),
            buffer_ptr=decoder_obs.data_ptr(),
        )
        io_binding.bind_output(
            name=self.decoder_output_name,
            device_type="cuda",
            device_id=device_id,
            element_type=np.float32,
            shape=tuple(lower_actions.shape),
            buffer_ptr=lower_actions.data_ptr(),
        )
        self._decoder_session.run_with_iobinding(io_binding)
        if self.dtype != torch.float32:
            return lower_actions.to(dtype=self.dtype)
        return lower_actions

    def _push_history(self, base_ang_vel, projected_gravity, dof_pos, dof_vel, lower_actions):
        dof_pos_isaac = dof_pos[:, self.mujoco_to_isaaclab]
        dof_vel_isaac = dof_vel[:, self.mujoco_to_isaaclab]
        dof_pos_rel = dof_pos_isaac - self.default_dof_pos_isaac

        self.base_ang_vel_hist = torch.roll(self.base_ang_vel_hist, shifts=-1, dims=1)
        self.projected_gravity_hist = torch.roll(self.projected_gravity_hist, shifts=-1, dims=1)
        self.dof_pos_hist = torch.roll(self.dof_pos_hist, shifts=-1, dims=1)
        self.dof_vel_hist = torch.roll(self.dof_vel_hist, shifts=-1, dims=1)
        self.last_actions_hist = torch.roll(self.last_actions_hist, shifts=-1, dims=1)

        self.base_ang_vel_hist[:, -1] = base_ang_vel
        self.projected_gravity_hist[:, -1] = projected_gravity
        self.dof_pos_hist[:, -1] = dof_pos_rel
        self.dof_vel_hist[:, -1] = dof_vel_isaac
        self.last_actions_hist[:, -1] = lower_actions
