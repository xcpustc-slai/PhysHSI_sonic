# Sonic Server Migration

## Purpose

This note records what was added to the `PhysHSI` project after integrating
Sonic, and what needs to exist on a fresh server so the project can run
without depending on the external `GR00T-WholeBodyControl` repository.

## What Was Added Beyond `physhsi`

The original `physhsi` environment was not enough for Sonic ONNX inference.
The following runtime packages were added:

- `PyYAML==6.0.3`
  - used to parse `observation_config.yaml`
- `onnx==1.17.0`
  - used by local validation / dynamic-batch tooling
- `onnxruntime-gpu==1.19.2`
  - provides `CUDAExecutionProvider`
- `nvidia-cudnn-cu12==9.20.0.48`
  - required by ORT CUDA provider

The following packages are installed automatically as dependencies of
`nvidia-cudnn-cu12`:

- `nvidia-cublas-cu12==12.9.2.10`
- `nvidia-cuda-nvrtc-cu12==12.9.86`

## Local Sonic Assets

To remove the runtime dependency on the external Sonic repo, the required model
files and config were copied into this project:

- [model_decoder.onnx](/home/xcp/workspace/PhysHSI-main/legged_gym/resources/sonic/policy/release/model_decoder.onnx)
- [model_decoder_dynamic_batch.onnx](/home/xcp/workspace/PhysHSI-main/legged_gym/resources/sonic/policy/release/model_decoder_dynamic_batch.onnx)
- [model_encoder.onnx](/home/xcp/workspace/PhysHSI-main/legged_gym/resources/sonic/policy/release/model_encoder.onnx)
- [observation_config.yaml](/home/xcp/workspace/PhysHSI-main/legged_gym/resources/sonic/policy/release/observation_config.yaml)

The main runtime config now points to these local files:

- [carrybox_config.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox_config.py)

The validation scripts were also updated to use the local copied models/config
as their defaults.

## Install Script

Script:

- [install_sonic_runtime.sh](/home/xcp/workspace/PhysHSI-main/scripts/setup/install_sonic_runtime.sh)

Usage inside the target environment:

```bash
cd /home/xcp/workspace/PhysHSI-main
bash scripts/setup/install_sonic_runtime.sh /home/xcp/miniconda3/envs/physhsi/bin/python
```

If `physhsi` is already activated, this is also fine:

```bash
cd /home/xcp/workspace/PhysHSI-main
bash scripts/setup/install_sonic_runtime.sh
```

## What the Script Does

1. Uninstalls CPU-only `onnxruntime` if present.
2. Installs the Sonic runtime Python packages listed above.
3. Prints `onnxruntime` version and available providers.

## Runtime Notes

### CUDA Provider

The project now prefers:

- `["CUDAExecutionProvider", "CPUExecutionProvider"]`

This is configured in:

- [carrybox_config.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox_config.py)

### No Manual `LD_LIBRARY_PATH` Needed

`SonicTracker` now preloads the needed CUDA runtime libraries from the Python
environment before creating the ORT session. That means the server does not
need a manual `export LD_LIBRARY_PATH=...` step for Sonic.

Relevant code:

- [sonic_tracker.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/controllers/sonic_tracker.py)

## Migration Checklist

1. Copy or clone this repository to the server.
2. Create or activate the base `physhsi` conda environment.
3. Run:

```bash
cd /path/to/PhysHSI-main
bash scripts/setup/install_sonic_runtime.sh
```

4. Confirm the local Sonic assets exist:

```bash
ls -lah legged_gym/resources/sonic/policy/release
```

5. Smoke-test the Sonic path:

```bash
cd legged_gym
conda run -n physhsi python legged_gym/scripts/test/smoke_train_carrybox.py \
  --mode sonic_onnx \
  --num-envs 64 \
  --iterations 1 \
  --headless
```

## Result

After these changes, the project no longer needs the external Sonic repository
for the following runtime artifacts:

- decoder ONNX
- dynamic-batch decoder ONNX
- encoder ONNX
- observation config

The external Sonic repo is still useful for separate deploy-side tools or
MuJoCo replay scripts, but the `carrybox + sonic` training runtime no longer
depends on it.
