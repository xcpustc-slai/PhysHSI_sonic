# CarryBox + Sonic Integration Plan

## Goal

This document describes a minimal, practical integration path for replacing the
current low-level `carrybox` action interface:

`high-level PPO -> 29-dim joint offset -> local PD -> torque`

with a hierarchical interface:

`high-level PPO -> reference representation -> frozen sonic lower policy -> q_target/kp/kd -> PD -> torque`

The target is not a full perception-control stack and not a planner-based
system. The scope here is:

- keep the current `carrybox` task definition
- keep PPO + AMP as the outer training method
- freeze `sonic` as the lower tracking policy
- let the upper policy learn task completion for box approach, pickup, carry,
  and put-down

This is the recommended first version before adding perception or explicit
distillation.

## Current Systems

### CarryBox today

`carrybox` currently does the following:

- actor input:
  - 6 frames of proprio history
  - 15-dim task observation:
    - `box_pos_local`
    - `box_rot_6d_local`
    - `box_size`
    - `goal_pos_local`
- actor output:
  - `29` actions
- action semantics:
  - `joint_pos_target = default_dof_pos + action * action_scale`
- low-level execution:
  - local PD in `_compute_torques()`
- reward:
  - task reward + regularization reward
- AMP:
  - discriminator on executed motion and box-relative motion

Relevant files:

- [carrybox.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox.py)
- [carrybox_config.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox_config.py)

### Sonic today

The `run_sim_loop.py + deploy.sh sim` path is not a pure WBC solver. It is:

- reference motion or streamed motion
- encoder to `token_state`
- decoder policy conditioned on:
  - `token_state`
  - robot state history
- output `29` low-level actions
- convert to:
  - `q_target`
  - `kp`
  - `kd`
  - `tau_ff`
- MuJoCo PD executes the command

Relevant files:

- [g1_deploy_onnx_ref.cpp](/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp)
- [control_policy.hpp](/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/control_policy.hpp)
- [observation_config.yaml](/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/observation_config.yaml)
- [policy_parameters.hpp](/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/src/g1/g1_deploy_onnx_ref/include/policy_parameters.hpp)

## Recommended V1

### Key design choice

Do not try to integrate the `sonic` planner in the first version.

Do not make the upper policy output future motion chunks in the first version.

Use this instead:

- upper policy output: `64`-dim `token_state`
- lower policy:
  - frozen `sonic` decoder
- lower policy input:
  - upper token
  - 10-frame low-level robot history
- lower policy output:
  - 29-dim low-level action
- actuator command:
  - `q_target = sonic_default + action * sonic_action_scale`
  - `kp = sonic_kps`
  - `kd = sonic_kds`
- final torque:
  - keep Isaac Gym PD torque computation inside `carrybox`

This gives the cleanest minimal interface:

- upper policy only decides task intent
- lower policy handles posture/stability/tracking
- reward and AMP still operate on executed physics

## New Data Flow

The intended new training loop is:

1. `carrybox` computes upper-level observations:
   - robot proprio summary
   - box pose, box size, goal pose
   - optional tracker state summary
2. PPO actor outputs a `64`-dim high-level token.
3. A new `SonicTracker` module builds the decoder observation:
   - current token
   - 10-frame base angular velocity history
   - 10-frame joint position history
   - 10-frame joint velocity history
   - 10-frame previous lower action history
   - 10-frame gravity direction history
4. `SonicTracker` runs frozen decoder inference.
5. Decoder output is converted to low-level `joint_pos_target`.
6. `carrybox` local PD converts target to torque.
7. Isaac Gym simulates contact, gravity, box interaction.
8. Reward and AMP are computed from the executed trajectory.
9. PPO updates only the upper policy.

## Files To Add

### 1. New tracker wrapper

Add a new module:

- [sonic_tracker.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/controllers/sonic_tracker.py)

Responsibilities:

- load frozen sonic decoder
- own sonic action scale, default angles, kp, kd
- own low-level observation history buffers
- expose:
  - `reset(env_ids)`
  - `step(high_level_token, low_level_state) -> joint_pos_target`
  - optional:
    - `get_tracking_metrics()`

Suggested inputs to `step()`:

- `high_level_token`: `(num_envs, 64)`
- `base_ang_vel`: `(num_envs, 3)`
- `projected_gravity`: `(num_envs, 3)`
- `dof_pos_relative_to_sonic_default`: `(num_envs, 29)`
- `dof_vel`: `(num_envs, 29)`
- `last_lower_action`: `(num_envs, 29)`

Suggested output:

- `joint_pos_target`: `(num_envs, 29)`

Optional debug outputs:

- `lower_action`
- `tracker_obs`
- `joint_tracking_error`

### 2. Optional shared constants file

Add a Python constants file:

- [sonic_constants.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/controllers/sonic_constants.py)

Copy from `policy_parameters.hpp`:

- `default_angles`
- `g1_action_scale`
- `kps`
- `kds`
- joint ordering conversion arrays if needed

This avoids hardcoding sonic parameters in `carrybox.py`.

## Files To Modify

### 1. `carrybox_config.py`

File:

- [carrybox_config.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox_config.py)

#### A. Add a new `sonic` config section

Suggested fields:

```python
class sonic:
    enabled = True
    token_dim = 64
    upper_action_decimation = 5
    decoder_model = "/abs/path/to/model_decoder.onnx"
    use_onnxruntime = True
    use_gpu = True
    freeze = True
    use_sonic_pd_gains = True
```

Meaning:

- `upper_action_decimation = 5`
  - upper policy runs at `10 Hz` if control runs at `50 Hz`
- token stays fixed for several low-level steps

#### B. Change high-level action dimension

Current:

- `num_actions = 29`

Suggested V1:

- `num_actions = 64`

This is the upper action dimension, not the actuator dimension anymore.

#### C. Rebuild observation dimensions

Current actor observation is tied to:

- `self.actions` meaning last low-level joint action

That meaning changes after hierarchy.

Suggested V1 upper observation layout:

- base angular velocity: `3`
- projected gravity: `3`
- current joint pos relative to sonic default: `29`
- current joint vel: `29`
- end-effector positions: `15`
- previous upper action token: `64`
- task observation: `15`
- optional tracker metrics: `2~8`

Keep history stacking, but reduce history length if needed for stability.

A practical V1 is:

- history length = `3` or `4`
- not `6`

because the upper actor now runs slower and sees more abstract state.

#### D. Keep AMP config unchanged at first

Do not change:

- `cfg.amp.num_one_step_obs`
- `cfg.amp.window_length`

AMP should still see executed motion.

### 2. `carrybox.py`

File:

- [carrybox.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox.py)

#### A. Instantiate `SonicTracker`

In `__init__()` or `_init_buffers()` after robot tensors exist:

- create `self.sonic_tracker`
- allocate:
  - `self.upper_actions`
  - `self.current_upper_token`
  - `self.lower_actions`
  - optional tracking diagnostics

#### B. Replace `_compute_torques()` logic

Current:

- directly interprets PPO action as joint target offset

New logic:

1. hold upper token for `upper_action_decimation` low-level steps
2. call `self.sonic_tracker.step(...)`
3. get `joint_pos_target`
4. use PD exactly as before to compute torque

Pseudocode:

```python
def _compute_torques(self, actions):
    if self.cfg.sonic.enabled:
        if self._should_refresh_upper_token():
            self.current_upper_token = actions.clone()

        self.joint_pos_target, self.lower_actions = self.sonic_tracker.step(
            self.current_upper_token,
            base_ang_vel=self.base_ang_vel,
            projected_gravity=self.projected_gravity,
            dof_pos=self.dof_pos,
            dof_vel=self.dof_vel,
        )

        torques = kp * (joint_pos_target - dof_pos) - kd * dof_vel
        return clip(torques)
```

#### C. Split upper and lower action bookkeeping

Current observation and reward code uses:

- `self.actions`

After hierarchy, separate:

- `self.upper_actions`
- `self.lower_actions`

Suggested convention:

- `self.actions`
  - keep as upper policy action for PPO bookkeeping
- `self.lower_actions`
  - add as tracker output for diagnostics and optional observations

#### D. Rewrite `compute_observations()`

Current actor observation includes:

- low-level previous action

Replace it with:

- previous upper token
- optional lower tracking diagnostics

Suggested extra diagnostic features:

- mean absolute joint tracking error
- mean absolute lower action magnitude
- maybe left/right hand box distance

These help the upper policy learn which references are feasible.

#### E. Keep `compute_task_observations()` mostly unchanged

This function is still valid and should remain the main high-level task signal.

That is important:

- the upper policy should still see box pose and goal pose
- the lower tracker does not need direct box inputs in V1

#### F. Reset sonic tracker state

When environments reset:

- clear sonic history buffers
- clear held upper token
- clear lower previous action history

Likely reset points:

- `_reset_actors()`
- `_reset_default()`
- `_reset_ref_state_init()`
- any path that resets robot state

#### G. Keep `compute_amp_observations()` unchanged initially

This is one of the few parts that should not be redesigned early.

Reason:

- it already observes executed motion
- hierarchy changes how motion is generated, not what AMP should imitate

### 3. PPO / runner code

Files:

- [actor_critic.py](/home/xcp/workspace/PhysHSI-main/rsl_rl/rsl_rl/modules/actor_critic.py)
- [him_on_policy_runner.py](/home/xcp/workspace/PhysHSI-main/rsl_rl/rsl_rl/runners/him_on_policy_runner.py)

No structural change is required if:

- `env.num_actions` becomes `64`
- `env.num_obs` / `env.num_privileged_obs` are updated consistently

The current PPO stack is generic over action dimension.

## Reward Changes

### Keep

Keep these task terms initially:

- walk / approach object
- carryup / lift object
- relocation / move object to goal
- standup / upright behavior

These already match the task.

### Change

These terms currently assume the policy directly outputs low-level joint actions:

- `action_rate`
- possibly `torques`
- possibly `dof_acc`
- possibly `dof_vel`

Recommended V1 changes:

- `action_rate`
  - interpret as upper token smoothness
- reduce penalties on `torques`, `dof_acc`, `dof_vel`
  - let the lower tracker breathe early on
- add a new tracker-feasibility penalty

Suggested new reward terms:

- `tracker_joint_error`
  - penalize `|joint_pos_target - dof_pos|`
- `tracker_saturation`
  - penalize when lower action magnitude is near limits
- `upper_action_smoothness`
  - penalize `|token_t - token_{t-1}|`

Do not make tracker penalties too large.
They should shape feasibility, not dominate the task.

## AMP Changes

### Recommended V1

Keep AMP unchanged.

Reason:

- AMP in `carrybox` is defined on executed motion
- the discriminator does not care whether the motion came from direct PPO or
  from `PPO -> sonic -> PD`

### The real AMP risk

The risk is not the AMP code.
The risk is whether frozen sonic can realize carrybox-like trajectories at all,
especially:

- crouching toward the box
- synchronized two-hand reach
- lifting under payload change
- carrying while torso remains stable

If sonic cannot realize these motions, AMP will punish the upper policy for
something it cannot fix.

## Hard Problems

### 1. Batch inference

This is the biggest engineering problem.

`sonic` deployment is currently:

- single robot
- C++
- real-time threads
- DDS / ZMQ

`carrybox` training is:

- Python
- batched tensor environment
- thousands of environments

So the integration must not reuse:

- `deploy.sh`
- real-time threads
- DDS transport
- ZMQ transport

You need a pure in-process batched inference path.

That means:

- either ONNX Runtime GPU with batch support
- or re-export the decoder to a PyTorch module
- or write a batched TensorRT wrapper callable from Python

This is the hardest pure engineering task in the integration.

### 2. Distribution mismatch

`carrybox` and `sonic` do not share the same low-level defaults.

Important mismatches include:

- default joint angles
- action scales
- kp / kd
- possibly joint ordering assumptions

A frozen lower policy is sensitive to this.

Recommendation:

- align `carrybox` low-level robot defaults toward sonic
- do not keep the old `carrybox` PD gains if sonic decoder assumes different
  motor behavior

### 3. Sonic lower policy has never seen the box

The frozen lower policy is not box-aware.
All box-related intelligence must be expressed through the upper token.

This means:

- upper action must be expressive enough
- upper observation must be informative enough
- reward must help upper policy avoid infeasible references

### 4. Pickup is likely out-of-distribution

The hardest subtask is not walking.
It is:

- reach
- contact
- load transfer
- lift under payload

If sonic was trained mainly on locomotion / tracking style motions, the pickup
phase may fail even if carrying later looks stable.

### 5. Throughput collapse

A second policy in the loop reduces training throughput.

Recommendation:

- do not start from `4096` envs
- start from `64`
- then `128`
- then scale only after profiling

## Recommended Development Stages

### Stage 0: Offline compatibility test

Before PPO:

- feed reference carrybox joint trajectories into the frozen sonic decoder path
- verify that executed low-level motion is at least qualitatively close

If this fails, the hierarchy will likely fail in training as well.

### Stage 1: One-env integration

Goal:

- `carrybox` runs with `num_envs = 1`
- upper actor outputs random or scripted token
- sonic lower policy runs inside Isaac
- no PPO stability requirement yet

Success criteria:

- no shape mismatch
- no reset issues
- no NaNs
- stable stepping

### Stage 2: Task-only training

Goal:

- disable AMP
- keep only task reward + smoothness + tracker feasibility
- train upper policy only

Success criteria:

- upper policy approaches box
- learns to produce stable, non-chaotic references

### Stage 3: Re-enable AMP

Goal:

- bring back AMP once the hierarchical control stack is stable

Success criteria:

- motion style improves without destroying task completion

### Stage 4: Scale env count and randomization

Only after the previous stages are stable:

- increase env count
- restore heavier domain randomization
- benchmark inference cost

## Concrete First Milestone

The best first milestone is not training.

It is:

- add `SonicTracker`
- make `carrybox` step once with frozen sonic decoder in the loop
- run `--num_envs 1`
- confirm:
  - correct observation shapes
  - correct lower history updates
  - correct reset behavior
  - stable torque generation

After that, the next milestone is:

- scripted token or fixed token
- observe whether the robot stays stable near the box

Only after that should PPO be turned back on.

## Summary

The minimal viable integration is:

- upper PPO action becomes `64`-dim token
- add a new batched `SonicTracker` wrapper
- keep task observations mostly unchanged
- replace `_compute_torques()` with:
  - upper token
  - frozen sonic decoder
  - sonic-style `joint_pos_target`
  - existing Isaac PD torque
- keep AMP unchanged at first
- add tracker-feasibility reward
- start with `1 -> 64 -> 128` envs, not `4096`

The biggest risks are:

- lack of batched inference path
- mismatch between sonic low-level assumptions and carrybox robot setup
- pickup phase being outside sonic's training distribution

If these are handled, this hierarchy is a reasonable and technically coherent
upgrade path for `carrybox`.
