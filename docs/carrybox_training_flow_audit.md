# CarryBox 训练链路检查与 Sonic 改动说明

## 1. 这份文档在回答什么

这份文档是对当前 `carrybox` 任务训练链路的一次代码级审查，目标是回答下面几个问题：

- 当前 `carrybox` 任务从参考数据到 reward，再到 PPO/AMP 更新，整条链路到底怎么走。
- 当前观测 `obs`、奖励函数、AMP、PPO 更新各自吃什么数据、在什么地方发生。
- 当前 Sonic 集成之后，控制链发生了哪些变化。
- 目前代码里有哪些已经确认的阻塞项、风险点和训练前需要先处理的地方。

这次检查不是只看代码，我还做了最小训练冒烟验证。

## 2. 这次实际检查了哪些文件

- `legged_gym/legged_gym/envs/g1/carrybox.py`
- `legged_gym/legged_gym/envs/g1/carrybox_config.py`
- `legged_gym/legged_gym/envs/g1/carrybox_resume_config.py`
- `legged_gym/legged_gym/envs/controllers/sonic_tracker.py`
- `legged_gym/legged_gym/envs/motionlib/motionlib_carrybox.py`
- `rsl_rl/rsl_rl/runners/him_on_policy_runner.py`
- `rsl_rl/rsl_rl/algorithms/him_ppo.py`
- `rsl_rl/rsl_rl/storage/him_rollout_storage.py`
- `rsl_rl/rsl_rl/modules/actor_critic.py`
- `rsl_rl/rsl_rl/modules/amp.py`

额外新增的训练 smoke 脚本：

- `legged_gym/legged_gym/scripts/test/smoke_train_carrybox.py`

## 3. 当前状态总览

先说结论。

当前仓库里的 `carrybox` 主配置还不适合直接正式训练，原因不是一处，而是三类问题叠在一起：

- 主任务 `carrybox` 当前默认会在环境初始化时直接报错。
  - 原因是 `carrybox_config.py` 里 `sonic.enabled = True`，但 `env.num_actions = 29`，而 `sonic.upper_action_dim = 64`。
  - `carrybox.py` 初始化时会检查两者是否一致，不一致就直接抛异常。

- `carrybox_resume` 也不是直接可训状态。
  - 它的环境本身能建起来，但 `carrybox_resume_config.py` 里 `runner.resume = True` 且 `resume_path = None`。
  - 因此 runner 创建时会在 `resume_path.format(...)` 这里报错。

- Sonic 集成链已经接通，但默认行为仍然是“实验态”，还不是“可直接正式开训”的稳态配置。
  - `carrybox_config.py` 里默认 `backend = "zeros"`，这表示即使把 64 维 action 配平了，默认也不会真的调用 Sonic decoder。
  - 真正的 `onnx` 模式虽然可以启动训练，但在当前 `carrybox` 状态分布下已经表现出明显的 OOD 迹象，最直接的信号是第一轮训练里 `torque_limits` 处罚非常大、episode 很短。

## 4. 这次实际跑过的 smoke 结果

为了不直接改主配置，我新增了一个最小训练脚本：

- `legged_gym/legged_gym/scripts/test/smoke_train_carrybox.py`

它会在内存里修正配置，然后跑 1 个 iteration 的 PPO smoke test。

### 4.1 Baseline smoke

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/smoke_train_carrybox.py \
  --mode baseline --num-envs 1 --iterations 1
```

结果：

- 成功完成 1 次迭代。
- actor obs: `738`
- privileged obs: `126`
- action dim: `29`
- amp obs: `600`

说明：

- 纯 baseline 链路本身是通的。
- 也就是说，`carrybox` 的环境逻辑、reward、AMP、PPO 主更新链没有根本性断裂。
- 当前真正阻塞 baseline 正式训练的，是 checked-in config 状态，而不是训练主循环本身。

### 4.2 Sonic zeros smoke

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/smoke_train_carrybox.py \
  --mode sonic_zeros --num-envs 1 --iterations 1
```

结果：

- 成功完成 1 次迭代。
- actor obs: `948`
- privileged obs: `161`
- action dim: `64`
- amp obs: `600`

说明：

- 只要把 action 维度和 obs 维度配平，`upper policy -> SonicTracker(zeros backend) -> PD -> physics -> PPO/AMP` 这条新链路是通的。
- 这个结果主要说明“接线没断”，不说明控制效果好。
- 因为 `zeros` backend 本质上只是给 Sonic 默认关节目标，没有真正经过 decoder。

### 4.3 Sonic ONNX smoke

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/smoke_train_carrybox.py \
  --mode sonic_onnx --num-envs 1 --iterations 1
```

结果：

- 成功完成 1 次迭代。
- actor obs: `948`
- privileged obs: `161`
- action dim: `64`
- amp obs: `600`
- 但第一轮训练里：
  - `Mean reward` 明显更差
  - `Mean episode length` 明显更短
  - `rew_torque_limits` 惩罚非常大
  - `value loss` 也非常高

说明：

- 从软件链路上说，`onnx` decoder 已经能接进训练。
- 但从控制分布上说，当前 `carrybox` 的上层 token 和运行状态，对 Sonic decoder 来说仍然不像它训练时见过的分布。
- 这和我们前面做的 decoder/encoder-decoder 验证并不矛盾。
  - 前面的 A/B 验证证明的是“接入正确”。
  - 这里暴露的是“输入分布不对”。

## 5. 当前 carrybox 的完整训练数据流

### 5.1 参考数据从哪里来

AMP 和 reference reset 依赖的参考数据由 `motionlib_carrybox.py` 加载。

数据源：

- `carrybox_config.py -> dataset.motion_file`
- 最终读到多个 `.pt` 轨迹文件

原始参考字段主要包括：

- `base_height`
- `base_position`
- `base_quat`
- `base_linear_velocity`
- `base_angular_velocity`
- `joint_position`
- `joint_velocity`
- `link_position`
- `box_pos_local`
- `contact_index`

`MotionLib.process_motions()` 会把这些字段转换成训练时真正要用的缓存：

- `motion_base_height`
- `motion_base_quat`
- `motion_base_pos`
- `motion_global_lin_vel`
- `motion_global_ang_vel`
- `motion_base_lin_vel`
- `motion_base_ang_vel`
- `motion_base_rot`
- `motion_dof_pos`
- `motion_dof_vel`
- `motion_end_effector_pos`
- `motion_box_pos`
- `motion_box_pos_global`

其中有几点很重要：

- `base_linear_velocity` 和 `base_angular_velocity` 在当前实现里并不是直接使用，而是通过 `base_position` / `base_quat` 重新差分得到。
- `AMP` 当前并不直接吃 `joint_velocity`。
- `AMP` 当前也不直接吃世界系 `base_position`。

### 5.2 参考数据在训练里怎么用

参考数据主要走两条线。

第一条线是 reset/reference state init：

- `carrybox.py` 的 `_reset_ref_state_init()` / `_reset_hybrid_state_init()`
- 通过 `MotionLib.get_motion_state()` / `get_obj_motion_state()` / `get_goal_motion_state()`
- 直接把 root state、dof、box state、platform state 设到仿真里

第二条线是 expert AMP：

- runner 在训练阶段调用 `motionlib.get_expert_obs(batch_size)`
- 这个函数会从 motion dataset 随机采样窗口
- 生成 `window_length = 10` 的 expert AMP observation

## 6. 当前 carrybox 的观测 obs 是怎么构成的

### 6.1 Actor obs

在 `carrybox.py -> compute_observations()` 里，actor 当前一步的 proprio 由下面这些量拼接：

- `base_ang_vel * obs_scales.ang_vel`
- `projected_gravity`
- `(dof_pos - default_dof_pos) * obs_scales.dof_pos`
- `dof_vel * obs_scales.dof_vel`
- `end_effector_pos`
- `self.actions`

然后再拼上 `task_obs_actor`，并且保留 6 帧历史。

所以当前 actor obs 结构是：

`6 * (proprio + task_obs_actor)`

baseline 下维度：

- proprio: `108`
- task: `15`
- actor total: `6 * (108 + 15) = 738`

Sonic 64 维 action 下维度：

- proprio: `143`
- task: `15`
- actor total: `6 * (143 + 15) = 948`

这里最关键的语义变化是：

- baseline 时，`self.actions` 是 `29` 维关节目标偏移。
- Sonic 时，`self.actions` 变成 `64` 维上层 token。

这意味着：

- 当前 actor obs 中的“上一动作”语义，在 Sonic 模式下已经从低层 joint-space action 变成了高层 token。
- 当前代码没有把 `lower_actions` 直接喂回 actor。

### 6.2 Critic obs

critic obs 是单帧，不堆历史。

结构是：

- actor proprio 同构的一步状态
- 再额外加 `base_lin_vel`
- 再加 `task_obs_critic`

baseline 下：

- privileged obs: `126`

Sonic 64 维 action 下：

- privileged obs: `161`

### 6.3 Task obs

`task_obs_actor` 和 `task_obs_critic` 都由下面这几部分组成：

- `box_pos_local`: `3`
- `box_rot_6d_local`: `6`
- `box_size`: `3`
- `goal_pos_local`: `3`

总共 `15` 维。

但 actor 和 critic 的版本不一样：

- critic 看到的是干净的 ground-truth task state
- actor 看到的是退化后的版本

actor 的退化逻辑包括：

- coarse localization 偏移
- 是否能看到 tag 的 mask
- 已经看过 tag 之后的保持逻辑
- 位置噪声
- 朝向噪声

所以当前任务不是“完全不看箱子”，而是：

- actor 直接吃 GT 派生的伪感知 task obs
- critic 吃更干净的 privileged task obs

这本质上是 asymmetric actor-critic，不是真视觉闭环。

## 7. 当前 reward 和 termination 怎么走

### 7.1 当前真正启用的 reward 项

在 `carrybox_config.py` 里当前非零的 reward scale 主要是：

正则项：

- `dof_acc`
- `action_rate`
- `torques`
- `dof_vel`
- `dof_pos_limits`
- `dof_vel_limits`
- `torque_limits`

任务项：

- `walk_task`
- `carryup_task`
- `relocation_task`
- `standup_task`

这些 scale 在 `_prepare_reward_function()` 里会先乘上 `dt`。

### 7.2 任务 reward 的阶段语义

`walk_task`

- 鼓励机器人朝箱子走
- 约束朝向箱子的 heading
- 到达阈值以后给满额

`carryup_task`

- 鼓励双手接近箱子
- 鼓励把箱子抬到目标高度

`relocation_task`

- 鼓励机器人和箱子一起朝目标移动
- 奖励面向目标、朝目标移动、箱子靠近目标
- 只有箱子已经离开起始平台或已经被明显搬离时才生效

`standup_task`

- 只有 `success_buf = True` 后才生效
- 鼓励机器人在放置成功后站稳

### 7.3 termination

`check_termination()` 里的主要 reset 条件：

- time out
- 头部高度过低
- root 高度过低
- 机身 roll / pitch 过大
- 某些刚体速度过大
- hip yaw link 高度过低
- 可选 box termination

成功条件 `success_buf` 是：

- 箱子姿态足够正
- 箱子足够接近目标位

## 8. 当前 AMP 怎么用

### 8.1 AMP observation 组成

AMP 单帧 observation 由这几部分拼接：

- `base_height`: `1`
- `dof_pos`: `29`
- `end_effector_pos`: `15`
- `box_pos_local`: `3`
- `base_lin_vel`: `3`
- `base_ang_vel`: `3`
- `base_rot`: `6`

总共：

- `60` 维单帧
- `10` 帧窗口
- `600` 维输入给判别器

当前 AMP 有一个很关键的事实：

- `joint_velocity` 没有进入当前判别器输入
- `compute_amp_observations()` 里虽然取了 `dof_vel`，但没有拼进去
- expert AMP 同样只拼 `dof_pos`，不拼 `dof_vel`

也就是说，现在的 AMP 约束的是“姿态、末端、箱子相对位置、根部局部运动学”，而不是完整的关节速度风格。

### 8.2 Runtime AMP

环境每个 step 的 `post_physics_step()` 里会调用：

- `compute_amp_observations()`

生成 policy rollout 对应的 `amp_obs_buf`。

这个 AMP 是对“执行后的真实运动”做编码，所以：

- baseline 下它约束的是 PD 执行后的机器人运动
- Sonic 下它约束的是 Sonic lower tracker + PD 执行后的机器人运动

这点是合理的，也是 Sonic 集成后最好保留的一部分。

### 8.3 Expert AMP

`him_ppo.update()` 里每个 mini-batch 都会调用：

- `motion_buffer.get_expert_obs(batch_size)`

得到 expert AMP state，然后和 rollout AMP state 一起送进判别器。

### 8.4 AMP reward 和总 reward 的合成

runner 中会先算：

- `amp_reward = self.alg.amp.predict_reward(amp_state) * 0.5`

然后再做：

- `combined_reward = amp.combine_reward(amp_reward, raw_rewards)`

而 `combine_reward()` 又使用：

- `amp_coef = 0.25`

所以当前实际流程是：

- 先把 AMP reward 乘 `0.5`
- 再以 `0.25 / 0.75` 和 task reward 混合

这意味着：

- 代码里真实进入 PPO 的 AMP 奖励强度，比只看 `amp_coef = 0.25` 直觉上还要更弱

## 9. PPO 更新链路怎么走

### 9.1 Rollout

`HIMOnPolicyRunner.learn()` 每个 rollout step 做：

1. `actions = self.alg.act(obs, critic_obs)`
2. `env.step(actions)`
3. 取回：
   - `obs`
   - `privileged_obs`
   - `raw_rewards`
   - `dones`
   - `termination_privileged_obs`
   - `amp_state`
4. `amp_reward = self.alg.amp.predict_reward(amp_state) * 0.5`
5. `rewards = amp.combine_reward(amp_reward, raw_rewards)`
6. `process_env_step(...)`

### 9.2 Storage

`HIMRolloutStorage` 额外存了这些 HIMPPO 需要的量：

- `next_critic_observations`
- `amp_observations`
- `mu`
- `sigma`

它的 mini-batch 生成器会同时产出：

- `obs_batch`
- `next_obs_batch`
- `critic_obs_batch`
- `next_critic_obs_batch`
- `amp_obs_batch`
- PPO 相关的 action / value / advantage

### 9.3 Update

`him_ppo.update()` 的总 loss 由几块组成：

- PPO surrogate loss
- value loss
- entropy regularization
- smoothness loss
- AMP discriminator loss

其中 smoothness loss 是额外的一块：

- 用当前 obs 和 next obs 做线性插值
- 约束 policy / value 在插值状态附近不要变化太剧烈

### 9.4 当前 PPO/AMP 实现里值得注意的细节

- `shortreturns` 在 storage 里会计算，但当前 `update()` 里没有实际使用。
- `loss.backward()` 之后只对 `actor_critic.parameters()` 做了 `clip_grad_norm_`。
  - 但 optimizer 同时也在更新 AMP trunk/head。
  - 这意味着 AMP 参数当前没有做同样的 grad clip。
- 这不一定是致命 bug，但它是一个实现细节，需要心里有数。

## 10. 当前 Sonic 集成到底改了什么

### 10.1 控制链从原来变成了什么

原 baseline 控制链：

`policy(29D action) -> joint_pos_target -> PD -> torque -> Isaac Gym`

当前 Sonic 集成后的控制链：

`upper policy(64D token) -> SonicTracker -> lower_actions(29D) -> joint_pos_target -> PD -> torque -> Isaac Gym`

### 10.2 SonicTracker 当前做了什么

`legged_gym/legged_gym/envs/controllers/sonic_tracker.py` 当前负责：

- 维护 Sonic lower policy 需要的 10 帧历史
- 把高层 token 和低层历史拼成 decoder 输入
- 调 `model_decoder.onnx`
- 把 decoder 输出的 `29D lower action` 转成 `joint_pos_target`
- 维护 IsaacLab 和 MuJoCo 的 joint order 映射

支持三个 backend：

- `zeros`
- `passthrough`
- `onnx`

### 10.3 Sonic 模式下观测和奖励语义有什么变化

变化最大的不是 torque 计算，而是 `self.actions` 的语义变化：

- baseline: `self.actions = 29D joint offset`
- Sonic: `self.actions = 64D upper token`

这会直接影响：

- actor obs
- critic obs
- `action_rate` reward

也就是说，`action_rate` 在 Sonic 模式下惩罚的是 token 跳变，不是 lower action 跳变。

当前代码里：

- `lower_actions` 会被保存
- 但没有直接进入 obs
- 也没有单独对应的 reward 正则项

这是当前 Sonic 设计里最值得补的一点。

### 10.4 现在 Sonic 相关最重要的现实问题

问题 1：

- `carrybox_config.py` 默认 `sonic.enabled = True`
- 但 `env.num_actions = 29`
- 同时 `sonic.upper_action_dim = 64`
- 这会让主任务 `carrybox` 直接无法启动

问题 2：

- 默认 `backend = "zeros"`
- 所以哪怕把维度修好了，默认也不会用真实 decoder

问题 3：

- `SonicTracker._decode_lower_actions_onnx()` 当前是逐环境循环跑 ONNX，而不是 batched inference
- 这对大规模 RL 并行环境会明显拖吞吐

问题 4：

- `use_sonic_pd_gains = False`
- 也就是说当前 Sonic 模式下，即使调用了真实 decoder，底层 PD 增益默认还是 carrybox 的 PD，不是 Sonic 部署链自己的增益

问题 5：

- `strict_model_load = False`
- 如果模型路径错了或 observation config 解析失败，当前逻辑会回退到 `zeros` backend
- 这对于实验排查不够“显式失败”，容易让人误以为自己在跑 decoder，实际却在跑占位逻辑

## 11. 这次检查后，我认为训练前必须明确的事

### 11.1 先把配置拆干净

我不建议继续让一个 `carrybox` 配置同时兼容 baseline 和 Sonic。

更稳的做法是拆成两个显式任务：

- `carrybox_baseline`
- `carrybox_sonic`

至少要保证：

- baseline 配置里 `sonic.enabled = False`
- sonic 配置里 `num_actions = 64`
- 同时重新计算 `num_proprio_obs / num_actor_obs / num_privileged_obs`

### 11.2 现在不建议直接拿默认 carrybox 正式开训

因为默认主配置当前同时有两个问题：

- 起不来
- 就算强行修起维度，默认还是 `zeros` backend

### 11.3 Sonic 正式训练前，建议先补这些东西

- 给 Sonic 模式加 lower-level regularization
  - 例如 `lower_action_rate`
  - 或 `joint_tracking_error`
  - 或 `||joint_pos_target - dof_pos||`

- 明确决定是否用 Sonic 自己的 PD gains
  - 如果目标是贴近部署链，更建议单独试一次 `use_sonic_pd_gains = True`

- 把 `strict_model_load` 设成 `True`
  - 训练阶段宁可早崩，也不要悄悄回退成 `zeros`

- 把 ONNX 推理改成 batched
  - 当前逐环境循环对后面多环境训练不友好

- 明确高层是否真的要 50 Hz 出 token
  - 当前 `upper_action_hold_steps = 1`
  - 这意味着高层还是每步更新
  - 如果目标是层级控制，后面更合理的是让高层频率比低层更低

## 12. 当前我对“能不能正式训练”的建议

如果今天就要开始跑，我建议按这个顺序：

第一步：

- 用 `smoke_train_carrybox.py --mode baseline` 继续确认基线链

第二步：

- 建一个单独的 `carrybox_sonic` 配置
- 不要直接改默认 `carrybox`

第三步：

- 先用 `sonic_zeros`
- 确认新的 64 维 obs / action / runner 配置稳定

第四步：

- 再切到 `sonic_onnx`
- 观察 `torque_limits`、episode length、value loss

第五步：

- 如果 `sonic_onnx` 仍然维持当前这种大 torque penalty 和短 episode
- 优先改 reward / obs / token regularization
- 暂时不要直接上大规模正式训练

## 13. 当前最重要的结论

一句话总结：

- `carrybox` 的 baseline 训练链本身是通的。
- 当前 checked-in 的主配置不自洽，所以默认命令不能直接训练。
- Sonic 集成的软件链已经接通，`zeros` 和 `onnx` 都能在 patched 配置下跑 1 iteration。
- 但 Sonic ONNX 目前表现出明显的分布不匹配迹象，因此在正式训练前，最好先把配置拆分、lower regularization、strict model loading 和 batched inference 这些基础问题处理掉。
