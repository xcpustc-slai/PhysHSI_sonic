# Carrybox AMP Dataset And Data Flow

本文档说明 `carrybox` 任务中 reference motion 数据的字段含义，以及这些字段在 `play_dataset`、环境 reset、AMP expert observation、AMP 判别器和最终奖励中的完整数据流。

## 1. 入口和主链路

常用入口：

- `play dataset`
  - `cd legged_gym`
  - `python legged_gym/scripts/play.py --task carrybox --play_dataset`
- `train`
  - `cd legged_gym`
  - `python legged_gym/scripts/train.py --task carrybox --headless`

主代码位置：

- `legged_gym/legged_gym/envs/motionlib/motionlib_carrybox.py`
- `legged_gym/legged_gym/envs/g1/carrybox.py`
- `legged_gym/legged_gym/envs/g1/carrybox_config.py`
- `rsl_rl/rsl_rl/runners/him_on_policy_runner.py`
- `rsl_rl/rsl_rl/algorithms/him_ppo.py`
- `rsl_rl/rsl_rl/modules/amp.py`

训练主链路可以概括为：

1. `train.py` 创建 `carrybox` 环境和 `HIMOnPolicyRunner`
2. `carrybox.py` 在环境初始化时创建 `MotionLib`
3. `MotionLib` 读取 `.pt` 参考动作，整理成统一缓存
4. 环境每步仿真后构造 policy-side AMP observation
5. `MotionLib` 随机采样 expert-side AMP observation
6. AMP 判别器区分 `policy obs` 和 `expert obs`
7. 判别器输出再转成 imitation reward，并与 task reward 混合

## 2. `curr_data` 字典字段说明

`curr_data` 在 `MotionLib.load_motions()` 中由 `torch.load(...)` 读取。一个典型 `carrybox` 轨迹文件包含这些 key：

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

下面按字段说明。

### 2.1 `base_height`

- 形状：`[T]`
- 含义：机器人根部相对支撑面的高度特征，不等同于 `base_position[:, 2]`
- 参考系：更接近“相对地面/相对支撑”的标量，不是世界系绝对高度
- 在当前代码中的用途：
  - 直接存入 `motion_base_height`
  - 用于 AMP expert observation
  - 用于通过 `motion_base_z_bias` 重建 reference reset 时的根部高度

重要结论：

- 这项数据不是多余的。
- 它对应的是 AMP 要学的“身体离地高度风格”。
- 在运行时，policy-side AMP 也不是直接用 `root z`，而是用 `root z - foot z` 的相对高度作为对应量。

### 2.2 `base_position`

- 形状：`[T, 3]`
- 含义：根部在世界系中的位置轨迹
- 参考系：世界系
- 在当前代码中的用途：
  - 直接存入 `motion_base_pos`
  - `play_dataset` 时直接写回 `root_states[:, 0:3]`
  - reset 到 reference state 时作为根部位置来源
  - 通过有限差分重新计算 `motion_global_lin_vel`
  - 与 `box_pos_local` 相加，得到 `motion_box_pos_global`

重要结论：

- `base_position` 不直接进入 AMP 判别器输入。
- 它主要负责提供绝对轨迹和派生速度。

### 2.3 `base_quat`

- 形状：`[T, 4]`
- 含义：根部姿态四元数
- 参考系：世界系姿态
- 在当前代码中的用途：
  - 直接存入 `motion_base_quat`
  - `play_dataset` 时直接写回 `root_states[:, 3:7]`
  - reset 到 reference state 时恢复根部朝向
  - 去掉 heading 后生成 `motion_base_rot`
  - 通过 Euler 差分重新计算 `motion_global_ang_vel`
  - 把 global velocity、末端位置、箱子相对位置都旋转到 body frame

重要结论：

- `base_quat` 也不直接原样进 AMP。
- AMP 实际使用的是它派生出的：
  - `base_rot`
  - body-frame `base_lin_vel`
  - body-frame `base_ang_vel`
  - body-frame `end_effector_pos`
  - body-frame `box_pos`

### 2.4 `base_linear_velocity`

- 形状：`[T, 3]`
- 含义：导出器保存的根部线速度
- 参考系：从实测比对看，是世界系速度
- 在当前代码中的用途：
  - 当前 `motionlib_carrybox.py` 没有直接读取它
  - 当前版本训练和 `play_dataset` 都依赖 `MotionLib` 自己根据 `base_position` 重新差分得到的 `motion_global_lin_vel`

重要结论：

- 这个字段在当前 `carrybox` 代码里是“未直接消费”的冗余字段。
- 它对调试和校验有价值，但不参与当前 AMP 数据流。

本地验证结论：

- `base_linear_velocity` 与 `finite-diff(base_position)` 的平均误差约为 `1e-6`
- 与 `motion_global_lin_vel` 的平均误差约为 `1e-4`
- 与 local/body-frame `motion_base_lin_vel` 的误差约为 `1e-1`

因此可以认为：

- 原始 `base_linear_velocity` 是世界系量
- 当前训练使用的是由 `base_position` 重算并再转到 body frame 的速度

### 2.5 `base_angular_velocity`

- 形状：`[T, 3]`
- 含义：导出器保存的根部角速度
- 参考系：从实测比对看，是世界系角速度
- 在当前代码中的用途：
  - 当前 `motionlib_carrybox.py` 没有直接读取它
  - 当前版本训练和 `play_dataset` 都依赖 `MotionLib` 根据 `base_quat` 重新差分得到的 `motion_global_ang_vel`

重要结论：

- 这个字段和 `base_linear_velocity` 一样，当前代码不直接消费。
- AMP 真正使用的是 `motion_base_ang_vel`，即 body-frame 角速度。

本地验证结论：

- `base_angular_velocity` 与 `motion_global_ang_vel` 的平均误差约为 `1e-3`
- 与 local/body-frame `motion_base_ang_vel` 的误差约为 `1e-1`

### 2.6 `joint_position`

- 形状：`[T, 29]`
- 含义：机器人关节角
- 参考系：关节空间
- 在当前代码中的用途：
  - 通过 joint mapping 存入 `motion_dof_pos`
  - `play_dataset` 直接回放
  - reference reset 初始化机器人姿态
  - AMP expert observation 直接使用

### 2.7 `joint_velocity`

- 形状：`[T, 29]`
- 含义：机器人关节角速度
- 参考系：关节空间
- 在当前代码中的用途：
  - 通过 joint mapping 存入 `motion_dof_vel`
  - `play_dataset` 直接回放
  - reference reset 初始化 `dof_vel`

重要结论：

- 当前 `carrybox` AMP 判别器并没有使用 `joint_velocity`。
- `compute_amp_observations()` 里虽然取了 `dof_vel`，但没有拼进 `current_amp_obs`。
- 所以它参与 reference playback 和 reset，但不参与当前 AMP 判别。

### 2.8 `link_position`

- 形状：`[T, N, 3]`
- 当前数据中常见为 `N = 6`
- 含义：关键 link 的世界系位置
- 在当前代码中的用途：
  - `MotionLib` 只读取前 5 个 link，对应：
    - `left_palm_link`
    - `right_palm_link`
    - `left_ankle_pitch_link`
    - `right_ankle_pitch_link`
    - `keyframe_head_joint`
  - 读入后旋转到 body frame，展平成 `motion_end_effector_pos`
  - AMP expert observation 直接使用

重要结论：

- 当前 `carrybox` 只消费前 5 个关键点位置。
- 如果 `link_position` 里有第 6 个点，当前版本会忽略。

### 2.9 `box_pos_local`

- 形状：`[T, 3]`
- 含义：箱子相对机器人根部的局部位置
- 参考系：机器人局部坐标系
- 在当前代码中的用途：
  - 存入 `motion_box_pos`
  - 与 `motion_base_pos` 相加生成 `motion_box_pos_global`
  - reset 箱子状态
  - AMP expert observation 直接使用
  - 对过远的箱子位置做距离裁剪，保持 AMP 关注近距离人箱关系

重要结论：

- `carrybox` 和纯 locomotion 不同，AMP 不只学机器人动作，还学“机器人和箱子的相对几何关系”。

### 2.10 `contact_index`

- 形状：标量
- 含义：`pickUp` 轨迹中接触/拿起箱子的关键帧索引
- 在当前代码中的用途：
  - 仅在 `pickUp` skill 的 `get_obj_motion_state()` 中使用
  - 用来判断平台是否应当被设置，以及平台位置应取哪一帧

重要结论：

- `contact_index` 不进入 AMP 判别器。
- 它服务于 object reset 和任务阶段逻辑。

## 3. `MotionLib` 如何把原始数据加工成训练可用格式

### 3.1 读取和统一缓存

`MotionLib.load_motions()` 会按 `carrybox.yaml` 中的 skill 列表读取各个 `.pt` 文件，然后在 `process_motions()` 中把所有轨迹整理到统一的大缓存里。

当前 `carrybox` 的 skill 有：

- `pickUp`
- `putDown`
- `carryWith`
- `loco`

### 3.2 关键中间缓存

`process_motions()` 构建的主要缓存包括：

- `motion_base_height`
- `motion_base_pos`
- `motion_base_quat`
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
- `motion_base_z_bias`

### 3.3 派生关系

下面是原始字段到中间缓存的关键派生关系。

#### `base_height -> motion_base_height`

直接拷贝。

#### `base_position -> motion_base_pos`

直接拷贝。

#### `base_position -> motion_global_lin_vel`

不是读取原始 `base_linear_velocity`，而是重新做差分：

- `motion_global_lin_vel[t] = (base_position[t+1] - base_position[t]) * fps`

#### `base_quat -> motion_global_ang_vel`

不是读取原始 `base_angular_velocity`，而是：

1. 四元数转 Euler
2. 做 `unwrap`
3. 用差分得到角速度

#### `base_quat -> motion_base_rot`

步骤：

1. 从 `base_quat` 提取 heading inverse
2. 去掉 yaw heading
3. 用 `quat_to_tan_norm` 表示成 6 维姿态特征

这个 6 维特征正是 AMP 输入的一部分。

#### `joint_position -> motion_dof_pos`

通过 joint mapping 按环境 DOF 顺序重排后存入。

#### `joint_velocity -> motion_dof_vel`

同样经过 joint mapping 存入。

#### `link_position -> motion_end_effector_pos`

只取前 5 个关键点，然后旋转到 body frame，再展平成 `15` 维。

#### `box_pos_local -> motion_box_pos`

先直接存入，再根据 `base_quat` 旋转到 body frame，并在水平距离超过 `thresh_robot2object` 时做裁剪。

#### `box_pos_local + base_position -> motion_box_pos_global`

用于 `play_dataset` 和 reset 箱子。

#### `base_position` 和 `base_height` -> `motion_base_z_bias`

定义为：

- `motion_base_z_bias = base_position_z - base_height`

这个量的作用是：

- reset 到 reference state 时，可以把世界系 `z` 恢复成与训练地面定义一致的相对高度

## 4. 数据流总览

下面按实际功能拆分数据流。

### 4.1 数据流 A: `play_dataset`

入口：

- `play.py`
- `args.play_dataset == True`
- `env.play_dataset_step(i)`

执行过程：

1. `play.py` 调用 `env.play_dataset_step(i)`
2. `carrybox.py` 从 `MotionLib` 读出当前 `time` 对应的处理后缓存
3. 直接写回 simulator state

写回的量包括：

- `motion_base_pos -> root_states[:, 0:3]`
- `motion_base_quat -> root_states[:, 3:7]`
- `motion_global_lin_vel -> root_states[:, 7:10]`
- `motion_global_ang_vel -> root_states[:, 10:13]`
- `motion_dof_pos -> dof_pos`
- `motion_dof_vel -> dof_vel`
- `motion_box_pos_global -> box_states[:, 0:3]`

作用：

- 纯可视化 / 调试参考动作
- 用来检查 reference 数据本身是否合理
- 不参与 AMP loss

注意：

- `play_dataset` 用的是全局速度 `motion_global_lin_vel` / `motion_global_ang_vel`
- 它不是判别器真正吃进去的局部特征

### 4.2 数据流 B: reference reset 初始化

入口：

- 环境 reset 时的 `_reset_ref_state_init()`
- `_reset_boxes()`

#### 机器人 reference reset

流程：

1. 按 skill 概率采样 skill
2. `sample_motions(skill, num_envs)` 采样轨迹 id
3. `sample_time_rsi(skill, motion_ids)` 采样轨迹时间
4. `get_motion_state(...)` 返回：
   - `root_pos`
   - `root_quat`
   - `root_lin_vel`
   - `root_ang_vel`
   - `dof_pos`
   - `dof_vel`
   - `ee_pos`
5. 写回环境状态

这里各字段的作用：

- `base_position`
  - 经 `motion_base_pos` 和 `motion_base_z_bias` 重建 `root_pos`
- `base_quat`
  - 恢复 `root_quat`
- `joint_position`
  - 恢复 `dof_pos`
- `joint_velocity`
  - 恢复 `dof_vel`

作用：

- 把环境随机初始化到 reference motion 附近
- 降低从完全随机状态启动的难度
- 提高 `carrybox` 这类阶段性任务的训练效率

#### 箱子 reference reset

流程：

1. `_reset_boxes()` 调用 `get_obj_motion_state(skill, motion_ids, motion_times)`
2. 返回：
   - `box_pos`
   - `box_quat`
   - `is_set_platform`
   - `platform_pos`
3. 写回 `box_states`

这里关键字段的作用：

- `box_pos_local`
  - 提供人箱相对位置
  - 与 `base_position` 合成 `motion_box_pos_global`
- `contact_index`
  - 只在 `pickUp` 中决定平台阶段逻辑

### 4.3 数据流 C: policy-side AMP observation

入口：

- `env.step(actions)`
- `post_physics_step()`
- `compute_amp_observations()`

运行时单帧 AMP observation 由这些量拼接而成：

- `base_height`
- `dof_pos`
- `end_effector_pos`
- `box_pos_local`
- `base_lin_vel`
- `base_ang_vel`
- `root_rot_obs`

对应维度：

- `1 + 29 + 15 + 3 + 3 + 3 + 6 = 60`

在配置中：

- `num_one_step_obs = 60`
- `window_length = 10`
- `num_obs = 600`

运行时实现细节：

- `base_height`
  - 用 `root z - foot z` 得到相对高度
- `dof_pos`
  - 当前机器人关节角
- `end_effector_pos`
  - 手、脚、头相对 pelvis 的局部位置
- `box_pos_local`
  - 箱子相对 pelvis 的局部位置，并做距离裁剪
- `base_lin_vel`
  - pelvis frame 下的线速度
- `base_ang_vel`
  - pelvis frame 下的角速度
- `root_rot_obs`
  - 去掉 heading 后的 6 维姿态特征

重要细节：

- 代码里取了 `dof_vel`，但没有拼进 `current_amp_obs`
- 代码里还算了 `box_height`，但也没有拼进去
- 所以当前 `carrybox` AMP 真正约束的是：
  - 关节角
  - 末端几何
  - 人箱相对位置
  - 根部相对高度
  - 根部局部速度
  - 根部去 heading 姿态

历史缓冲：

- `self.amp_obs_buf = [过去 9 帧, 当前 1 帧]`
- 每步把最早一帧丢掉，再拼接当前帧

作用：

- 这是 policy rollout 提供给 AMP 判别器的“agent sample”

### 4.4 数据流 D: expert-side AMP observation

入口：

- `motionlib.get_expert_obs(batch_size)`

流程：

1. 从所有 motion clip 中按权重采样轨迹
2. 在 clip 内随机采样时间
3. 用 `fps / env_fps` 构造 `window_length` 帧历史
4. 对每一帧做插值
5. 拼接为 `600` 维 AMP expert observation

expert side 使用的字段是：

- `motion_base_height`
- `motion_dof_pos`
- `motion_end_effector_pos`
- `motion_box_pos`
- `motion_base_lin_vel`
- `motion_base_ang_vel`
- `motion_base_rot`

注意：

- `motion_base_pos` 不直接进入 expert AMP observation
- `motion_global_lin_vel` / `motion_global_ang_vel` 也不直接进入 expert AMP observation
- 真正送入判别器的是局部、去绝对世界依赖后的特征

### 4.5 数据流 E: AMP 判别器训练

入口：

- `HIMOnPolicyRunner.learn()`
- `HIMPPO.update()`

流程：

1. 环境每步 `env.step(actions)` 返回 `amp_state`
2. runner 调用 `self.alg.process_amp_state(amp_state)`
3. rollout buffer 把 `amp_state` 存进 `amp_observations`
4. update 时：
   - 从 rollout buffer 取 `amp_obs_batch`
   - 从 `motionlib.get_expert_obs(...)` 取 `amp_expert_obs_batch`
5. `AMP.compute_loss(agent_obs, expert_obs)` 训练判别器

判别器目标：

- `expert_d -> +1`
- `policy_d -> -1`

也就是：

- expert motion 被判为“真”
- policy motion 被判为“假”

作用：

- 逼迫 policy 生成与参考动作分布相似的 AMP observation 序列

### 4.6 数据流 F: AMP reward

入口：

- `HIMOnPolicyRunner.learn()`

流程：

1. runner 拿到 `amp_state`
2. 调用 `amp.predict_reward(amp_state, ...)`
3. 得到 imitation reward
4. 再用 `amp.combine_reward(amp_reward, raw_rewards)` 与 task reward 混合

当前 `carrybox` 配置：

- `amp_coef = 0.25`

因此最终 reward 形式是：

- `final_reward = 0.25 * amp_reward + 0.75 * task_reward`

runner 中还额外做了：

- `amp_reward = predict_reward(...) * 0.5`

作用：

- task reward 负责“完成搬箱子任务”
- AMP reward 负责“动作风格和参考动作相似”

## 5. 按字段汇总数据流

下面按原始字段汇总“从 dataset 到训练”的完整路径。

### 5.1 `base_height`

数据流：

1. `.pt/base_height`
2. `MotionLib.motion_base_height`
3. `get_expert_obs()` 直接拼入 expert AMP observation
4. `get_motion_state()` 通过 `motion_base_z_bias` 参与 reference reset 的 `root_pos z`
5. 运行时 `compute_amp_observations()` 用 `root z - foot z` 构造 policy 对应量
6. expert 和 policy 两侧在判别器中对齐

作用：

- 约束身体离地高度风格
- 保证参考 reset 时的相对高度合理

### 5.2 `base_position`

数据流：

1. `.pt/base_position`
2. `MotionLib.motion_base_pos`
3. 差分得到 `motion_global_lin_vel`
4. 与 `box_pos_local` 合成 `motion_box_pos_global`
5. `play_dataset_step()` 直接回放
6. `get_motion_state()` 恢复 reference root position
7. 不直接进入 AMP 判别器

作用：

- 提供绝对轨迹
- 提供全局速度派生基础
- 提供人箱全局关系恢复基础

### 5.3 `base_quat`

数据流：

1. `.pt/base_quat`
2. `MotionLib.motion_base_quat`
3. 差分得到 `motion_global_ang_vel`
4. 去 heading 得到 `motion_base_rot`
5. 把 global velocity、末端位置、箱子相对位置转为 local/body frame
6. `play_dataset_step()` 回放
7. `get_motion_state()` 恢复 reference root orientation
8. `get_expert_obs()` 通过 `motion_base_rot`、`motion_base_lin_vel`、`motion_base_ang_vel` 间接参与 AMP

作用：

- 提供朝向
- 生成局部速度和去 heading 姿态特征

### 5.4 `base_linear_velocity`

数据流：

1. `.pt/base_linear_velocity`
2. 当前 `carrybox` 代码未直接读取
3. 功能上被 `base_position -> finite difference -> motion_global_lin_vel` 替代

作用：

- 当前版本主要是冗余导出字段
- 可用于校验数据质量

### 5.5 `base_angular_velocity`

数据流：

1. `.pt/base_angular_velocity`
2. 当前 `carrybox` 代码未直接读取
3. 功能上被 `base_quat -> Euler unwrap -> finite difference -> motion_global_ang_vel` 替代

作用：

- 当前版本主要是冗余导出字段
- 可用于校验数据质量

### 5.6 `joint_position`

数据流：

1. `.pt/joint_position`
2. joint mapping 后写入 `motion_dof_pos`
3. `play_dataset_step()` 回放
4. `get_motion_state()` 恢复 reference `dof_pos`
5. `get_expert_obs()` 直接进入 AMP expert observation
6. 运行时 `compute_amp_observations()` 用当前 `dof_pos` 作为 policy-side 对应量

作用：

- 约束整体姿态风格

### 5.7 `joint_velocity`

数据流：

1. `.pt/joint_velocity`
2. joint mapping 后写入 `motion_dof_vel`
3. `play_dataset_step()` 回放
4. `get_motion_state()` 恢复 reference `dof_vel`
5. 当前 AMP expert observation 不使用
6. 当前 policy-side AMP observation 也不使用

作用：

- 用于 playback 和 reset
- 当前不参与判别器

### 5.8 `link_position`

数据流：

1. `.pt/link_position`
2. 取前 5 个关键点写入 `motion_end_effector_pos`
3. 旋转到 body frame
4. `get_expert_obs()` 直接进入 AMP expert observation
5. 运行时 `compute_amp_observations()` 计算当前末端相对位置作为 policy-side 对应量

作用：

- 约束手、脚、头的空间布局和动作风格

### 5.9 `box_pos_local`

数据流：

1. `.pt/box_pos_local`
2. 写入 `motion_box_pos`
3. 与 `motion_base_pos` 合成 `motion_box_pos_global`
4. `motion_box_pos` 在 expert AMP observation 中直接使用
5. `motion_box_pos_global` 在 `play_dataset` 和 reset 箱子时使用
6. 运行时 `compute_amp_observations()` 计算当前箱子相对位置作为 policy-side 对应量

作用：

- 约束人箱相对关系
- 对 `carrybox` 是 AMP 的核心输入之一

### 5.10 `contact_index`

数据流：

1. `.pt/contact_index`
2. 仅在 `pickUp` 中写入 `MotionLib.contact_index`
3. `get_obj_motion_state()` 中决定平台是否启用、平台位置取哪一帧
4. 不进入 AMP observation

作用：

- 为 pick-up 阶段的物体/平台状态恢复提供时序语义

## 6. 当前 `carrybox` AMP 实际学到的是什么

如果只看当前实现，AMP 并不是在学“绝对世界坐标轨迹”，而是在学下面这些更稳定的特征：

- 身体相对支撑面的高度
- 29 个关节角
- 5 个关键末端点的局部位置
- 箱子相对机器人的局部位置
- pelvis/body frame 下的线速度和角速度
- 去掉 heading 后的根部姿态

换句话说，当前 `carrybox` AMP 更接近在学：

- 动作风格
- 身体构型
- 手脚空间关系
- 人和箱子的几何关系

而不是直接记忆世界系里的绝对路径。

## 7. 当前版本里“看起来有，但实际上没进 AMP”的字段

以下字段在当前 `carrybox` 版本中不直接进入 AMP 判别器：

- `base_position`
- `base_quat`
- `base_linear_velocity`
- `base_angular_velocity`
- `joint_velocity`
- `contact_index`

其中：

- `base_position` / `base_quat`
  - 很重要，但它们主要通过派生特征参与 AMP
- `base_linear_velocity` / `base_angular_velocity`
  - 当前完全被重算路径替代
- `joint_velocity`
  - 当前只参与 reset 和 playback
- `contact_index`
  - 当前只参与 pick-up 阶段物体逻辑

## 8. 当前版本里一个容易忽略的点

`motionlib_carrybox.py` 里定义了 `get_amp_hist_obs()`，它能按给定 `skill/motion_ids/motion_times` 生成一段历史 AMP observation。

但在当前 `carrybox` 训练代码里，真正被调用的是：

- `get_expert_obs(batch_size)`

而不是 `get_amp_hist_obs(...)`。

也就是说：

- `get_amp_hist_obs()` 当前更像一个备用工具函数
- 训练主路径使用的是 `get_expert_obs()`

## 9. 调试建议

如果你的问题是“参考动作看起来对不对”，优先检查：

- `base_position`
- `base_quat`
- `joint_position`
- `joint_velocity`
- `box_pos_local`

因为这些直接影响 `play_dataset` 的回放结果。

如果你的问题是“AMP 学得像不像参考动作”，优先检查：

- `base_height`
- `motion_base_rot`
- `motion_base_lin_vel`
- `motion_base_ang_vel`
- `motion_end_effector_pos`
- `motion_box_pos`

因为这些才是判别器真正看到的量。

## 10. 一句话总结

在当前 `carrybox` 实现里，原始 `.pt` 里的 `base_position` 和 `base_quat` 主要负责提供绝对轨迹和派生局部特征；真正进入 AMP 判别器的是它们加工后的“相对高度、局部速度、去 heading 姿态、末端相对位置和箱子相对位置”。`base_linear_velocity`、`base_angular_velocity` 和 `joint_velocity` 当前没有直接参与 `carrybox` 的 AMP 判别。

## 11. 关键代码定位

如果你想顺着代码逐步看，下面这些位置最关键。

### 11.1 数据加载和预处理

- `motionlib_carrybox.py`
  - `load_motions()`
    - 读取 `curr_data`
  - `process_motions()`
    - 把原始字段整理成统一缓存
    - 重算 global velocity
    - 转到 body frame
    - 构造 `motion_base_rot`
  - `get_motion_state()`
    - 给 reference reset 用
  - `get_obj_motion_state()`
    - 给箱子 reset 用
  - `get_expert_obs()`
    - 生成 AMP expert observation

### 11.2 `play_dataset`

- `play.py`
  - `play()`
    - `args.play_dataset == True` 时调用 `env.play_dataset_step(i)`
- `carrybox.py`
  - `play_dataset_step()`
    - 把参考动作直接写回 sim state

### 11.3 训练时的 reference reset

- `carrybox.py`
  - `_reset_ref_state_init()`
    - 采样参考技能、轨迹和时间
    - 调用 `motionlib.get_motion_state()`
  - `_reset_boxes()`
    - 调用 `motionlib.get_obj_motion_state()`

### 11.4 policy-side AMP observation

- `carrybox.py`
  - `post_physics_step()`
    - 每步仿真后更新状态
    - 调用 `compute_amp_observations()`
  - `compute_amp_observations()`
    - 构造当前 policy-side AMP observation

### 11.5 AMP 判别器和奖励

- `train.py`
  - `train()`
    - 创建环境和 runner
- `task_registry.py`
  - `make_alg_runner()`
    - 创建 `HIMOnPolicyRunner`
- `him_on_policy_runner.py`
  - `learn()`
    - 从环境拿 `amp_state`
    - 调用 `predict_reward()`
    - 调用 `combine_reward()`
- `him_ppo.py`
  - `process_amp_state()`
    - 把 policy-side AMP observation 存入 transition
  - `update()`
    - 从 `motion_buffer.get_expert_obs()` 取 expert sample
    - 调用 `amp.compute_loss(...)`
- `amp.py`
  - `compute_loss()`
    - 训练 AMP 判别器
  - `predict_reward()`
    - 把判别器输出转成 imitation reward
  - `combine_reward()`
    - 与 task reward 混合

### 11.6 配置

- `carrybox_config.py`
  - `dataset`
    - `motion_file`
    - `joint_mapping_file`
    - `frame_rate`
  - `amp`
    - `num_one_step_obs`
    - `window_length`
    - `num_obs`
    - `amp_coef`
