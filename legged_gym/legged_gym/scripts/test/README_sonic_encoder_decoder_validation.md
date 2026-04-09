# Sonic Encoder + Decoder 端到端验证说明

## 1. 验证目的

这一步验证的是完整链路：

`reference motion -> token -> action -> q_target`

我们要回答的问题是：

- 给定一段 reference motion，我们重建的 encoder 输入是否正确
- encoder 输出的 `token_state` 是否和 Sonic 原项目一致
- 用这个 token 再进入 decoder 后，`action / q_target` 是否仍然一致

这一步是对 Sonic 下层整条 neural tracking stack 的验证。

## 2. 验证对象

验证链路分两段：

### 2.1 Encoder 段

`reference motion -> encoder input (1762D) -> model_encoder.onnx -> token_state (64D)`

### 2.2 Decoder 段

`token_state (64D) + robot history (930D) -> model_decoder.onnx -> action (29D) -> q_target (29D)`

## 3. 数据维度

### 3.1 Encoder 输入维度

当前 encoder 输入总维度是 `1762`。

在 `g1` 模式下，真正参与计算的 required observations 是：

- `encoder_mode_4`: `4`
- `motion_joint_positions_10frame_step5`: `10 * 29 = 290`
- `motion_joint_velocities_10frame_step5`: `10 * 29 = 290`
- `motion_anchor_orientation_10frame_step5`: `10 * 6 = 60`

其余在 `observation_config.yaml` 里列出的 encoder observation 仍然占槽位，但在 `g1` 模式下会被置零。

### 3.2 Token 输出维度

- `token_state`: `64`

### 3.3 Decoder 输入维度

decoder 输入总维度是 `994`：

- `token_state`: `64`
- `his_base_angular_velocity_10frame_step1`: `30`
- `his_body_joint_positions_10frame_step1`: `290`
- `his_body_joint_velocities_10frame_step1`: `290`
- `his_last_actions_10frame_step1`: `290`
- `his_gravity_dir_10frame_step1`: `30`

### 3.4 Decoder 输出维度

- `action`: `29`
- `q_target`: `29`

## 4. 数据流

这次验证脚本做的事情是：

1. 从 Sonic 日志中找到真正的播放区间
2. 从 reference 根目录里搜索候选 motion
3. 对每个候选 motion，按 Sonic 的 encoder 逻辑重建 `1762` 维输入
4. 跑 `model_encoder.onnx` 得到 `64` 维 token
5. 和日志里的 `token_state.csv` 比较，选出误差最小的 candidate
6. 再把预测 token 输入到 decoder
7. 用日志里的 robot history 重建 `994` 维 decoder 输入
8. 跑 `model_decoder.onnx`
9. 得到 `29` 维 action，并映射成 `29` 维 q_target
10. 和日志里的 action / q_target 做误差比较

## 5. 当前这次日志的特殊点

当前日志里的 `motion_name` 是：

- `temporary_motion`

这说明这段动作不是直接从磁盘 motion 名称记录下来的，而是运行时注入的临时 motion。

因此这次验证里，我们没有直接依赖 `motion_name`，而是：

- 先找出 active play segment
- 再枚举 reference 目录里的候选 motion
- 用 `token` 误差最小原则自动选出正确 reference

## 6. 当前这次验证找到的 reference

在这份日志里，脚本自动识别出的 reference 是：

- `dance_in_da_party_001__A464_M`

而且匹配是精确的：

- `token_mae_mean = 0`
- `token_max_abs_max = 0`

这说明我们重建的 encoder 输入与原项目完全一致。

## 7. 脚本位置

端到端验证脚本：

- [validate_sonic_encoder_decoder.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/validate_sonic_encoder_decoder.py)

可视化脚本：

- [visualize_sonic_encoder_decoder_validation.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/visualize_sonic_encoder_decoder_validation.py)

结果文件：

- [sonic_encoder_decoder_validation_candidates.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_candidates.csv)
- [sonic_encoder_decoder_validation_report.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_report.csv)
- [sonic_encoder_decoder_validation_summary.md](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_summary.md)

## 8. 启动命令

### 8.1 跑端到端验证

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/validate_sonic_encoder_decoder.py \
  --log-dir /home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run \
  --save-candidates /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_candidates.csv \
  --save-report /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_report.csv \
  --save-summary /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_summary.md
```

### 8.2 跑可视化

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/visualize_sonic_encoder_decoder_validation.py \
  --candidate-csv /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_candidates.csv \
  --report-csv /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_report.csv \
  --output-dir /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_encoder_decoder_validation_plots
```

### 8.3 跑仿真渲染回放

如果你要看的不是误差图，而是 MuJoCo 里的真实回放画面，用这个脚本：

- [replay_sonic_b_validation.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/replay_sonic_b_validation.py)

它会：

1. 从 B 验证的 candidate CSV 里自动选第一名 motion
2. 构造一个只包含该 motion 的临时 `motion-data` 根目录
3. 启动 MuJoCo simulator
4. 启动 Sonic deploy
5. 自动确认 `deploy.sh` 里的 `Proceed with deployment? [Y/n]`
6. 等 Sonic deploy 打印 `Init Done`
7. 提醒你点击 MuJoCo viewer 并按一次 `9`
8. 然后再自动发送 `]` 和 `T`，并带重试兜底

启动命令：

```bash
cd /home/xcp/workspace/PhysHSI-main
conda run -n physhsi python legged_gym/legged_gym/scripts/test/replay_sonic_b_validation.py
```

说明：

- 这不是 headless，会打开 MuJoCo viewer
- 脚本现在不会再盲等固定秒数，而是先等 deploy 真正 ready
- 当终端里看到提示后，点击 MuJoCo 窗口并按一次 `9`
- 然后回到这个终端按 Enter，脚本才会继续发送 `]` 和 `T`
- 用 `Ctrl+C` 结束，脚本会同时关闭 simulator 和 deploy

如果你想跳过 Enter 确认，改成全自动：

```bash
cd /home/xcp/workspace/PhysHSI-main
conda run -n physhsi python legged_gym/legged_gym/scripts/test/replay_sonic_b_validation.py \
  --auto-after-ready
```

## 9. 可视化输出

可视化脚本会生成这些图：

- `candidate_ranking.png`
  - 看候选 reference 的 token 误差排序
- `framewise_errors.png`
  - 看每一帧的 token / action / q_target 误差
- `error_histograms.png`
  - 看误差分布
- `worst_frames.png`
  - 看 `qtarget_max_abs` 最大的若干帧

## 10. 当前这次验证的结论

这次 B 验证已经通过，而且是强通过。

误差结果是：

- `reference motion -> token`：精确一致
- `token -> action`：误差约 `1e-6`
- `action -> q_target`：误差约 `1e-6 ~ 1e-6`

因此可以认为：

- encoder 输入重建正确
- encoder ONNX 调用正确
- decoder 输入重建正确
- decoder ONNX 调用正确
- `reference motion -> token -> action -> q_target` 整条链是对的

## 11. 这一步的意义

这一步完成之后，我们就能把“sonic lower stack 接入错误”这个怀疑基本排除掉。

后面如果 `carrybox + sonic` 表现不好，优先应该去看：

- 上层 policy 输出的 token 是否合理
- carrybox 的状态分布是否偏离 sonic 训练分布
- reward / obs / action space 的设计是否合适
