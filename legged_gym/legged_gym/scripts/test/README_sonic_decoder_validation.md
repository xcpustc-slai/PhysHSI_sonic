# Sonic Decoder-Only 验证说明

## 1. 验证目的

这一步验证的是 Sonic 的 **decoder 接入本身** 有没有问题。

我们要回答的问题是：

- Python 侧重建的 `994` 维 decoder 输入是否和 Sonic 原项目一致
- Python 侧调用 `model_decoder.onnx` 的输出是否和原项目一致
- `action -> q_target` 的映射是否和原项目一致

这一步 **不验证 encoder**，也不验证 reference motion 到 token 的过程。

## 2. 验证对象

验证链路是：

`logged token_state + logged robot history -> decoder -> action -> q_target`

也就是只验证下层这段：

- `token_state`
- `his_base_angular_velocity_10frame_step1`
- `his_body_joint_positions_10frame_step1`
- `his_body_joint_velocities_10frame_step1`
- `his_last_actions_10frame_step1`
- `his_gravity_dir_10frame_step1`

## 3. 数据维度

当前 Sonic decoder 输入维度是 `994`，由这些块拼起来：

- `token_state`: `64`
- `his_base_angular_velocity_10frame_step1`: `10 * 3 = 30`
- `his_body_joint_positions_10frame_step1`: `10 * 29 = 290`
- `his_body_joint_velocities_10frame_step1`: `10 * 29 = 290`
- `his_last_actions_10frame_step1`: `10 * 29 = 290`
- `his_gravity_dir_10frame_step1`: `10 * 3 = 30`

总计：

- `64 + 30 + 290 + 290 + 290 + 30 = 994`

输出维度：

- `decoder action`: `29`
- `q_target`: `29`

## 4. 数据流

这次验证的数据流是：

1. 从 Sonic 原项目日志读取：
   - `token_state.csv`
   - `base_ang_vel.csv`
   - `base_quat.csv`
   - `q.csv`
   - `dq.csv`
   - `action.csv`
2. 用日志重建 decoder 的 `994` 维输入
3. 用我们接入的 `SonicTracker` 跑 `model_decoder.onnx`
4. 生成 Python 侧 `action`
5. 再按 Sonic 原公式计算 `q_target`
6. 和原项目日志里的 `action / q_target` 做误差对比

注意时间对齐关系：

- 日志第 `t` 行的状态与 token，是用来算第 `t` 拍动作的输入
- 但 `action.csv` 里的当前动作出现在下一行
- 所以脚本比较的是：`row t input` 对 `row t+1 action/q_target`

## 5. 脚本位置

验证脚本：

- [validate_sonic_decoder.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/validate_sonic_decoder.py)

验证结果：

- [sonic_decoder_validation_report.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_validation_report.csv)
- [sonic_decoder_validation_summary.md](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_validation_summary.md)

## 6. 启动命令

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/validate_sonic_decoder.py \
  --log-dir /home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run \
  --save-report /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_validation_report.csv
```

## 7. 当前这次验证的结论

这次 decoder-only 验证已经通过。

误差量级是浮点精度级别：

- `action_max_abs` 最大约 `4e-6`
- `qtarget_max_abs` 最大约 `2e-6`

因此可以认为：

- decoder 输入拼接正确
- decoder ONNX 调用正确
- MuJoCo / Isaac 顺序映射正确
- `action -> q_target` 映射正确

## 8. 这一步的意义

如果后面 `carrybox + sonic` 有问题，这一步告诉我们：

- 问题基本不在 decoder 接线
- 更可能在上层 token、分布差异、reward、obs 设计这些地方
