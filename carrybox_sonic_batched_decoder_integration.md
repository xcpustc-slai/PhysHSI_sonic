# Carrybox Sonic Decoder 更新说明

## 目标

这次完成了前面计划里的两步：

1. `session.run()` 改成真正的 batch inference
2. Sonic decoder 的调用频率改回每个 `env.step()` 一次，也就是 `50 Hz`

还没做的两步：

3. `onnxruntime-gpu / CUDAExecutionProvider`
4. 去掉 CPU/GPU 往返

## 改了什么

代码改动在这两处：

- [sonic_tracker.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/controllers/sonic_tracker.py)
- [carrybox.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox.py)

配置改动在这里：

- [carrybox_config.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox_config.py)

## 改动前的数据流

```text
upper policy action (num_envs, 64)
  ->
build decoder_obs (num_envs, 994)
  ->
for env in num_envs:
    session.run((1, 994)) -> (1, 29)
  ->
stack -> lower_actions (num_envs, 29)
  ->
joint_pos_target
  ->
PD
  ->
torque
```

而且这套流程是在每个 physics 子步里都会执行一次。

由于 `sim_dt = 0.005`、`decimation = 4`，所以原来实际是：

- 每次 `env.step()` 调 4 次 Sonic decoder
- decoder 频率等效 `200 Hz`

## 改动后的数据流

```text
每次 env.step():
  upper policy action (num_envs, 64)
    ->
  build decoder_obs (num_envs, 994)
    ->
  session.run((num_envs, 994)) -> (num_envs, 29)
    ->
  lower_actions / joint_pos_target
    ->
  后续 4 个 physics 子步复用同一份 joint_pos_target
    ->
  PD
    ->
  torque
```

现在的变化有两个：

- ONNX 从“逐 env 推理”变成了“整批推理”
- Sonic decoder 从“每个 physics 子步调一次”变成了“每个 `env.step()` 调一次”

## 代码层的关键点

### 1. `SonicTracker` 支持动态 batch ONNX

现在会识别：

- 原始 batch-1：`[1, 994] -> [1, 29]`
- 动态 batch：`['batch', 994] -> ['batch', 29]`

如果模型支持 batch，就直接走：

- `(num_envs, 994) -> (num_envs, 29)`

如果还是旧模型，就自动回退到原来的逐 env 路径。

### 2. `carrybox` 在每个 `env.step()` 开头只准备一次 Sonic 控制量

新增了 Sonic control 预计算逻辑：

- 先调用一次 `self.sonic_tracker.step(...)`
- 得到本次 control step 的 `lower_actions` 和 `joint_pos_target`
- 后续 4 个 physics 子步直接复用

这样就和 Sonic 原始 `50 Hz` 控制语义对齐了。

## 验证结果

### 1. 动态 batch 等价性

参考：

- [sonic_decoder_batchification_experiment_report.md](/home/xcp/workspace/PhysHSI-main/docs/sonic_decoder_batchification_experiment_report.md)

结论：

- 在 `2221` 条真实 Sonic decoder 输入上
- 动态 batch ONNX 与原始 batch-1 ONNX 的输出误差为 `0`

### 2. Tracker 冒烟

确认到：

- `decoder_supports_batch = True`
- `decoder_input_batch_dim = batch`
- `decoder_output_batch_dim = batch`

### 3. 训练冒烟

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/smoke_train_carrybox.py \
  --mode sonic_onnx \
  --num-envs 64 \
  --iterations 1 \
  --headless
```

结果：

- 成功跑通 1 个 iteration

这次改动前后，对同样的 `64 env / 1 iter` 冒烟，collection 吞吐有直接改善：

- 改动前：`625 steps/s`，`collection 9.789s`
- 改动后：`908 steps/s`，`collection 6.600s`

## 当前结论

现在已经完成的事情是：

- `carrybox + sonic` 可以真正把 `(num_envs, 994)` 一次送进 decoder
- Sonic decoder 的调用频率已经回到每个 `env.step()` 一次

这两步做完后，吞吐已经有明显改善，但还不是最终形态。

后面最自然的继续优化是：

1. 安装 `onnxruntime-gpu`，切到 `CUDAExecutionProvider`
2. 减少 `torch -> cpu numpy -> torch` 的来回拷贝
