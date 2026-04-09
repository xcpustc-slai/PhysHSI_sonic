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

## 补充：CUDAExecutionProvider 已接入

这一步现在也完成了。

### 这次额外做了什么

环境里执行了：

- 卸载 `onnxruntime`
- 安装 `onnxruntime-gpu==1.19.2`
- 安装 `nvidia-cudnn-cu12`

安装后，ORT 可见 provider 变成了：

- `TensorrtExecutionProvider`
- `CUDAExecutionProvider`
- `CPUExecutionProvider`

### 遇到的问题

刚装完 `onnxruntime-gpu` 之后，虽然 `CUDAExecutionProvider` 已经出现在 provider 列表里，但实际建 session 仍然失败，原因是：

- 缺少 `libcudnn.so.9`

进一步补齐 `nvidia-cudnn-cu12` 后，库文件已经在环境里，但 ORT 仍然不会自动找到这些新装的 CUDA 运行库。

### 代码侧怎么解决

在 [sonic_tracker.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/controllers/sonic_tracker.py) 里增加了 CUDA 运行时预加载逻辑：

- 如果请求了 `CUDAExecutionProvider`
- 在创建 ONNX session 前，自动预加载这些库：
  - `libcublasLt.so.12`
  - `libcublas.so.12`
  - `libnvrtc.so.12`
  - `libcudnn.so.9`
  - 以及相关 `cudnn_*` 库

这样后续 `InferenceSession(...)` 就能真正建立 CUDA provider，而不再回退到 CPU。

### 配置改动

在 [carrybox_config.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/g1/carrybox_config.py) 中，`decoder_provider` 现在改为：

```python
["CUDAExecutionProvider", "CPUExecutionProvider"]
```

也就是：

- 优先用 GPU
- 如果 GPU provider 建不起来，仍可回退到 CPU

### 验证结果

#### 1. Tracker 级验证

本地最小冒烟确认：

- `session_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']`

这说明当前 `SonicTracker` 里真正建立的是 CUDA session。

#### 2. 训练冒烟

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

相对于“只完成 batched decoder + 50 Hz 调度”那一步，这次又有小幅提升：

- 上一步：`908 steps/s`，`collection 6.600s`
- 当前：`960 steps/s`，`collection 6.223s`

### 当前四步状态

现在四步里已经完成了三步：

1. `session.run()` 改成真正的 batch inference
2. Sonic decoder 的调用频率改回每个 `env.step()` 一次
3. `onnxruntime-gpu` 接入并使用 `CUDAExecutionProvider`

还没完成的是：

4. 去掉不必要的 CPU/GPU 往返

## 补充：CPU/GPU 往返已去掉

这一步现在也完成了。

### 改动前

即使已经：

- 使用了 batched decoder
- 使用了 `CUDAExecutionProvider`

之前的 `_decode_lower_actions_onnx()` 里仍然是这条路径：

```text
decoder_obs (torch.cuda tensor)
  ->
detach().cpu().numpy()
  ->
ORT run
  ->
torch.from_numpy(...).to(cuda)
```

也就是说，数据还是会经历：

- GPU -> CPU
- CPU -> GPU

这就是最后剩下的“无谓往返”。

### 改动后

现在在 [sonic_tracker.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/envs/controllers/sonic_tracker.py) 中增加了：

- `decoder_uses_cuda_provider`
- `_can_use_cuda_iobinding()`
- `_decode_lower_actions_onnx_cuda_iobinding()`

当满足以下条件时：

- 当前 session 真正用了 `CUDAExecutionProvider`
- 当前 decoder 是动态 batch
- `decoder_obs` 本身就是 CUDA tensor

就走 ORT 的 `IOBinding` 路径：

```text
decoder_obs (torch.cuda tensor)
  ->
IOBinding 直接绑定 GPU 输入指针
  ->
ORT 在 GPU 上推理
  ->
输出直接写入 GPU 上的 torch tensor
```

这条路径下，不再发生：

- `cpu().numpy()`
- `torch.from_numpy(...).to(cuda)`

如果条件不满足，仍然自动回退到原来的 CPU/numpy 路径。

### 训练时的数据流变化

补完这一步之后，当前 Sonic decoder 路径已经变成：

```text
upper policy action (num_envs, 64)
  ->
build decoder_obs (num_envs, 994) on cuda
  ->
ORT IOBinding
  input: GPU tensor pointer
  output: GPU tensor pointer
  ->
lower_actions (num_envs, 29) on cuda
  ->
joint_pos_target on cuda
  ->
PD
  ->
torque
```

### 验证结果

#### 1. Tracker 级验证

本地最小冒烟确认：

- `session_providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']`
- `decoder_uses_cuda_provider = True`
- `joint_pos_target_device = cuda:0`
- `lower_actions_device = cuda:0`

这说明：

- Sonic decoder 真的是在 CUDA provider 下运行
- 输入输出也都留在 GPU 上

#### 2. 训练冒烟

命令仍然是：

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

相对于“已经接入 CUDAExecutionProvider，但还没有去掉往返”那一步，这次又有小幅提升：

- 上一步：`960 steps/s`，`collection 6.223s`
- 当前：`1013 steps/s`，`collection 5.848s`

### 当前四步状态

现在四步已经全部完成：

1. `session.run()` 改成真正的 batch inference
2. Sonic decoder 的调用频率改回每个 `env.step()` 一次
3. `onnxruntime-gpu` 接入并使用 `CUDAExecutionProvider`
4. 去掉不必要的 CPU/GPU 往返

## 5. 训练日志与 ckpt 落盘补充

现在训练入口会把日志统一写到：

- `/home/xcp/workspace/PhysHSI-main/legged_gym/logs/sonic`

目录命名格式是：

- `MMDD_HHMM_mode_envN_iteration_M`

例如：

- `0409_1514_sonic_env16_iteration_1`
- `0409_1512_baseline_env16_iteration_1`

同一个目录下会同时保存：

- TensorBoard event 文件
- 周期性 ckpt
- 最终 ckpt

ckpt 保存节奏已经统一成：

- 每 `2000` 次 policy update 保存一次

因此长训练会看到类似：

- `model_2000.pt`
- `model_4000.pt`
- `model_6000.pt`
- ...
- `model_20000.pt`

另外，`learn()` 在真正开始 rollout 前会打印一份 GPU 显存快照，方便直接核对 baseline 和 sonic 的启动显存占用。
