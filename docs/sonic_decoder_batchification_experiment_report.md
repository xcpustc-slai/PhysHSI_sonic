# Sonic Decoder Batch 化实验报告

## 1. 实验背景

在当前 `carrybox + sonic` 的训练接入中，Sonic decoder 采用 ONNX Runtime 推理，但原始开源模型的接口是固定 batch=1：

- 输入：`obs_dict [1, 994]`
- 输出：`action [1, 29]`

这会导致训练时很难进行真正的批量推理。以 `num_envs=1000` 为例，如果每个环境都单独调用一次 decoder，那么 rollout collection 会出现明显的吞吐瓶颈。

因此，本实验要回答两个问题：

1. 能否把 Sonic decoder ONNX 的第一维改成动态 batch，而不改变它的数值表达能力？
2. 如果可以，batch 化在 CPU 上是否已经能带来明显的吞吐收益？

## 2. 实验目标

本实验的目标不是修改 Sonic 的控制语义，而是验证一个更窄但关键的问题：

- 将 decoder ONNX 的输入输出从固定 batch=1 改为动态 batch 后，`obs_dict -> action` 映射是否保持不变？

如果这个问题成立，则进一步可推导：

- 由于 `q_target = default_angles + action * action_scale` 是一个确定性后处理，
- 只要 `action` 一致，则 `q_target` 也一致。

## 3. 实验假设

### 3.1 原假设

将 ONNX 图的第一维从 `1` 改为符号维 `batch` 后，decoder 的数值行为不发生变化。

### 3.2 备择假设

虽然只修改了 shape 元信息，但 ONNX 图内部某些算子可能隐含依赖固定 batch=1，导致：

- 单样本输入结果变化
- 或批量输入时结果与逐样本结果不一致

## 4. 实验对象与数据

### 4.1 原始模型

- 原始模型：
  [model_decoder.onnx](/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/policy/release/model_decoder.onnx)

原始 I/O 形状：

- 输入：`obs_dict [1, 994]`
- 输出：`action [1, 29]`

### 4.2 动态 batch 副本

- 动态 batch 副本：
  [model_decoder_dynamic_batch.onnx](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/model_decoder_dynamic_batch.onnx)

改动仅有两处：

- 输入第一维：`1 -> batch`
- 输出第一维：`1 -> batch`

未修改：

- 网络权重
- 节点拓扑
- 节点参数
- 任何数值常量

### 4.3 验证日志

真实 Sonic 日志来自：

- `/home/xcp/workspace/GR00T-WholeBodyControl/gear_sonic_deploy/logs/test_decoder_run`

验证脚本使用这些日志文件重建 decoder 输入：

- `token_state.csv`
- `base_ang_vel.csv`
- `base_quat.csv`
- `q.csv`
- `dq.csv`
- `action.csv`

### 4.4 Decoder 输入维度

根据 Sonic 当前启用的观测配置，decoder 输入总维度为 `994`，拆分如下：

- `token_state`: `64`
- `his_base_angular_velocity_10frame_step1`: `30`
- `his_body_joint_positions_10frame_step1`: `290`
- `his_body_joint_velocities_10frame_step1`: `290`
- `his_last_actions_10frame_step1`: `290`
- `his_gravity_dir_10frame_step1`: `30`

总计：

- `64 + 30 + 290 + 290 + 290 + 30 = 994`

输出维度为：

- `action`: `29`

## 5. 实验思路

本实验采用“两级验证 + 一个性能基准”的结构。

### 5.1 验证一级：Batch-1 等价性

目的：

- 验证动态 batch 改写后，即使输入仍然是单样本 `(1, 994)`，输出是否仍与原始模型一致。

方法：

- 用真实日志重建 decoder 输入
- 原模型逐样本推理：`(1, 994) -> (1, 29)`
- 动态模型逐样本推理：`(1, 994) -> (1, 29)`
- 比较逐帧 `action` 误差

### 5.2 验证二级：Batch-N 等价性

目的：

- 验证动态 batch 模型在真正批量输入时，是否仍与原模型逐样本输出一致。

方法：

- 取同一批真实 decoder 输入
- 原模型逐样本推理，作为参考输出
- 动态模型按 batch 推理，例如 `(256, 994) -> (256, 29)`
- 将 batched 输出逐行与原模型参考输出比较

### 5.3 性能基准

目的：

- 验证动态 batch 是否值得继续用于训练集成

方法：

- 在同一台机器、同一 `physhsi` 环境、同一 CPU provider 下
- 比较原始模型逐样本推理速度
- 比较动态模型在不同 batch size 下的吞吐率

## 6. 实验实现

### 6.1 生成动态 batch ONNX

脚本：

- [make_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/make_sonic_decoder_dynamic_batch.py)

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/make_sonic_decoder_dynamic_batch.py
```

### 6.2 数值等价性验证

脚本：

- [validate_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/validate_sonic_decoder_dynamic_batch.py)

本次正式报告采用的验证命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/validate_sonic_decoder_dynamic_batch.py \
  --max-frames 4096 \
  --batch-size 256 \
  --save-report /home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_report_full.csv
```

实际准备出的真实输入条数为：

- `2221`

### 6.3 性能基准

脚本：

- [benchmark_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/benchmark_sonic_decoder_dynamic_batch.py)

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main/legged_gym
conda run -n physhsi python legged_gym/scripts/test/benchmark_sonic_decoder_dynamic_batch.py
```

输出 CSV：

- [sonic_decoder_dynamic_batch_benchmark.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_benchmark.csv)

## 7. 数据流

### 7.1 验证数据流

```text
Sonic log CSV
  -> 对齐公共索引
  -> 重建历史状态与 token
  -> 组装 decoder 输入 obs_dict [N, 994]
  -> 原始 decoder:
       逐样本推理 -> action_ref [N, 29]
  -> 动态 batch decoder:
       单样本推理 -> action_dyn_single [N, 29]
       批量推理   -> action_dyn_batch [N, 29]
  -> 误差统计:
       action_dyn_single vs action_ref
       action_dyn_batch  vs action_ref
```

### 7.2 训练中的意义

如果动态 batch 等价性成立，则后续可以把当前训练中的：

```text
for env in range(num_envs):
    session.run((1, 994)) -> (1, 29)
```

替换为：

```text
session.run((num_envs, 994)) -> (num_envs, 29)
```

这一步本身不改变 decoder 的控制语义，只改变推理调度方式。

## 8. 实验结果

### 8.1 原模型与动态模型 I/O

- 原模型：`('obs_dict', [1, 994]) -> ('action', [1, 29])`
- 动态模型：`('obs_dict', ['batch', 994]) -> ('action', ['batch', 29])`

### 8.2 Batch-1 等价性结果

在 `2221` 条真实 decoder 输入上，原模型与动态模型在单样本输入下完全一致：

- `action_mae`: mean=`0.00000000`, std=`0.00000000`, max=`0.00000000`, p95=`0.00000000`
- `action_rmse`: mean=`0.00000000`, std=`0.00000000`, max=`0.00000000`, p95=`0.00000000`
- `action_max_abs`: mean=`0.00000000`, std=`0.00000000`, max=`0.00000000`, p95=`0.00000000`

### 8.3 Batch-N 等价性结果

在同样 `2221` 条真实 decoder 输入上，动态模型按 `batch_size=256` 批量推理后，与原模型逐样本结果也完全一致：

- `action_mae`: mean=`0.00000000`, std=`0.00000000`, max=`0.00000000`, p95=`0.00000000`
- `action_rmse`: mean=`0.00000000`, std=`0.00000000`, max=`0.00000000`, p95=`0.00000000`
- `action_max_abs`: mean=`0.00000000`, std=`0.00000000`, max=`0.00000000`, p95=`0.00000000`

报告文件：

- [sonic_decoder_dynamic_batch_report_full.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_report_full.csv)

### 8.4 性能基准结果

CPU-only microbenchmark，样本数 `512`，重复 `5` 次：

| Mode | Batch Size | Mean Time (s) | Std (s) | Throughput (samples/s) |
|---|---:|---:|---:|---:|
| Original | 1 | 0.602813 | 0.039442 | 849.4 |
| Dynamic | 1 | 0.630760 | 0.031886 | 811.7 |
| Dynamic | 8 | 0.132080 | 0.024166 | 3876.4 |
| Dynamic | 16 | 0.093885 | 0.025055 | 5453.5 |
| Dynamic | 32 | 0.088108 | 0.002376 | 5811.0 |
| Dynamic | 64 | 0.088300 | 0.022301 | 5798.4 |
| Dynamic | 128 | 0.058291 | 0.009045 | 8783.5 |
| Dynamic | 256 | 0.049383 | 0.006666 | 10367.9 |
| Dynamic | 512 | 0.038116 | 0.006734 | 13432.5 |

相对于原始 batch=1 模式：

- dynamic batch=128：约 `10.34x`
- dynamic batch=256：约 `12.21x`
- dynamic batch=512：约 `15.81x`

## 9. 结果解释

### 9.1 关于“还能保证 decoder 正常表达吗”

严格来说，不能仅凭“改了 shape”就做数学上的绝对保证。

但这次实验给出了很强的经验性证据：

1. 单样本输入时，动态模型与原模型完全一致
2. 批量输入时，动态模型逐行输出与原模型逐样本输出完全一致
3. 验证数据不是随机噪声，而是来自原 Sonic 系统真实日志重建出的 `2221` 条 decoder 输入

因此，对本次测试覆盖到的真实输入分布，可以认为：

- 动态 batch 改写没有改变 decoder 的表达能力

### 9.2 为什么这对训练很重要

当前 `carrybox + sonic` 的主要吞吐问题之一是 decoder 逐环境推理。

本实验说明，至少在 ONNX 模型层面：

- batch 化是可行的
- 数值行为保持不变
- CPU 上已经能看到一个数量级的吞吐提升

这为后续把 `SonicTracker` 从逐 env `session.run()` 改成 batched `session.run()` 提供了直接依据。

## 10. 局限性

这份实验报告的结论边界如下：

1. 它验证的是 `obs_dict -> action` 的数值等价性，不是整个 `carrybox + sonic` 闭环训练已经没问题。
2. 它没有自动解决训练中的所有瓶颈，后续仍需处理：
   - 训练代码里的逐 env 调用
   - Sonic decoder 当前被调用过频的问题
   - CPU/GPU 数据搬运
   - 可能的 provider 切换
3. 本实验使用的是一段真实 Sonic 日志，虽然是 in-distribution 验证，但不代表覆盖所有可能输入分布。

## 11. 最终结论

本实验得出三个明确结论：

1. Sonic decoder ONNX 可以通过仅修改输入输出第一维的方式改写为动态 batch 模型。
2. 在 `2221` 条真实 Sonic decoder 输入上，动态 batch 模型与原模型的输出完全一致，说明该改写没有改变 decoder 的数值表达。
3. 在 CPU-only 条件下，动态 batch 已经能带来显著吞吐收益，最高达到原始逐样本推理的约 `15.81x`。

因此，`Sonic decoder batch 化`是一个成立且值得继续推进的方向。

## 12. 相关产物

- 动态 batch 生成脚本：
  [make_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/make_sonic_decoder_dynamic_batch.py)
- 动态 batch 验证脚本：
  [validate_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/validate_sonic_decoder_dynamic_batch.py)
- 动态 batch 性能基准脚本：
  [benchmark_sonic_decoder_dynamic_batch.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/benchmark_sonic_decoder_dynamic_batch.py)
- 动态 batch 模型：
  [model_decoder_dynamic_batch.onnx](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/model_decoder_dynamic_batch.onnx)
- 等价性报告：
  [sonic_decoder_dynamic_batch_report_full.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_report_full.csv)
- 性能基准 CSV：
  [sonic_decoder_dynamic_batch_benchmark.csv](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/sonic_decoder_dynamic_batch_benchmark.csv)

## 13. baseline vs sonic 训练对比补充

这一节回答两个更偏训练工程的问题：

1. 打开 Sonic 之后，训练图中的参数量变化了多少？
2. 打开 Sonic 之后，训练时实际计算开销增加了多少？

### 13.1 对比目的

这里的对比不是重新验证 `decoder` 数值是否正确，而是衡量：

- baseline 和 sonic 两种训练模式在 `carrybox` 上的模型规模差异
- Sonic 接入后 rollout 侧的额外计算成本

### 13.2 对比方法

使用脚本：

- [compare_carrybox_training_modes.py](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/compare_carrybox_training_modes.py)

命令：

```bash
cd /home/xcp/workspace/PhysHSI-main
conda run -n physhsi python legged_gym/legged_gym/scripts/test/compare_carrybox_training_modes.py \
  --num-envs 64 \
  --iterations 1 \
  --headless
```

输出 JSON：

- [carrybox_mode_comparison.json](/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test/carrybox_mode_comparison.json)

说明：

- 本次参数量与开销对比使用 `num_envs=64, iterations=1` 的受控设置
- 之所以没有直接用 `num_envs=1000` 做这组正式对比，是因为本机当时还有其他 GPU 进程占用显存，无法稳定复现实验
- 参数量结论本身与 `num_envs` 无关
- 计算开销结论反映的是同一台机器、同一套代码、同一迭代长度下 baseline 和 sonic 的相对差异

### 13.3 模型参数量变化

#### baseline

- `ActorCritic` 可训练参数：`845,371`
- `AMP` 可训练参数：`439,297`
- 总可训练参数：`1,284,668`
- Sonic 额外冻结参数：`0`
- 总运行时参数：`1,284,668`

#### sonic

- `ActorCritic` 可训练参数：`979,841`
- `AMP` 可训练参数：`439,297`
- 总可训练参数：`1,419,138`
- Sonic decoder 冻结参数：`10,184,221`
- 总运行时参数：`11,603,359`

#### 参数量结论

- Sonic 相比 baseline，训练图里的可训练参数增加了 `134,470`
- 可训练参数增幅为 `10.47%`
- 如果把冻结的 Sonic decoder 也算进运行时参数，总参数增加了 `10,318,691`
- 总运行时参数增幅为 `803.22%`

这里要分清两类参数：

- `可训练参数`
  主要来自 actor/critic 输入输出维度变化。Sonic 模式下 `obs` 从 `738 -> 948`，`action` 从 `29 -> 64`，所以 `ActorCritic` 变大了。
- `冻结参数`
  即 Sonic decoder ONNX 本身。它不参与 PPO 反传，但会增加训练时的推理成本和显存占用。

### 13.4 训练计算开销变化

#### baseline

- `fps = 935`
- `collection_time = 6.507s`
- `learning_time = 0.337s`
- `iteration_time = 6.844s`

#### sonic

- `fps = 733`
- `collection_time = 8.419s`
- `learning_time = 0.308s`
- `iteration_time = 8.727s`

#### 开销结论

- Sonic 相比 baseline，`collection_time` 增加了 `1.912s`
- `collection_time` 增幅为 `29.38%`
- `iteration_time` 增加了 `1.882s`
- `iteration_time` 增幅为 `27.50%`
- `fps` 从 `935` 降到 `733`
- `fps` 下降了 `202`
- `fps` 相对下降 `21.60%`

进一步看分项：

- `learning_time` 从 `0.337s` 变为 `0.308s`，基本没有恶化
- 主要额外开销仍然集中在 rollout collection 阶段

这和前面的 batch 化结论是一致的：

- Sonic 增加的成本主要来自 lower decoder 运行时推理
- 而不是 PPO 更新本身

### 13.5 训练开始前的 GPU 显存打印

训练脚本现在会在 `learn()` 真正开始前打印 GPU 显存快照。格式如下：

```text
GPU memory before training:
  device=cuda:0 (NVIDIA GeForce RTX 4060 Ti) total=15.54 GiB free=2.27 GiB
  allocated=0.06 GiB reserved=0.06 GiB
```

本次对比里，训练前快照分别是：

#### baseline

- free=`2.266 GiB`
- allocated=`0.056 GiB`
- reserved=`0.064 GiB`

#### sonic

- free=`2.193 GiB`
- allocated=`0.069 GiB`
- reserved=`0.070 GiB`

这说明在训练真正开始前，Sonic 模式已经会多占一小部分显存，主要来自更大的 actor 输入输出和 Sonic decoder 运行时初始化。

## 14. 训练日志与 ckpt 落盘方式

这次还把训练日志目录统一到了：

- `/home/xcp/workspace/PhysHSI-main/legged_gym/logs/sonic`

目录命名格式为：

- `MMDD_HHMM_mode_envN_iteration_M`

例如：

- `0409_1514_sonic_env16_iteration_1`
- `0409_1512_baseline_env16_iteration_1`

目录内容现在会包含：

- TensorBoard event 文件
- 周期性 ckpt
- 最终 ckpt

ckpt 保存间隔统一改成了：

- 每 `2000` 次 policy update 保存一次

因此长期训练时会得到类似：

- `model_2000.pt`
- `model_4000.pt`
- `model_6000.pt`
- ...

最终模型也会按“已完成 iteration 数”命名，例如：

- `model_20000.pt`
