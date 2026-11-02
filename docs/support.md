# 官方测试与可执行入口

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：104 项通过，仅受控 fixtures 与工具检查，没有张量或设备执行。官方候选端证据记录：0 份；当前不声明数值、训练或性能已验收。

在安装了配套 compat 机制的环境中运行：

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
```

host、runtime norm 与官方子集命令见[测试说明](testing.md)；记录见 [results.json](../support/results.json)。fixture 通过不能授予硬件支持。

## 验收标准与状态含义

未验证表示缺少匹配证据或未达到要求的验证深度，不等于不支持。不支持表示已有明确限制或主动拒绝；不适用必须说明理由。通过/部分仅指列出的断言与实测边界通过（部分仅覆盖子集），已有行不会自动获得 L2 或 L3。

| 层级 | 所需证据 |
|---|---|
| Host | 仅工具、fixtures 与打包契约，不代表数值或设备验收。 |
| L1 — 能运行 | 声明场景中真实官方 API 无错误完成；不代表数值一致。 |
| L2 — 数值一致 | 独立原生 PyTorch oracle，固定库版本、相同 checkpoint、全部参数/buffers、输入、seed、dtype 和 device；比较输出/logits/loss 及全部有意义的输入梯度、参数梯度，区分 None、零、NaN、Inf 语义。提前声明各 dtype 的 atol/rtol，按容差比较，不要求逐位相同。推理或不可微输入的 backward 不适用必须解释原因。 |
| L3 — 能训练 | 在 L2 上核对多步 loss、参数和 optimizer state 轨迹；声称支持 checkpoint 时还要验证保存/恢复。单次前向反向不够。 |
| L4 — 性能验收 | 正确性成立后，用真实尺寸、同步计时和峰值显存对比独立基线，声明测量协议与验收阈值；仅能执行或 tiny 输入计时不够。 |

### 代表配置验收

运行前选择当前硬件能够承载的代表脚本和模型/checkpoint，记录脚本入口、checkpoint、输入形状、seed、dtype、device、容差与目标验收等级，并与同配置的独立原生 PyTorch 对照。验收范围是选定配置，不要求把任务目录下全部脚本或模型跑完。DeepSpeed 大模型超过现有显存，不阻塞另一个可运行代表配置的验收。

未选择的配置和缺少硬件的配置保持未验证，不算失败；不得外推其他模型、checkpoint、dtype 或设备。表中的“部分”描述覆盖范围，不表示已验收代表配置失败。选定配置实际出现的失败仍须记录并解决，不能借代表配置选择隐藏失败。

所有真实运行层级都要证明实际工作负载在声明硬件上执行且零后端 fallback。CPU 对 CPU；加速卡与同后端独立 oracle 对比，CUDA、ROCm、Ascend 分别验收。父进程探针不能证明各测试节点或 worker 的设备放置。当前通用官方 runner 记录本身不足以证明这些放置条件或 L2/L3/L4。


下表仅列原始官方测试，以及有固定官方教程使用依据、经 main 入口和调用签名静态核实的公开训练/checkpoint CLI 模块。单测汇总行不代表全部参数组合或硬件通过；本地资源、依赖和分布式启动要求以原件为准。固定快照没有独立 examples 目录，教程链接保留在[上游指南](upstream-guide.md)。

限制：adapter 明确拒绝 DeepCompile 与 elastic 启动。CLI 源码核实不是实际运行验收；训练、数值对齐和性能仍未验证，尚无 ROCm 与 Ascend runner。

## 支持情况

“单测”汇总所有官方测试目标。已有节点通过仅表示部分覆盖，即使每个模块都有通过节点，也不表示全部参数组合或硬件通过。具体目标和证据保留在测试说明与机器记录中。

| 测试 / 入口及原始来源 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | 调用方式（可能需要参数） |
|---|---|---|---|---|---|
| [单测](testing.md) | 未验证 | 未验证 | 未验证 | 未验证 | 见测试说明 |
| Universal checkpoint 转换<br>[ds_to_universal.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/checkpoint/ds_to_universal.py) · [官方用法](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/universal-checkpointing.md) | 未验证 | 未验证 | 未验证 | 未验证 | python -m deepspeed.checkpoint.ds_to_universal |
| 训练启动<br>[runner.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/launcher/runner.py) · [官方用法](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/getting-started.md) | 未验证 | 未验证 | 未验证 | 未验证 | python -m deepspeed.launcher.runner |
| ZeRO 权重导出<br>[zero_to_fp32.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/utils/zero_to_fp32.py) · [zero_to_torch.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/utils/zero_to_torch.py) · [官方用法](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zero.md) | 未验证 | 未验证 | 未验证 | 未验证 | python -m deepspeed.utils.zero_to_fp32<br>python -m deepspeed.utils.zero_to_torch |

运行 `python tools/feature_inventory.py --update` 将新增入口登记为未验证，再运行 `python tools/support_matrix.py --update`。删除或缩小来源必须提供显式审核原因；保留既有证据。[字段说明](../support/README.md) · [测试](testing.md)。
