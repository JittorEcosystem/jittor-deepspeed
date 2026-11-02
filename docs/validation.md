# 验证记录

[中文](validation.md) · [English](validation.en.md)

与支持表从同一份记录生成，每个任务固定一个标题。选择可运行的代表配置验证，不要求跑完所有脚本；未选配置保持未验证。

选择、执行和验收规则见[测试说明](testing.md)；字段与更新规则见[维护约定](../support/README.md#validation-template)。不手改生成状态，不另建日期报告。

记录中的断言只构成有限范围证据，不自动等于 L2 或完整模型验收。每种硬件分别要求真实工作负载放置与零 fallback。

<a id="unit-tests"></a>

## 单测

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="deepspeed-checkpoint-ds-to-universal-py"></a>

## Universal checkpoint 转换

[官方任务用法](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/universal-checkpointing.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="deepspeed-launcher-runner-py"></a>

## 训练启动

[官方任务用法](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/getting-started.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="zero-export"></a>

## ZeRO 权重导出

[官方任务用法](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zero.md)

| 设备 | 选定范围 | 结果 | 证据 | 未覆盖范围 |
|---|---|---|---|---|
| CPU | 尚未登记配置 | 未验证 | — | 未验证 |
| NVIDIA / CUDA | 尚未登记配置 | 未验证 | — | 未验证 |
| AMD / ROCm | 尚未登记配置 | 未验证 | — | 未验证 |
| Ascend | 尚未登记配置 | 未验证 | — | 未验证 |

<a id="execution-results"></a>

## 执行结果

主机契约：111 通过，0 跳过。仅受控 fixture 和工具检查，不代表数值或设备验收。

本仓基线尚未登记实际运行验收记录。

复现与验收要求见[测试说明](testing.md)。源码摘要及原始日志引用供维护者核查，见[记录格式](../support/README.md)。
