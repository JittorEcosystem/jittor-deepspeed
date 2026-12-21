# 测试分层与官方测试

[中文](testing.md) · [English](testing.en.md)

host 测试用受控 framework fixtures 验证来源、版本、事务回滚与参数转发；不执行 JIT。`tests/test_runtime_norm.py` 的 21 个数值用例必须另行在已启用 Jittor 前端的环境中运行。

官方 runner 仅选择 `support/upstream-suites.json` 的子集：config 包含 `tests/unit/runtime/test_ds_config_model.py` 与 `tests/unit/runtime/zero/test_zero_config.py`；engine 包含 `tests/unit/runtime/test_ds_initialize.py`；zero 包含 `tests/unit/runtime/zero/test_zero_context.py`。保留官方 conftest、marks 与分布式启动行为，需要原测试依赖和对应硬件。分布式验收记录各 worker 的设备放置。

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
python tools/upstream_inventory.py
# Activated Jittor environment, separate from host contracts:
python -m pytest -q --runtime tests/test_runtime_norm.py tests/test_runtime_zero.py
python -m pytest -q --runtime tests/test_runtime_engine.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite config --evidence "$STATE/config.json"
```

在启用 Jittor 前端的独立 CPU 进程中，`test_runtime_zero.py` 用受控分片描述符检查梯度与检查点恢复。
安装 `.[upstream,test]` 后，`test_runtime_engine.py` 复用单个 Gloo 进程组，依次用真实 DeepSpeed 引擎检查 ZeRO 0 至 3。每个阶段在二输入线性层上执行两步 AdamW，核对损失、输入梯度、完整参数梯度、步数及聚合后的权重。它不覆盖多进程通信。

runner 禁用外部 pytest 自动插件和环境参数，禁止写入快照缓存；收集为空或全部 skip/xfail 时非零退出。证据含每个节点的 setup/call/teardown；原始 JSON 必须在仓库外，拒绝覆盖。

runner 将原文官方测试复制到仓库外临时目录，不携带参考运行时源码，防止官方 conftest 的路径设置遮蔽已安装的 DeepSpeed 包。

支持页将官方测试汇总为“单测”一行。完整测试模块清单及逐项设备/证据映射保留在 [scope.json](../support/scope.json)，实际运行记录见 [results.json](../support/results.json)。

## 验收标准与状态含义

未验证表示匹配证据缺失或不完整；不支持表示已知限制；阻塞表示前置条件阻止执行；失败记录违反断言的结果。不适用须说明场景理由。“部分”描述选定配置的实测覆盖范围。

| 层级 | 所需证据 |
|---|---|
| Host | 工具、fixture、元数据与打包契约。 |
| L1：可执行 | 官方 API 在声明设备上成功完成执行。 |
| L2：数值一致 | 独立原生 PyTorch 使用相同上游版本、checkpoint、全部参数/buffers、输入、seed、dtype 和设备。比较相关输出/logits/loss 及所有有意义的输入梯度和参数梯度，包括 None/零/NaN/Inf 语义。逐 dtype 声明 atol/rtol。推理或不可微输入须说明 backward 不适用的理由。 |
| L3：可训练 | 在 L2 基础上核对多步 loss、参数与优化器状态轨迹；声明 checkpoint 能力时验证保存、恢复及继续训练。 |
| L4：性能验收 | 达到所需正确性深度后，以真实任务规模、同步预热测量、峰值内存、独立基线和预先声明的阈值验收。 |

### 代表配置验收

执行前选择当前硬件可运行的脚本与模型/checkpoint，记录脚本、checkpoint、输入形状、seed、dtype、设备、容差、目标等级及候选端/参考端命令，与同配置的独立原生 PyTorch 对照。

验收覆盖选定配置；其他模型、精度、设备和脚本保持未验证。超出显存的大模型可暂不选择，先验收可运行的小模型。“部分”覆盖保留代表配置已验收的结果。选定配置实际出现的失败须记录并解决。

各运行等级均要求工作负载逐节点及 worker 位于声明硬件，并且零 fallback。CPU、CUDA、ROCm、Ascend 分别使用相同物理硬件上的独立参考。通用 runner 记录父进程放置；设备验收还需逐节点和 worker 证据。

[验证记录](validation.md)

支持表仅展示 NVIDIA / CUDA、AMD / ROCm、Ascend。CPU 用于内部回归和数值对拍，已有 CPU 证据保留在验证记录中；每个示例无需先通过 CPU 验收。CUDA 可直接与同一设备上的独立原生 PyTorch 对拍，ROCm、Ascend 同理；前向、相关参数与输入梯度、容差、实际设备放置及零 fallback 要求保持不变。

## ZeRO 反向传播

普通引擎和 DeepCompile 走同一个引擎入口。只有第 3 阶段释放到空占位的自有参数、有效分片和完整逻辑布局都匹配时，才保留完整梯度。拒绝交回常规路径。直接调用 Tensor.backward 时需要相同的分片与梯度元数据，当前引擎已设置的归属限制始终优先。支持组合接口的 Core 还会在检查点回放时保留原参数对象。旧公开 Core 仅提供梯度布局作用域。

在已启用兼容前端的独立环境执行 `python -m pytest --runtime tests/test_runtime_norm.py tests/test_runtime_zero.py`。后者使用真实张量和受控的分片状态，核对梯度值、检查点钩子及异常恢复。完整分布式训练需要独立设备回执。

支持页保留公开基线的历史记录。`tools/support_matrix.py` 同时核验历史来源和待验适配器的文件摘要。版本变化时要重新审核清单。新运行的校验始终使用当前实现。
