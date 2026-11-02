# 测试分层与官方测试

[中文](testing.md) · [English](testing.en.md)

host 测试用受控 framework fixtures 验证来源、版本、事务回滚与参数转发；不执行 JIT。`tests/test_runtime_norm.py` 的 21 个数值用例必须另行在已启用 Jittor 前端的环境中运行。官方快照保留 377 个 tests 文件（包含辅助文件），整个快照共 1457 个文件；不意味着这些文件已通过。

官方 runner 仅选择 `support/upstream-suites.json` 的子集：config 包含 `tests/unit/runtime/test_ds_config_model.py` 与 `tests/unit/runtime/zero/test_zero_config.py`；engine 包含 `tests/unit/runtime/test_ds_initialize.py`；zero 包含 `tests/unit/runtime/zero/test_zero_context.py`。未选测试不执行，包括其它 optimizer、inference、offload、communication 等；不是全量验收。保留官方 conftest、marks 与分布式启动行为，需要原测试依赖和对应硬件。仅父进程 device probe 不能证明子进程放置，分布式验收需独立子进程证据。

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
python tools/upstream_inventory.py
# Activated Jittor environment, separate from host contracts:
python -m pytest -q --runtime tests/test_runtime_norm.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite config --evidence "$STATE/config.json"
```

runner 禁用外部 pytest 自动插件和环境参数，禁止写入快照缓存；收集为空或全部 skip/xfail 时非零退出。证据含每个节点的 setup/call/teardown；原始 JSON 必须在仓库外，拒绝覆盖。

runner 将原文官方测试复制到仓库外临时目录，不携带参考运行时源码，防止官方 conftest 的路径设置遮蔽已安装的 DeepSpeed 包。

支持页将官方测试汇总为“单测”一行。完整测试模块清单及逐项设备/证据映射保留在 [scope.json](../support/scope.json)，实际运行记录见 [results.json](../support/results.json)。部分已记录节点通过只表示部分覆盖，不等于全套测试验收。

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

[验证记录](validation.md)
