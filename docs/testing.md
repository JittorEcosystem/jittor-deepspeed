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

### 代表配置验收

运行前选择当前硬件能够承载的代表脚本和模型/checkpoint，记录脚本入口、checkpoint、输入形状、seed、dtype、device、容差与目标验收等级，并与同配置的独立原生 PyTorch 对照。验收范围是选定配置，不要求把任务目录下全部脚本或模型跑完。DeepSpeed 大模型超过现有显存，不阻塞另一个可运行代表配置的验收。

未选择的配置和缺少硬件的配置保持未验证，不算失败；不得外推其他模型、checkpoint、dtype 或设备。表中的“部分”描述覆盖范围，不表示已验收代表配置失败。选定配置实际出现的失败仍须记录并解决，不能借代表配置选择隐藏失败。
