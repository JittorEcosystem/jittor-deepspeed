# 支持范围记录

[中文](README.md) · [English](README.en.md)

`scope.json` 记录能力分组、官方 catalog_refs、精确 test_nodes 和四类芯片状态。`results.json` 区分受控 host 基线与真实 runtime_runs；当前后者为空。`case.template.json` 是新增场景的字段模板，复制到 scope.cases 后填写官方来源，不直接作为证据。`upstream-suites.json` 只是可执行官方选择集，不表示通过。

将仓库外 runner 的真实证据审核后收录到 results.runtime_runs，以稳定 run_id 引用；场景填写实际 nodeid、hardware 列表与对应 run_id，再运行生成器。校验会拒绝 host 证据、设备/硬件/提交不匹配、未执行/skip/xfail/failure。不要把聚合分类的一两个测试泛化成整个类别支持；拆分场景并写清范围。生成的人类支持表只有 docs/support.md 及其英文版本。

证据中的核心、compat、集成包与 DeepSpeed 版本必须严格匹配 `compatibility.json`。记录的 adapter 文件清单与 SHA256 必须匹配当前运行时，包括新增/删除文件。单设备运行只能声明实际测得的硬件名称。

支持表只列原始官方测试与静态核实的独立 CLI 模块。配置类、内部符号、源码分组和普通教程仅保留作来源参考，不作为支持项。`tools/feature_inventory.py --update` 将新入口登记为未验证并保留证据；删除条目必须提供 `--review-removals` 原因。CI 校验发现清单完整性，运行时快照仅作参考数据。
