# 支持范围记录

[中文](README.md) · [English](README.en.md)

`scope.json` 记录能力分组、官方 catalog_refs、精确 test_nodes 和四类芯片状态。`results.json` 区分受控 host 基线与真实 runtime_runs；当前后者为空。`case.template.json` 是新增场景的字段模板，复制到 scope.cases 后填写官方来源，不直接作为证据。`upstream-suites.json` 只是可执行官方选择集，不表示通过。

将仓库外 runner 的真实证据审核后收录到 results.runtime_runs，以稳定 run_id 引用；场景填写实际 nodeid、hardware 列表与对应 run_id，再运行生成器。校验会拒绝 host 证据、设备/硬件/提交不匹配、未执行/skip/xfail/failure。不要把聚合分类的一两个测试泛化成整个类别支持；拆分场景并写清范围。生成的人类支持表只有 docs/support.md 及其英文版本。

证据中的核心、compat、集成包与 DeepSpeed 版本必须严格匹配 `compatibility.json`。记录的 adapter 文件清单与 SHA256 必须匹配当前运行时，包括新增/删除文件。单设备运行只能声明实际测得的硬件名称。

官方用户范围主表从实际流程、配置类及字段、ZeRO 各阶段、优化器、调度和教程生成；源码覆盖与 adapter host 契约分别放附表，发现不等于设备验收。`tools/feature_inventory.py` 对固定来源做无导入扫描，`--update` 将新增条目登记为未验证并保留原证据。CI 拒绝缺行或过期条目；删除/缩小来源必须传入 `--review-removals "原因"` 并保留旧行审核，已验收来源变化必须先复核证据。运行时快照仅作参考数据。
