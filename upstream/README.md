# 官方来源与能力发现

[中文](README.md) · [English](README.en.md)

`deepspeed/` 是官方固定提交的原文快照；LICENSE 保留 Apache-2.0 许可。快照包括 tests、教程、README、LICENSE 与完整 deepspeed 源码（含原生 kernel 及附带许可），仅供静态来源分析；测试仍针对安装的上游包，不从快照导入运行时。

`lock.json` 锁定仓库、提交、选择范围与每个文件的 SHA256。校验拒绝增加、删除或修改文件。`catalog.json` 从测试、教程和运行时来源生成 1369 条发现记录，带固定提交链接和分类；不是 pytest node 清单，也不是 1369 个已支持功能。修改能力发现规则后重新生成，升级来源时重新导出并审核 hash。原始教程保留官方语言，不伪装成本仓翻译。

官方用户范围主表从实际流程、配置类及字段、ZeRO 各阶段、优化器、调度和教程生成；源码覆盖与 adapter host 契约分别放附表，发现不等于设备验收。`tools/feature_inventory.py` 对固定来源做无导入扫描，`--update` 将新增条目登记为未验证并保留原证据。CI 拒绝缺行或过期条目；删除/缩小来源必须传入 `--review-removals "原因"` 并保留旧行审核，已验收来源变化必须先复核证据。运行时快照仅作参考数据。

上游 `deepspeed/accelerator`、`deepspeed/ops/csrc`、`deepspeed/ops/op_builder` 符号链接在 `lock.json.source_aliases` 记录；参考快照保留其顶层 `accelerator/`、`csrc/`、`op_builder/` 原始目标文件，不复制符号链接。原生源码及附带许可均保留原字节。
