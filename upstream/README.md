# 官方来源与能力发现

[中文](README.md) · [English](README.en.md)

`deepspeed/` 是官方固定提交的原文快照；LICENSE 保留 Apache-2.0 许可。仅选 tests、教程、README 和 LICENSE，没有复制 DeepSpeed 运行时；测试针对安装的上游包。

`lock.json` 锁定仓库、提交、选择范围与每个文件的 SHA256。校验拒绝增加、删除或修改文件。`catalog.json` 从测试文件和教程路径生成 334 条发现记录，带固定提交链接和分类；不是 pytest node 清单，也不是 334 个已支持功能。修改能力发现规则后重新生成，升级来源时重新导出并审核 hash。原始教程保留官方语言，不伪装成本仓翻译。
