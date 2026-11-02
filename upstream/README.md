# 官方来源与能力发现

[中文](README.md) · [English](README.en.md)

`deepspeed/` 是官方固定提交的原文快照；LICENSE 保留 Apache-2.0 许可。快照包括 tests、教程、README、LICENSE 与完整 deepspeed 源码（含原生 kernel 及附带许可），仅供静态来源分析；测试仍针对安装的上游包，不从快照导入运行时。

`lock.json` 锁定仓库、提交、选择范围与每个文件的 SHA256。校验拒绝增加、删除或修改文件。`catalog.json` 从测试、教程和运行时来源生成 1369 条发现记录，带固定提交链接和分类。升级来源时重新导出并审核 hash，原始教程保留官方语言。

支持表聚合官方测试与有公开使用依据的 CLI 任务。生成和证据审核见[维护流程](../docs/development.md)、[记录格式](../support/README.md)。
