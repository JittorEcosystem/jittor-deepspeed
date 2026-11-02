# jittor-deepspeed

[中文](README.md) · [English](README.en.md) · [使用文档](docs/index.md)

Jittor 的 DeepSpeed 下游集成，保留 `deepspeed.initialize` 和 Engine 的官方接口。公共 Torch 语义属于 jittor-compat，通用计算与设备能力属于 Jittor；本仓只维护 DeepSpeed 私有接口适配、配套测试与使用入口。

固定 DeepSpeed **0.19.7**（提交 `f5af15c2b4da10411e340850c00ba0cb5b14fd87`）；Jittor 与 jittor-compat 依赖固定到 `0a23c2410cf3571e15200466b4caf4019f90d8cf`。机器可校验版本约束见 [compatibility.json](compatibility.json)。当前仅有 host 契约验收，不声明完整训练、任何芯片或性能已通过。

- [安装与最小示例](docs/quickstart.md)
- [官方教程导航](docs/upstream-guide.md) · [测试](docs/testing.md) · [测速](docs/benchmarks.md)
- [唯一功能与芯片支持表](docs/support.md) · [开发维护](docs/development.md)

`jittor_deepspeed/` 是发行到 wheel 的实现；`tests/` 是本仓契约及独立运行的数值测试；`examples/` 保留官方 API 的最小示例；`tools/` 提供验证与测速入口。`upstream/` 的固定官方快照、逐文件 hash 和能力目录用于追踪来源，`support/` 的范围、证据与模板用于生成支持表。JSON 的用途分别见 [upstream 说明](upstream/README.md) 和 [support 说明](support/README.md)。原始运行数据放到仓库外。

官方用户范围主表从实际流程、配置类及字段、ZeRO 各阶段、优化器、调度和教程生成；源码覆盖与 adapter host 契约分别放附表，发现不等于设备验收。`tools/feature_inventory.py` 对固定来源做无导入扫描，`--update` 将新增条目登记为未验证并保留原证据。CI 拒绝缺行或过期条目；删除/缩小来源必须传入 `--review-removals "原因"` 并保留旧行审核，已验收来源变化必须先复核证据。运行时快照仅作参考数据。
