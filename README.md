# Jittor DeepSpeed

[English](README.en.md) · [使用文档](docs/index.md)

为固定版本的 **DeepSpeed** 提供 **Jittor + jittor-compat** 集成。安装并启用 Jittor 前端后，沿用官方 `deepspeed.initialize` 和 Engine API。

## 版本与状态

| 组件 | 配套版本 |
|---|---|
| DeepSpeed | 0.19.7 |
| Jittor / jittor-compat | 2.0.2 |
| 本 adapter | 2.0.0.dev1（开发版） |

当前验证覆盖主机端的适配与工具契约。真实设备运算、完整训练、数值一致性与性能尚未验收；DeepCompile 与 elastic 启动当前被 adapter 明确拒绝。CPU、CUDA、ROCm 和 Ascend 的具体状态见[功能与芯片支持](docs/support.md)。固定源码提交与版本约束见 [compatibility.json](compatibility.json)。

## 开始使用

1. 按[安装与运行](docs/quickstart.md)安装配套依赖、启用 Jittor 前端并尝试最小训练示例。
2. 参考[固定版本的官方教程](docs/upstream-guide.md)，使用官方 API，并核对所需功能的验收状态。
3. 运行目标任务后，按[测速指南](docs/benchmarks.md)比较训练步骤的耗时与吞吐。

## 文档

| 我要做什么 | 入口 |
|---|---|
| 安装并尝试运行 | [安装与运行](docs/quickstart.md) |
| 查询某功能、某芯片是否支持 | [功能与芯片支持](docs/support.md) |
| 使用官方教程与示例 | [官方教程导航](docs/upstream-guide.md) |
| 运行测试、查看当前验收 | [测试与验证](docs/testing.md) |
| 比较延迟与吞吐 | [测速](docs/benchmarks.md) |
| 升级适配或创建其他库的 adapter | [开发与维护](docs/development.md) |

## 仓库结构

```text
jittor_deepspeed/  DeepSpeed 专属适配代码
upstream/         固定版本的官方源码、测试与来源校验
tests/            adapter 自身测试
examples/         最小接入示例
support/          支持声明、当前测试证据及场景模板
tools/            测试、测速和维护工具
docs/             面向使用者与维护者的文档
```

每个下游项目独立维护一个仓库；通用计算能力修回 Jittor，Torch 公共语义修回 jittor-compat。本仓负责 DeepSpeed 专属适配，支持声明以本项目的实际测试为依据；官方功能目录中的待验收条目不代表已经支持。

[许可证](LICENSE.txt) · [官方 DeepSpeed](https://github.com/deepspeedai/DeepSpeed)
