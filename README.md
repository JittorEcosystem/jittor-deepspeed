# Jittor DeepSpeed

[English](README.en.md)

通过 Jittor 兼容层使用固定版本的 DeepSpeed。独立维护 DeepSpeed 私有入口的适配，保留上游 Engine 和公共 API。

| 组件 | 版本 |
|---|---|
| DeepSpeed | 0.19.7，源码与关键文件哈希固定 |
| Jittor / jittor-compat | 2.0.2 |
| jittor-deepspeed | 2.0.0.dev1 |

当前独立仓库通过 30 项 host 契约；真实张量、设备和完整训练验收仍需分别运行。

- [安装与使用](docs/quickstart.md)
- [功能与芯片支持](docs/support.md)
- [测试与维护](docs/development.md)
- [官方教程](https://www.deepspeed.ai/tutorials/)

运行实现放在 `jittor_deepspeed/`，测试放在 `tests/`，安装包不携带测试。通用算子修复属于 Jittor，公共 Torch 语义属于 compat。

[Apache 2.0 许可证](LICENSE.txt)
