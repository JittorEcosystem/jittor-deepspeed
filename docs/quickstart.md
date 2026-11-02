# 安装与使用

[English](quickstart.en.md) · [首页](../README.md)

在独立 Python 3.11 环境中，从本仓目录安装配套依赖：

```bash
python -m pip install '.[upstream]'
```

`jittor-compat` 固定到配套源码提交；上游 DeepSpeed 固定为 0.19.7。启用 Jittor 的 Torch 前端后，`jittor.module_patches` 发现 `jittor_deepspeed` 插件。必须在导入 DeepSpeed 前启用；未知版本或源码哈希变化会明确拒绝。

```python
import torch
import jittor
assert issubclass(torch.Tensor, jittor.Var)
from jittor_deepspeed import arm
arm()
import deepspeed
```

然后沿用官方 `deepspeed.initialize`、Engine 的 backward/step 和保存恢复接口。前端配置见 [Jittor Torch shim 文档](https://github.com/Jittor/jittor/blob/2.0-refactor/docs/compatibility/torch-shim.md)。完整训练方法参考[官方教程](https://www.deepspeed.ai/tutorials/)；教程中的能力不自动成为本仓支持声明。

DeepCompile 和 elastic 启动尚未支持；私有 CPU shared-memory 扩展选择上游公共 collective 路径。当前没有独立仓库完成全模型训练的声明。
