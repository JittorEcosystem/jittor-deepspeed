# 测试与维护

[English](development.en.md) · [首页](../README.md)

host 测试读取已安装的 `jittor-compat` 公共机制，不初始化 JIT。也可显式设置 `JITTOR_COMPAT_SOURCE` 指向配套 `jittor/compat` 目录；不会猜测相邻主仓路径。

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
python -m build --no-isolation --outdir "$ARTIFACT_DIR"
python tools/check_artifacts.py "$ARTIFACT_DIR"
```

真实张量回归在启用 Jittor Torch 前端的独立进程中执行：

```bash
python -m pytest --runtime -q
```

该命令使用前端当前设备，不自动授予 CUDA/NPU 验收；目标设备还需明确配置并记录身份与回退计数。默认 host 与 runtime 是两个独立运行，不混用假模块。

`tests/test_contract.py` 的 DeepSpeed 源码是人工受控 fixtures，不是官方测试副本；`tests/test_runtime_norm.py` 保存已存在的数值回归。原始实现来源为 [Jittor 配套提交](https://github.com/Jittor/jittor/tree/0a23c2410cf3571e15200466b4caf4019f90d8cf/adapters/jittor_adapters/deepspeed)。官方源码与教程链接到 [DeepSpeed 固定提交](https://github.com/deepspeedai/DeepSpeed/tree/f5af15c2b4da10411e340850c00ba0cb5b14fd87)。

升级时先复现，再按核心/compat/库私有逻辑分流。保留版本拒绝、源码拒绝、所有权冲突和回滚负向测试。wheel 仅含运行模块；sdist 包含测试、文档、支持模板。历史通过 Git 管理。
