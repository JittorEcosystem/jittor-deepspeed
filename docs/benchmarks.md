# 常用训练测速

[中文](benchmarks.md) · [English](benchmarks.en.md)

提供 basic（ZeRO 0）、accumulation（ZeRO 0、累积 4 次）和 zero2（实际请求并检查 ZeRO 2）三个单进程 MLP 场景。它们不是生产模型端到端性能，也不是数值对拍验收。当前没有发布任何实测速度。

每条命令要求已完成 quickstart。CPU 需要 DeepSpeed CPU accelerator 的依赖与可用 gloo；CUDA 需要 NVIDIA SDK/NCCL，拒绝将 HIP 当作 CUDA。缺依赖或不支持的算子会非零退出，不会跳过后给出分数。独立原生 PyTorch 环境使用 `--backend torch`，不得带 Jittor shim；两边参数必须相同。

```bash
python tools/benchmark_training.py --backend jittor --scenario basic --output "$STATE/basic.json"
python tools/benchmark_training.py --backend jittor --scenario accumulation --output "$STATE/accumulation.json"
python tools/benchmark_training.py --backend jittor --scenario zero2 --output "$STATE/zero2.json"
```

记录真实 backend 身份、设备、版本、尺寸、FP32、seed、warmup、同步边界、ZeRO stage、原始耗时、loss 与 fallback 计数。默认 warmup 5、测量 20 个 optimizer updates，batch 8、hidden 256；吞吐按 microbatch × accumulation 计。不同芯片结果不可直接归因于前端；当前不提供 ROCm/Ascend runner。
