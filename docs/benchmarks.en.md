# Training microbenchmarks

[中文](benchmarks.md) · [English](benchmarks.en.md)

Three single-rank MLP scenarios are provided: basic (ZeRO 0), accumulation (ZeRO 0 with four microsteps), and zero2 (requests and verifies actual ZeRO 2). These are not production end-to-end performance or numerical parity acceptance. No measured speed is published.

Complete quickstart first. CPU needs DeepSpeed CPU accelerator dependencies and usable gloo; CUDA needs NVIDIA SDK/NCCL and rejects HIP-as-CUDA. Missing dependencies and unsupported operators fail nonzero instead of generating a score. Use `--backend torch` in a separate native PyTorch environment without the Jittor shim, with identical settings.

```bash
python tools/benchmark_training.py --backend jittor --scenario basic --output "$STATE/basic.json"
python tools/benchmark_training.py --backend jittor --scenario accumulation --output "$STATE/accumulation.json"
python tools/benchmark_training.py --backend jittor --scenario zero2 --output "$STATE/zero2.json"
```

Records backend ownership, actual device, versions, dimensions, FP32, seed, warmup, synchronization, ZeRO stage, raw timings, loss and fallback counters. Defaults: 5 warmup and 20 measured optimizer updates, batch 8, hidden 256; throughput counts microbatch × accumulation. Cross-hardware differences cannot be attributed to the frontend; ROCm/Ascend runners are not provided.
