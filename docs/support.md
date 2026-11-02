# 功能与芯片支持

[中文](support.md) · [English](support.en.md)

下表从固定官方测试和教程发现候选能力。收录与 host 契约通过均不代表设备支持。

官方快照包含 377 个测试及配套文件，不是 377 项测试通过。选择集与执行边界见[测试说明](testing.md)。

| 能力 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [accelerator](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/accelerator/test_mps_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [autotuning](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/autotuning/test_autotuning.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [检查点与恢复](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/datastates-async-checkpointing.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [通信](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/comms-logging.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [编译](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/torch_compile/test_compile.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [elasticity](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/elasticity/test_elastic.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [基础配置与入门](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/MoQ-tutorial.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [hybrid_engine](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/hybrid_engine/test_he_all.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [推理](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/inference-tutorial.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [launcher](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/launcher/test_ds_arguments.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [linear](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/linear/test_ctx.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [module_inject](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/module_inject/test_fused_repartition.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [专家混合](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/v1/moe/test_autoep_autotp_bf16_folding_parity.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [monitor](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/monitor/test_monitor.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [CPU/NVMe 卸载](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ulysses-offload.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ops](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/ops/accelerators/test_accelerator_backward.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/test_mup_optimizers.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [pipe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/pipe/test_pipe_module.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [流水线](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/pipeline.md) | 未验证 | 未验证 | 未验证 | 未验证 |
| [精度配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/half_precision/onebit/test_onebit.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [profiling](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/profiling/flops_profiler/test_flops_profiler.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [Engine 运行](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/pipe/test_pipe.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [sequence](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/sequence/test_apply_rotary_pos_emb.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ulysses_alst](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/ulysses_alst/test_tiled_compute.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [utils](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/utils/test_byte_cast.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [v1](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/v1/accelerator/test_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 |
| [ZeRO 分片](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixed_precision_zeropp.md) | 未验证 | 未验证 | 未验证 | 未验证 |

host 证据使用受控包 fixtures，覆盖版本/源码拒绝、所有权、回滚和 norm 参数转发。本仓完整训练、数值对拍与性能仍需真实运行验收。

当前适配会明确拒绝 DeepCompile 与 elastic 启动。表格记录验收状态，不是上游是否具有此功能。

更新 `support/scope.json` 和真实的 `support/results.json` 证据后，执行 `python tools/support_matrix.py --update`。字段含义见[support 说明](../support/README.md)。
