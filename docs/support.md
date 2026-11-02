# 官方功能与芯片支持范围

[中文](support.md) · [English](support.en.md)

## 单测与当前验收

Host：98 项通过，仅受控 fixtures 与工具检查，没有张量或设备执行。官方候选端证据记录：0 份；当前不声明数值、训练或性能已验收。

在安装了配套 compat 机制的环境中运行：

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
```

host、runtime norm 与官方子集命令见[测试说明](testing.md)；记录见 [results.json](../support/results.json)。fixture 通过不能授予硬件支持。

## 验收标准与状态含义

未验证表示缺少匹配证据或未达到要求的验证深度，不等于不支持。不支持表示已有明确限制或主动拒绝；不适用必须说明理由。通过/部分仅指列出的断言与实测边界通过（部分仅覆盖子集），已有行不会自动获得 L2 或 L3。

| 层级 | 所需证据 |
|---|---|
| Host | 仅工具、fixtures 与打包契约，不代表数值或设备验收。 |
| L1 — 能运行 | 声明场景中真实官方 API 无错误完成；不代表数值一致。 |
| L2 — 数值一致 | 独立原生 PyTorch oracle，固定库版本、相同 checkpoint、全部参数/buffers、输入、seed、dtype 和 device；比较输出/logits/loss 及全部有意义的输入梯度、参数梯度，区分 None、零、NaN、Inf 语义。提前声明各 dtype 的 atol/rtol，按容差比较，不要求逐位相同。推理或不可微输入的 backward 不适用必须解释原因。 |
| L3 — 能训练 | 在 L2 上核对多步 loss、参数和 optimizer state 轨迹；声称支持 checkpoint 时还要验证保存/恢复。单次前向反向不够。 |
| L4 — 性能验收 | 正确性成立后，用真实尺寸、同步计时和峰值显存对比独立基线，声明测量协议与验收阈值；仅能执行或 tiny 输入计时不够。 |

所有真实运行层级都要证明实际工作负载在声明硬件上执行且零后端 fallback。CPU 对 CPU；加速卡与同后端独立 oracle 对比，CUDA、ROCm、Ascend 分别验收。父进程探针不能证明各测试节点或 worker 的设备放置。当前通用官方 runner 记录本身不足以证明这些放置条件或 L2/L3/L4。


发现扫描固定版本的 1035 个运行时源码文件与官方教程；另保留 377 个测试及配套文件。收录不代表 API 或硬件验收。

限制：adapter 明确拒绝 DeepCompile 与 elastic 启动。完整训练、多进程设备放置、数值对拍和性能仍未验收；尚无 ROCm 与 Ascend runner。

主表覆盖用户流程、实际配置类及字段、优化器、调度与教程。源码覆盖附表仅用于追踪待细化实现，不计作额外用户功能；扫描不保证所有 API 语义均已完整枚举。

## Adapter host 契约附表

以下受控 fixtures 只验证 host 契约，不能将主表任何设备状态提升为通过。

| 契约 | 本仓测试来源 |
|---|---|
| version / source / ownership / rollback | [test_contract.py](../tests/test_contract.py) |
| norm forwarding / finite checks | [tests](../tests) |
| official coverage / stale evidence rejection | [test_tools.py](../tests/test_tools.py) |

## 原测试验证场景（保留证据）

| 能力 / 官方来源 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | 范围 / 字段 |
|---|---|---|---|---|---|
| [accelerator](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/accelerator/test_mps_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [autotuning](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/autotuning/test_autotuning.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [检查点与恢复](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/datastates-async-checkpointing.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [通信](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/comms-logging.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [编译](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/torch_compile/test_compile.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [elasticity](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/elasticity/test_elastic.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [基础配置与入门](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/MoQ-tutorial.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [hybrid_engine](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/hybrid_engine/test_he_all.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [推理](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/inference-tutorial.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [launcher](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/launcher/test_ds_arguments.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [linear](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/linear/test_ctx.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [module_inject](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/module_inject/test_fused_repartition.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [专家混合](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/v1/moe/test_autoep_autotp_bf16_folding_parity.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [monitor](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/monitor/test_monitor.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [CPU/NVMe 卸载](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ulysses-offload.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ops](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/ops/accelerators/test_accelerator_backward.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/test_mup_optimizers.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [pipe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/pipe/test_pipe_module.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [流水线](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/pipeline.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [精度配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/half_precision/onebit/test_onebit.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [profiling](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/profiling/flops_profiler/test_flops_profiler.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [Engine 运行](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/pipe/test_pipe.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [sequence](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/sequence/test_apply_rotary_pos_emb.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ulysses_alst](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/ulysses_alst/test_tiled_compute.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [utils](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/utils/test_byte_cast.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [v1](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/v1/accelerator/test_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO 分片](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixed_precision_zeropp.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |

## 官方用户功能主表

| 能力 / 官方来源 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | 范围 / 字段 |
|---|---|---|---|---|---|
| [CPU / CUDA / 其它官方 accelerator 选择](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/abstract_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [训练 Engine：初始化、反向、更新](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO 1 / 2：优化器与梯度分片](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/stage_1_and_2.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO 3：参数分片](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/stage3.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO 参数初始化与收集](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/partition_parameters.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [优化器 CPU / NVMe offload](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/offload_config.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [参数 CPU / NVMe offload](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/swap_tensor/partitioned_param_swapper.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [流水线并行训练](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/pipe/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [张量并行 / 自动张量并行](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/module_inject/auto_tp.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [序列并行](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/sequence_parallel/ulysses_sp.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [MoE 路由与专家并行](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/moe/layer.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [分布式初始化与 collectives](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/comm/comm.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [推理 Engine 与 kernel injection](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/engine.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [推理 V2 与动态批处理](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/engine_v2.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [推理权重量化](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/quantization/quantization.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [训练量化与权重量化](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/quantize.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [压缩、剪枝与量化调度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compression/helper.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [激活重计算与分区](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/activation_checkpointing/checkpointing.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [分布式 checkpoint 与转换](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/checkpoint/deepspeed_checkpoint.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [FP16 与动态 loss scaling](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/fp16/fused_optimizer.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [BF16 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/bf16_optimizer.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [Torch autocast 混合精度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/torch_autocast.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [数据效率、课程学习与采样](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/data_pipeline/data_sampling/data_sampler.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [自动调优](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/autotuning/autotuner.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [FLOPs 与吞吐分析](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/profiling/flops_profiler/profiler.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [DeepCompile（adapter 明确拒绝）](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compile/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [Elastic 启动（adapter 明确拒绝）](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/elasticity/elastic_agent.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [训练/推理 Hybrid Engine](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/hybrid_engine.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [CommsLoggerConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/comm/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, prof_all, prof_ops, verbose, debug |
| [CompileConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compile/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | deepcompile, free_activation, free_activation_threshold, offload_activation, offload_activation_pin_memory, offload_opt_states, double_buffer, symmetric_memory, debug_log, offload_parameters, sync_before_reduce, sync_after_reduce, sync_before_allgather, sync_after_allgather, keep_int_input_tensors, keep_all_input_tensors, passes |
| [DeepSpeedTPConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, tp_size, tp_grain_size, mpu, tp_group |
| [DeepSpeedMoEConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, ep_size, moe_experts, type, ep_mp_group, ep_group |
| [BaseQuantConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, num_bits, q_type, q_groups |
| [WeightQuantConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, quantized_initialization, post_init_quant |
| [ActivationQuantConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled |
| [QKVQuantConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled |
| [QuantizationConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, activation, weight, qkv |
| [InferenceCheckpointConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | checkpoint_dir, save_mp_checkpoint_path, base_dir |
| [DeepSpeedInferenceConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | replace_with_kernel_inject, dtype, tensor_parallel, enable_cuda_graph, use_triton, triton_autotune, zero, triangular_masking, moe, keep_module_on_host, quant, checkpoint, base_dir, set_empty_params, save_mp_checkpoint_path, checkpoint_config, return_tuple, training_mp_size, replace_method, injection_policy, injection_policy_tuple, config, max_out_tokens, min_out_tokens, transposed_mode, mp_size, mpu, ep_size, ep_group, ep_mp_group, moe_experts, moe_type |
| [DSEmbeddingsConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/modules/configs/embedding_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | residual_dtype, embedding_dim, positional_embedding, positional_offset, use_token_type, output_normalization |
| [DSLinearConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/modules/configs/linear_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | in_channels, out_channels, activation, input_dtype, output_dtype |
| [DSMoEConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/modules/configs/moe_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | model_dim, intermediate_features, n_experts, top_k, input_dtype, output_dtype, activation, normalize_scores |
| [DSNormConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/modules/configs/norm_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | type, channels, residual_dtype, input_dtype, output_dtype, eps |
| [DSUnembedConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/modules/configs/unembed_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | dtype, norm_type, model_dim, max_sequences, vocab_size |
| [LoRAConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/linear/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | lora_r, lora_alpha, base_weight_sharding, offload, offload_ratio, delay_lora_init, target_mods |
| [QuantizationConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/linear/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | q_bits, mantissa_bits, group_size, q_dtype |
| [TPLayerSpec 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/module_inject/autotp_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | patterns, partition_type, shape, partition_dim, model_types, gather_output, grad_allreduce |
| [AutoTPConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/module_inject/autotp_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | tp_size, layer_specs, embedding_partition_dim, lm_head_patterns, use_default_specs, strict_mode |
| [TensorBoardConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/monitor/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, output_path, job_name |
| [WandbConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/monitor/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, group, team, project |
| [CSVConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/monitor/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, output_path, job_name |
| [CometConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/monitor/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, samples_log_interval, project, workspace, api_key, experiment_name, experiment_key, online, mode |
| [DeepSpeedMonitorConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/monitor/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | tensorboard, comet, wandb, csv_monitor |
| [DeepSpeedCPUAdagrad 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adagrad/cpu_adagrad.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [DeepSpeedCPUAdam 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adam/cpu_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [FusedAdam 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adam/fused_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZenFlowCPUAdam 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adam/zenflow_cpu_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZenFlowSelectiveAdamW 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adam/zenflow_torch_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZenFlowSelectiveAdamW_stage3 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adam/zenflow_torch_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [FusedLamb 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/lamb/fused_lamb.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [DeepSpeedCPULion 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/lion/cpu_lion.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [FusedLion 优化器](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/lion/fused_lion.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [HybridEngineConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, max_out_tokens, inference_tp_size, release_inference_cache, pin_parameters, tp_gather_partition_size, enable_cuda_graph |
| [LRRangeTest 学习率调度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/lr_schedules.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [OneCycle 学习率调度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/lr_schedules.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [WarmupLR 学习率调度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/lr_schedules.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [WarmupDecayLR 学习率调度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/lr_schedules.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [WarmupCosineLR 学习率调度](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/lr_schedules.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [DeepSpeedBF16Config 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/precision_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, immediate_grad_update, check_grad_overflow, bf16_master_weights_and_grads, bf16_optimizer_states |
| [DeepSpeedFP16Config 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/precision_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, auto_cast, loss_scale, initial_scale_power, loss_scale_window, hysteresis, consecutive_hysteresis, min_loss_scale, fp16_master_weights_and_grads |
| [TPConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/tensor_parallel/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | tp_size, tp_grain_size, mpu, tp_group |
| [TPTrainingConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/tensor_parallel/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | dtype, autotp_size, tp_overlap_comm, tensor_parallel, injection_policy_tuple, partition_config, preset_model, keep_module_on_host, replace_with_kernel_inject |
| [ZenFlowConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zenflow/zenflow_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | topk_ratio, select_strategy, select_interval, update_interval, overlap_step, offload, auto_ratio, full_warm_up_rounds, pt_reserved_cores_perc, steps_per_epoch |
| [ZeRO stage 0：disabled](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/config.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO stage 1：optimizer_states](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/config.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO stage 2：gradients](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/config.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [ZeRO stage 3：weights](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/config.py) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [DeepSpeedZeroConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | stage, contiguous_gradients, reduce_scatter, reduce_bucket_size, use_multi_rank_bucket_allreduce, allgather_partitions, allgather_bucket_size, overlap_comm, compute_grad_norm, load_from_fp32_weights, elastic_checkpoint, offload_param, offload_optimizer, zenflow, sub_group_size, cpu_offload_param, cpu_offload_use_pin_memory, cpu_offload, prefetch_bucket_size, param_persistence_threshold, model_persistence_threshold, max_live_parameters, max_reuse_distance, gather_16bit_weights_on_model_save, module_granularity_threshold, use_all_reduce_for_fetch_params, allgather_sequential, stage3_gather_fp16_weights_on_model_save, ignore_unused_parameters, legacy_stage1, round_robin_gradients, parameter_alignment, zero_hpz_partition_size, zero_quantized_weights, zero_quantized_nontrainable_weights, zero_quantized_gradients, zeropp_loco_param, memory_efficient_linear, pipeline_loading_checkpoint, override_module_apply, log_trace_cache_warnings, enable_sanity_checks, save_muon_momentum_buffer_in_memory, leaf_module |
| [DeepSpeedZeroLeafModuleConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/leaf_module_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | classes, names, name_suffixes |
| [DeepSpeedZeroOffloadParamConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/offload_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | device, nvme_path, buffer_count, buffer_size, max_in_cpu, pin_memory |
| [DeepSpeedZeroOffloadOptimizerConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/offload_config.py) | 未验证 | 未验证 | 未验证 | 未验证 | device, nvme_path, buffer_count, pin_memory, pipeline_read, pipeline_write, fast_init, ratio, super_offload, cpuadam_cores_perc |
| [DeepSpeedThroughputTimerConfig 配置](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/utils/config.py) | 未验证 | 未验证 | 未验证 | 未验证 | enabled, synchronized |
| [官方教程：DeepSpeed Mixture-of-Quantization (MoQ)](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/MoQ-tutorial.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DeepSpeed Accelerator Abstraction Interface](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/accelerator-abstraction-interface.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DeepSpeed Accelerator Setup Guides](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/accelerator-setup-guide.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Installation Details](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/advanced-install.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Automatic Tensor Parallelism for HuggingFace Models](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/automatic-tensor-parallelism.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Automatic Tensor Parallelism (Training)](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/autotp-training.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Autotuning](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/autotuning.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Getting Started with DeepSpeed on Azure](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/azure.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：BingBertSQuAD Fine-tuning](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/bert-finetuning.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：BERT Pre-training](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/bert-pretraining.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：CIFAR-10 Tutorial](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/cifar-10.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Communication Logging](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/comms-logging.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Curriculum Learning: A Regularization Method for Efficient and Stable Billion-Scale GPT Model Pre-Training](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/curriculum-learning.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DeepSpeed Data Efficiency: A composable library that makes better use of data, increases training efficiency, and improves model quality](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/data-efficiency.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DataStates-LLM Checkpointing Engine](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/datastates-async-checkpointing.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DeepNVMe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/deepnvme.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Domino](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/domino.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Getting Started with DeepSpeed-Ulysses for Training Transformer Models with Extreme Long Sequences](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ds-sequence.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DS4Sci_EvoformerAttention eliminates memory explosion problems for scaling Evoformer-centric structural biology models](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ds4sci_evoformerattention.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Flops Profiler](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/flops-profiler.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DCGAN Tutorial](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/gan.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Getting Started](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/getting-started.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Getting Started with DeepSpeed for Inferencing Transformer based Models](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/inference-tutorial.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Training your large model with DeepSpeed](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/large-models-w-deepspeed.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Learning Rate Range Test](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/lrrt.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Megatron-LM GPT2](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/megatron.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Mixed Precision ZeRO++](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixed_precision_zeropp.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Getting Started with DeepSpeed-MoE for Inferencing Large-Scale MoE Models](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixture-of-experts-inference.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Mixture of Experts for NLG models](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixture-of-experts-nlg.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Mixture of Experts (DeepSpeed MoE)](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixture-of-experts.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Monitor](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/monitor.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：1-Cycle Schedule](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/one-cycle.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Pipeline Parallelism](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/pipeline.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Accelerating Training of Transformer-Based Language Models with Progressive Layer Dropping](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/progressive_layer_dropping.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Using PyTorch Profiler with DeepSpeed for performance debugging](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/pytorch-profiler.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DeepSpeed Transformer Kernel](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/transformer_kernel.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Arctic Long Sequence Training (ALST) for HF Transformers integration](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ulysses-alst-sequence-parallelism.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：DeepSpeed Ulysses-Offload](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ulysses-offload.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Universal Checkpointing with DeepSpeed: A Practical Guide](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/universal-checkpointing.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：ZenFlow](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zenflow.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：ZeRO-Offload](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zero-offload.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：Zero Redundancy Optimizer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zero.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |
| [官方教程：ZeRO++](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zeropp.md) | 未验证 | 未验证 | 未验证 | 未验证 |  |

## 源码覆盖附表（待细化）

| 能力 / 官方来源 | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | 范围 / 字段 |
|---|---|---|---|---|---|
| [源码覆盖待细化：accelerator/__init__.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/cpu_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/cpu_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/cuda_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/cuda_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/hpu_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/hpu_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/mlu_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/mlu_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/mps_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/mps_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/npu_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/npu_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/sdaa_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/sdaa_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/supa_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/supa_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：accelerator/xpu_accelerator.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/accelerator/xpu_accelerator.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：autotuning](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/autotuning/.gitignore) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：autotuning/config_templates](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/autotuning/config_templates/template_zero0.json) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：autotuning/tuner](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/autotuning/tuner/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：checkpoint](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/checkpoint/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：comm](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/comm/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：compat.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compat.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：compile](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compile/backend.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：compile/custom_ops](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compile/custom_ops/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：compile/passes](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compile/passes/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：compile/profilers](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compile/profilers/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：compression](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/compression/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：constants.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/constants.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/adagrad](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/adagrad/cpu_adagrad.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/adam](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/adam/cpu_adam.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/aio](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/aio/common/deepspeed_aio_common.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/compile](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/compile/deepcompile.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/cpu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/cpu/adam/fused_adam.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/deepspeed4science](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/deepspeed4science/evoformer_attn/attention.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/fp_quantizer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/fp_quantizer/fp_quantize.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/gds](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/gds/py_lib/deepspeed_gds_op.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/includes](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/includes/StopWatch.h) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/lamb](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/lamb/fused_lamb_cuda.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/lion](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/lion/cpu_lion.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/mps](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/mps/fused_adam.metal) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/pin_memory](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/pin_memory/deepspeed_pin_tensor.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/quantization](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/quantization/dequantize.cu) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/random_ltd](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/random_ltd/gather_scatter.cu) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/spatial](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/spatial/csrc/opt_bias_add.cu) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/transformer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/transformer/cublas_wrappers.cu) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/utils](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/utils/py_ds_utils.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：csrc/xpu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/csrc/xpu/adagrad/cpu_adagrad.cpp) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：datastates](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/datastates/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：elasticity](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/elasticity/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：env_report.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/env_report.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：git_version_info.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/git_version_info.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：inference](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：inference/quantization](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/quantization/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：inference/v2](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/inference/v2/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：io](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/io/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：launcher](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/launcher/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：linear](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/linear/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：model_implementations](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/model_implementations/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：model_implementations/diffusers](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/model_implementations/diffusers/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：model_implementations/features](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/model_implementations/features/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：model_implementations/transformers](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/model_implementations/transformers/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：module_inject](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/module_inject/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：module_inject/auto_ep_presets](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/module_inject/auto_ep_presets/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：module_inject/containers](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/module_inject/containers/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：moe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/moe/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：monitor](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/monitor/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：nvme](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/nvme/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/__init__.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/all_ops.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/all_ops.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/async_io.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/async_io.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/builder.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/builder.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/cpu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/cpu/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/cpu_adagrad.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/cpu_adagrad.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/cpu_adam.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/cpu_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/cpu_lion.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/cpu_lion.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/dc.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/dc.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/evoformer_attn.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/evoformer_attn.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/fp_quantizer.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/fp_quantizer.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/fused_adam.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/fused_adam.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/fused_lamb.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/fused_lamb.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/fused_lion.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/fused_lion.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/gds.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/gds.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/hpu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/hpu/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/inference_core_ops.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/inference_core_ops.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/inference_cutlass_builder.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/inference_cutlass_builder.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/mlu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/mlu/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/mps](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/mps/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/npu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/npu/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/pin_memory.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/pin_memory.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/pin_memory_load.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/pin_memory_load.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/quantizer.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/quantizer.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/ragged_ops.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/ragged_ops.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/ragged_utils.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/ragged_utils.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/random_ltd.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/random_ltd.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/sdaa](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/sdaa/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/spatial_inference.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/spatial_inference.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/stochastic_transformer.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/stochastic_transformer.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/supa](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/supa/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/transformer.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/transformer.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/transformer_inference.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/transformer_inference.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/utils.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/utils.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：op_builder/xpu](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/op_builder/xpu/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/adagrad](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adagrad/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/adam](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/adam/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/aio](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/aio/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/compile](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/compile/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/deepspeed4science](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/deepspeed4science/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/fp_quantizer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/fp_quantizer/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/gds](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/gds/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/lamb](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/lamb/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/lion](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/lion/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/pin_memory](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/pin_memory/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/quantizer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/quantizer/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/random_ltd](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/random_ltd/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/transformer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/transformer/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：ops/triton_ops](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/ops/triton_ops/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：profiling](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/profiling/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：profiling/flops_profiler](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/profiling/flops_profiler/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/activation_checkpointing](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/activation_checkpointing/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/checkpoint_engine](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/checkpoint_engine/README.md) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/comm](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/comm/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/compression](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/compression/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/data_pipeline](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/data_pipeline/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/domino](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/domino/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/fp16](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/fp16/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/model_checkpointing](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/model_checkpointing/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/pipe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/pipe/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/rollout](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/rollout/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/sequence_parallel](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/sequence_parallel/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/superoffload](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/superoffload/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/swap_tensor](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/swap_tensor/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/tensor_parallel](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/tensor_parallel/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/zenflow](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zenflow/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：runtime/zero](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/runtime/zero/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：sequence](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/sequence/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |
| [源码覆盖待细化：utils](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/utils/__init__.py) | 未验证 | 未验证 | 未验证 | 未验证 | Discovery coverage only; not a user workflow or acceptance claim. |

运行 `python tools/feature_inventory.py --update` 将新增入口登记为未验证，再运行 `python tools/support_matrix.py --update`。删除或缩小来源必须提供显式审核原因；保留既有证据。[字段说明](../support/README.md) · [测试](testing.md)。
