# Feature and hardware support

[中文](support.md) · [English](support.en.md)

Rows are candidate capabilities discovered from pinned official tests/tutorials. Discovery and host contracts do not establish device support.

Official snapshots contain 377 test/support files, not 377 passing tests. Selected suites and execution boundaries: [testing](testing.en.md).

| Capability | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |
|---|---|---|---|---|
| [Accelerator](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/accelerator/test_mps_accelerator.py) | unverified | unverified | unverified | unverified |
| [Autotuning](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/autotuning/test_autotuning.py) | unverified | unverified | unverified | unverified |
| [Checkpoint](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/datastates-async-checkpointing.md) | unverified | unverified | unverified | unverified |
| [Comm](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/comms-logging.md) | unverified | unverified | unverified | unverified |
| [Compile](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/torch_compile/test_compile.py) | unverified | unverified | unverified | unverified |
| [Elasticity](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/elasticity/test_elastic.py) | unverified | unverified | unverified | unverified |
| [General](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/MoQ-tutorial.md) | unverified | unverified | unverified | unverified |
| [Hybrid Engine](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/hybrid_engine/test_he_all.py) | unverified | unverified | unverified | unverified |
| [Inference](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/inference-tutorial.md) | unverified | unverified | unverified | unverified |
| [Launcher](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/launcher/test_ds_arguments.py) | unverified | unverified | unverified | unverified |
| [Linear](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/linear/test_ctx.py) | unverified | unverified | unverified | unverified |
| [Module Inject](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/module_inject/test_fused_repartition.py) | unverified | unverified | unverified | unverified |
| [Moe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/v1/moe/test_autoep_autotp_bf16_folding_parity.py) | unverified | unverified | unverified | unverified |
| [Monitor](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/monitor/test_monitor.py) | unverified | unverified | unverified | unverified |
| [Offload](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/ulysses-offload.md) | unverified | unverified | unverified | unverified |
| [Ops](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/ops/accelerators/test_accelerator_backward.py) | unverified | unverified | unverified | unverified |
| [Optimizer](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/test_mup_optimizers.py) | unverified | unverified | unverified | unverified |
| [Pipe](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/pipe/test_pipe_module.py) | unverified | unverified | unverified | unverified |
| [Pipeline](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/pipeline.md) | unverified | unverified | unverified | unverified |
| [Precision](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/half_precision/onebit/test_onebit.py) | unverified | unverified | unverified | unverified |
| [Profiling](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/profiling/flops_profiler/test_flops_profiler.py) | unverified | unverified | unverified | unverified |
| [Runtime](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/runtime/pipe/test_pipe.py) | unverified | unverified | unverified | unverified |
| [Sequence](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/sequence/test_apply_rotary_pos_emb.py) | unverified | unverified | unverified | unverified |
| [Ulysses Alst](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/ulysses_alst/test_tiled_compute.py) | unverified | unverified | unverified | unverified |
| [Utils](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/utils/test_byte_cast.py) | unverified | unverified | unverified | unverified |
| [V1](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/tests/unit/v1/accelerator/test_accelerator.py) | unverified | unverified | unverified | unverified |
| [Zero](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/mixed_precision_zeropp.md) | unverified | unverified | unverified | unverified |

Host evidence: controlled package fixtures exercise version/source rejection, ownership, rollback and norm argument forwarding. Complete training, numerical parity and performance remain unverified in this repository.

DeepCompile and elastic launch explicitly fail in the current adapter. The table records acceptance, not whether an upstream feature exists.

Update `support/scope.json` and actual `support/results.json` evidence, then run `python tools/support_matrix.py --update`. See [support records](../support/README.en.md) for field meanings.
