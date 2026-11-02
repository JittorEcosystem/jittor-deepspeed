# Feature and hardware support

[中文](support.md) · [Home](../README.en.md)

Admission: DeepSpeed 0.19.7 at `f5af15c2b4da10411e340850c00ba0cb5b14fd87`. Critical file hashes in `jittor_deepspeed/bootstrap.py` reject changed implementations.

| Scenario | Host contracts | CPU compute | CUDA | ROCm | Ascend |
|---|---|---|---|---|---|
| Version, source and pre-import checks | Passed | N/A | N/A | N/A | N/A |
| Lifecycle, alias ownership and rollback | Passed | Unverified | Unverified | Unverified | Unverified |
| Norm argument forwarding and upstream retention on unverified devices | Passed | Unverified | Unverified | Unverified | Unverified |
| Real-tensor norm, ZeRO training and recovery | N/A | Unverified | Unverified | Unverified | Unverified |
| DeepCompile and elastic launch | Explicit rejection | Unsupported | Unsupported | Unsupported | Unsupported |

The 30 host tests use controlled fake frameworks and DeepSpeed while executing real compat transaction mechanisms. They establish neither real-library nor compute-device support. The 21 real-tensor norm regressions are retained but excluded by default. Historical main-repository hardware reports remain tied to their original commits and do not promote this table.

Use the [scenario template](../support/case.template.json) to record exact versions, model, precision, hardware, native reference and pytest nodes. Promote only devices that actually passed; keep raw logs outside the repository.
