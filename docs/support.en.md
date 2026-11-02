# Official tests and executable entries

[中文](support.md) · [English](support.en.md)

## Unit tests and current acceptance

Host: 104 passed; controlled fixtures/tooling only, no tensor or device execution. Official candidate evidence records: 0. No numerical, training or performance acceptance is claimed.

Run from an environment with the pinned compat mechanisms installed:

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
```

See [testing](testing.en.md) for host, runtime norm and official subset commands. Records are in [results.json](../support/results.json); fixture success does not grant hardware support.

## Acceptance criteria and status meanings

Unverified means matching evidence or the required validation depth is missing; it does not mean unsupported. Unsupported means a known restriction or explicit rejection. Not applicable requires a reason. Supported/partial means only the listed assertions and tested boundary passed (partial covers a subset); existing rows do not automatically establish L2 or L3.

| Level | Required evidence |
|---|---|
| Host | Tooling, fixtures and packaging only; no numerical/device acceptance. |
| L1 — executes | The real official API completes without errors for the declared case; this does not establish numerical agreement. |
| L2 — numerical agreement | Independent native PyTorch oracle, fixed library versions, identical checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every meaningful input/parameter gradient; distinguish None, zero, NaN and Inf semantics. Declare per-dtype atol/rtol before comparison; agreement is tolerance-based, not bitwise equality. For inference or non-differentiable inputs, justify why backward is not applicable. |
| L3 — trains | L2 plus multi-step loss, parameter and optimizer-state trajectories; verify checkpoint save/resume if claimed. A single forward/backward pass is insufficient. |
| L4 — performance | Validated correctness plus real workload dimensions, synchronized speed and peak memory against the independent baseline, using a declared measurement protocol and acceptance threshold. Mere execution or tiny-input timing is insufficient. |

### Representative configuration acceptance

Before running, choose a representative script and model/checkpoint that fit the current hardware; record the script entry, checkpoint, input shape, seed, dtype, device, tolerances and target acceptance level. Compare against independent native PyTorch with that same configuration. Acceptance covers the selected configuration: it does not require running every script or model in the task directory. A large DeepSpeed model that exceeds available memory does not block acceptance of another runnable representative configuration.

Unselected configurations and unavailable hardware remain unverified, not failed. Do not extrapolate to other models, checkpoints, dtypes or devices. A table cell marked partial describes the breadth of coverage, not a failure of the accepted representative configuration. Failures observed in the chosen configuration must still be reported and resolved; representative selection must not hide them.

All real-runtime levels require actual workload placement on the declared hardware and zero backend fallback. Compare CPU with CPU and each accelerator with an independent oracle on that same backend; CUDA, ROCm and Ascend are separate claims. A parent probe does not prove each test node or worker used that device. Current generic official-runner records alone cannot establish this placement or L2/L3/L4.


Rows below are original official tests and curated public training/checkpoint CLI entries backed by fixed official tutorials and verified statically from main guards and call signatures. The aggregate test row does not imply all parametrizations or hardware passed. Local assets, dependencies and distributed launch requirements follow the original source. No standalone example tree is included in this fixed snapshot; tutorials remain in the [upstream guide](upstream-guide.en.md).

Limitations: DeepCompile and elastic launch are explicitly rejected by this adapter. CLI source checks are not runtime acceptance. Training, numerical parity and performance remain unverified; ROCm and Ascend runners are unavailable.

## Support overview

The unit-test row aggregates all official test targets. Recorded node passes imply partial coverage only, even when every module has some passing nodes; they never establish complete parametrization or hardware coverage. Exact targets and evidence remain in the testing guide and machine records.

| Test / entry and original source | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | Invocation (arguments may be required) |
|---|---|---|---|---|---|
| [Unit tests](testing.en.md) | unverified | unverified | unverified | unverified | See testing guide |
| Universal checkpoint conversion<br>[ds_to_universal.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/checkpoint/ds_to_universal.py) · [Official usage](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/universal-checkpointing.md) | unverified | unverified | unverified | unverified | python -m deepspeed.checkpoint.ds_to_universal |
| Training launch<br>[runner.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/launcher/runner.py) · [Official usage](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/getting-started.md) | unverified | unverified | unverified | unverified | python -m deepspeed.launcher.runner |
| ZeRO weight export<br>[zero_to_fp32.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/utils/zero_to_fp32.py) · [zero_to_torch.py](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/deepspeed/utils/zero_to_torch.py) · [Official usage](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zero.md) | unverified | unverified | unverified | unverified | python -m deepspeed.utils.zero_to_fp32<br>python -m deepspeed.utils.zero_to_torch |

Run `python tools/feature_inventory.py --update` to add newly discovered entries as unverified, then `python tools/support_matrix.py --update`. Removal/narrowing needs an explicit review reason; existing evidence is preserved. [Record schema](../support/README.en.md) · [Testing](testing.en.md).
