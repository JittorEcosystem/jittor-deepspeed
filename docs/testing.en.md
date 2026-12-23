# Test layers and official tests

[中文](testing.md) · [English](testing.en.md)

Host tests use controlled framework fixtures for source/version guards, transactions and forwarding without JIT. The 21 numerical cases in `tests/test_runtime_norm.py` require a separate activated Jittor frontend.

The runner selects only `support/upstream-suites.json`: config selects `tests/unit/runtime/test_ds_config_model.py` and `tests/unit/runtime/zero/test_zero_config.py`; engine selects `tests/unit/runtime/test_ds_initialize.py`; zero selects `tests/unit/runtime/zero/test_zero_context.py`. Original conftest, marks and distributed launch behavior remain intact and require their dependencies/hardware. Distributed acceptance records placement for each worker.

```bash
python -m pip install -r requirements-host.txt
python -m pytest -q
python tools/upstream_inventory.py
# Activated Jittor environment, separate from host contracts:
python -m pytest -q --runtime tests/test_runtime_norm.py tests/test_runtime_zero.py
python -m pytest -q --runtime tests/test_runtime_engine.py
python tools/run_upstream_tests.py --backend jittor --device cpu --suite config --evidence "$STATE/config.json"
```

In a separate CPU process with the Jittor frontend active, `test_runtime_zero.py` checks gradients and checkpoint recovery using controlled partition descriptors.
With `.[upstream,test]` installed, `test_runtime_engine.py` shares one single-rank Gloo group across real DeepSpeed engines for ZeRO stages 0 through 3. Each stage runs two AdamW steps on a two-input linear layer and checks loss, input gradients, full parameter gradients, step counts and gathered weights. Multi-rank communication is outside this test.

The runner disables external pytest autoload/environment options and snapshot caches; empty collection or all skip/xfail fails. Evidence contains setup/call/teardown per node. Raw JSON must be external and cannot overwrite an existing file.

The runner stages unchanged official tests in an external temporary tree without the reference runtime sources. This prevents the official conftest path setup from shadowing the installed DeepSpeed package.

The support page aggregates official tests into one row. The full test-module inventory and individual device/evidence mappings remain in [scope.json](../support/scope.json); actual runtime records are in [results.json](../support/results.json).

## Acceptance criteria and status meanings

Unverified means matching evidence is missing or incomplete. Unsupported identifies a known restriction; blocked identifies a prerequisite preventing execution. Failure records a violated assertion. Not applicable requires a scenario-specific reason. Partial describes the measured coverage of selected configurations.

| Level | Required evidence |
|---|---|
| Host | Tooling, fixtures, metadata and packaging contracts. |
| L1 — executes | The official API completes successfully on the declared device. |
| L2 — numerical agreement | Independent native PyTorch with the same upstream version, checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare relevant outputs/logits/loss and all meaningful input and parameter gradients, including None/zero/NaN/Inf semantics. Declare dtype-specific atol/rtol. For inference or non-differentiable inputs, document why backward is not applicable. |
| L3 — trains | L2 plus multi-step loss, parameter and optimizer-state trajectories; verify checkpoint save/restore continuation where claimed. |
| L4 — performance | Required correctness depth plus realistic workload dimensions, synchronized warm measurements, peak memory, an independent baseline and declared acceptance thresholds. |

### Representative configuration acceptance

Before execution, select a runnable script and model/checkpoint for the available hardware. Record the script, checkpoint, input shape, seed, dtype, device, tolerances, target level and both candidate/reference commands. Compare the same configuration in an independent native PyTorch environment.

Acceptance covers the selected configuration. Other models, precisions, devices and scripts remain unverified. A model exceeding available memory can be left unselected while a smaller representative is validated. Partial coverage preserves the accepted representative result. Record and resolve failures observed in the selected configuration.

Every runtime level requires actual per-node and worker placement on the declared hardware and zero fallback. CPU, CUDA, ROCm and Ascend use independent reference runs on matching physical hardware. The generic runner records parent-process placement; device acceptance additionally requires per-node and worker evidence.

[Validation records](validation.en.md)

The support table shows NVIDIA / CUDA, AMD / ROCm and Ascend. CPU remains available for internal regressions and numerical comparisons, with existing CPU evidence retained in validation records; CPU acceptance is not a prerequisite for each example. Validate CUDA directly against independent native PyTorch on the same device, and follow the same rule for ROCm and Ascend. Forward outputs, relevant parameter and input gradients, tolerances, actual device placement and zero fallback remain required.

## ZeRO backward

Eager and DeepCompile engines share one backward entry. A full gradient is retained only for an owned stage-3 parameter with an empty released holder, valid shard and matching logical layout. Refusals leave the ordinary path in control. Direct Tensor.backward requires the same partition and gradient metadata and respects any enclosing engine's owner checks. Core versions with the combined scope keep the managed holder visible during checkpoint replay. The older public pin only implements the gradient layout scope.

In an isolated environment with the compatibility frontend activated, run `python -m pytest --runtime tests/test_runtime_norm.py tests/test_runtime_zero.py`. The second file uses real tensors and controlled partition descriptors to check gradient values and checkpoint hook behavior. Distributed training requires separate device receipts.

The support pages preserve the public baseline. The matrix generator checks both the immutable published identities and the pending adapter inventory. Review the inventory on source changes. New claims always use the current adapter.
