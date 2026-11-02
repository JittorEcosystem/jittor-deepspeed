# Validation records

[中文](validation.md) · [English](validation.en.md)

Generated with the support matrix from the same records. Each task has one stable heading. Select runnable representative configurations; there is no requirement to run every script. Unselected configurations remain unverified.

Selection, execution and acceptance rules: [testing](testing.en.md). Update instructions and required fields: [maintenance contract](../support/README.en.md#validation-template). Never edit generated statuses or add dated reports.

Recorded assertions are bounded evidence, never automatic L2 or full-model acceptance. Each hardware family requires its own workload placement and zero fallback.

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="deepspeed-checkpoint-ds-to-universal-py"></a>

## Universal checkpoint conversion

[Official task usage](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/universal-checkpointing.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="deepspeed-launcher-runner-py"></a>

## Training launch

[Official task usage](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/getting-started.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="zero-export"></a>

## ZeRO weight export

[Official task usage](https://github.com/deepspeedai/DeepSpeed/blob/f5af15c2b4da10411e340850c00ba0cb5b14fd87/docs/_tutorials/zero.md)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| CPU | No configuration recorded | Unverified | — | Unverified |
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="execution-results"></a>

## Execution results

Host contracts: 111 passed, 0 skipped. Controlled fixtures and tooling only; no numerical or device acceptance.

No runtime executions recorded for this repository baseline.

Reproduction and acceptance: [testing](testing.en.md). Source hashes and raw-log references: [maintenance record format](../support/README.en.md).
