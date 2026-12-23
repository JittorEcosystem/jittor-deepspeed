# Validation records

Published results at `c26f65c3613d`. The current integration awaits device verification.

[中文](validation.md) · [English](validation.en.md)

Representative configurations and validation results by task and device. Ordered by recommended implementation priority; complete the tasks above first.

[Testing](testing.en.md) · [Maintenance contract](../support/README.en.md#validation-template)

<a id="unit-tests"></a>

## Unit tests

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 46 nodes; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — cuda config jittor 20261103](#execution-cuda-config-jittor-20261103)<br>[Jittor — cuda upstream engine nodes jittor 157643](#execution-cuda-upstream-engine-nodes-jittor-157643)<br>[Jittor — cuda upstream zero nodes jittor 157642](#execution-cuda-upstream-zero-nodes-jittor-157642) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

| Test scope | Selected nodes | Device record |
|---|---|---|
| tests/unit/runtime/test_ds_config_model.py | 15 | NVIDIA / CUDA |
| tests/unit/runtime/test_ds_initialize.py | 15 | NVIDIA / CUDA |
| tests/unit/runtime/zero/test_zero_config.py | 9 | NVIDIA / CUDA |
| tests/unit/runtime/zero/test_zero_context.py | 7 | NVIDIA / CUDA |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-tests:tests/unit/runtime/test_ds_config_model.py` / cuda | reason: 先验证 pinned DeepSpeed 0.19.7 的配置解析单测; target_level: Host; command: python tools/run_upstream_tests.py --backend jittor --device cuda --suite config --evidence &lt;output>; reference_command: python tools/run_upstream_tests.py --backend torch --device cuda --suite config --evidence &lt;output> | Partially verified; 仅配置解析断言与 CUDA 设备探针；未覆盖引擎、ZeRO 训练和全部官方单测。 |
| `official-tests:tests/unit/runtime/test_ds_initialize.py` / cuda | reason: Run the entire original file in both backends, then repeat exactly the common passing nodes.; target_level: L1; command: python tools/run_upstream_tests.py --backend jittor --device cuda --suite engine [--node ID ...] --evidence &lt;outside-checkout>/results.json; supply each requested_nodes entry from this evidence once.; reference_command: python tools/run_upstream_tests.py --backend torch --device cuda --suite engine --evidence &lt;outside-checkout>/reference.json | Partially verified; The CUDA probe and zero fallback counters cover the runner process; spawned upstream workers have no independent fallback instrumentation. Counts exclude skipped or xfailed calls.; The complete file collected 89 tests. PyTorch passed 77 and skipped 12. Jittor passed 21, failed 39 and skipped 29. 15 nodes passed on both. The 39 Jittor failures reported the native extension interface (37) or bounded Tensor.random_ (2). All 15 common nodes passed setup, call and teardown again in Jittor. |
| `official-tests:tests/unit/runtime/zero/test_zero_config.py` / cuda | reason: 先验证 pinned DeepSpeed 0.19.7 的配置解析单测; target_level: Host; command: python tools/run_upstream_tests.py --backend jittor --device cuda --suite config --evidence &lt;output>; reference_command: python tools/run_upstream_tests.py --backend torch --device cuda --suite config --evidence &lt;output> | Partially verified; 仅配置解析断言与 CUDA 设备探针；未覆盖引擎、ZeRO 训练和全部官方单测。 |
| `official-tests:tests/unit/runtime/zero/test_zero_context.py` / cuda | reason: Run the entire original file in both backends, then repeat exactly the common passing nodes.; target_level: L1; command: python tools/run_upstream_tests.py --backend jittor --device cuda --suite zero [--node ID ...] --evidence &lt;outside-checkout>/results.json; supply each requested_nodes entry from this evidence once.; reference_command: python tools/run_upstream_tests.py --backend torch --device cuda --suite zero --evidence &lt;outside-checkout>/reference.json | Partially verified; The CUDA probe and zero fallback counters cover the runner process; spawned upstream workers have no independent fallback instrumentation. Counts exclude skipped or xfailed calls. A separate development checkout with storage-version handling, external parameter lookup and released-shard gradient handling passed all 11 original tests (job 157849). The pinned selection remains seven tests.; The complete file collected 11 tests. PyTorch passed all 11. With dynamic NCCL initialization enabled, Jittor passed 7 and failed 4 (missing native extension interface, parameter version or leaf semantics). All 7 common nodes passed setup, call and teardown again in Jittor. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-hellodeepspeed"></a>

## Getting started with BERT training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/HelloDeepSpeed)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda hello cpu adam jittor 184994](#execution-cuda-hello-cpu-adam-jittor-184994) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend hello deepspeed jittor 12462](#execution-ascend-hello-deepspeed-jittor-12462) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/HelloDeepSpeed` | {"models": ["Deterministic validation TinyMLM: embedding 32x8 and linear projection 8x32."], "parameters": {"device": "one Ascend 910B3", "dtype": "BF16", "input": "Three deterministic two-sample token minibatches; five initial iterations, checkpoint save/load, then two resumed iterations.", "world_size": 1}} | Checkpoint load was exact at step 5, all three parameter tensors changed after resume, final parameters matched exactly, and maximum loss difference versus native torch_npu was 0.005859375.; BF16: forward atol=0.001, rtol=0.01; loss atol=0, rtol=0.01; gradients atol=0.004, rtol=0.01; parameter steps atol=0.0005, rtol=0.01; FP32 masters atol=0.0003, rtol=0.01; Adam states atol=0.0002, rtol=0.01. | Not rec / Not rec / Not rec | Single-rank BF16 training with a deterministic tiny MLM and seven total iterations. The full BERT model, external datasets and multi-rank training remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/HelloDeepSpeed` / cuda | reason: The pinned official BERT training script completed three BF16 ZeRO-1 CPU-offload iterations on one RTX 4090 with the local tiny tokenizer/model.; target_level: L1; command: Unmodified selected official script through tools/run_official_example.py, Slurm 184994.; reference_command: The same official script in the independent native PyTorch environment, Slurm 184994. | Verified; Single-rank BF16 training with a deterministic tiny MLM and seven total iterations. The full BERT model, external datasets and multi-rank training remain unverified.; One RTX 4090; BF16; ZeRO-1 optimizer CPU offload; three training iterations and checkpoint output; zero CUDA fallback. |
| `official-examples:training/HelloDeepSpeed` / ascend | target_level: L1; reason: Validate the official training loop and its checkpoint-resume path on the current downstream candidate with deterministic data and retained final parameters.; command: Slurm job 12462; run training/HelloDeepSpeed/train_bert_ds.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12462; run the same script and fixture under native torch_npu. | Verified; Single-rank BF16 training with a deterministic tiny MLM and seven total iterations. The full BERT model, external datasets and multi-rank training remain unverified.; The unmodified official HelloDeepSpeed training module was exercised through a deterministic model/data harness on one Ascend 910B3, including training, checkpoint save, exact load and resumed updates, with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-finetune-demo"></a>

## Language-model supervised fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/deepspeed_finetune_demo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned sft 158019](#execution-cuda-pinned-sft-158019) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend deepspeed finetune demo jittor 9033](#execution-ascend-deepspeed-finetune-demo-jittor-9033) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/deepspeed_finetune_demo` | {"models": ["Deterministically initialized 22,944-parameter tiny Llama fixture"], "parameters": {"dtype": "bfloat16", "input": "Two ranks, DP=2, ZeRO-0; global batch=2, sequence=32, two optimizer updates, checkpoint at step 2 and resume to step 3"}} | Independent native PyTorch-NPU used identical initial weights, records, precision and DeepSpeed configuration. All three losses matched exactly; model tensors matched within 6.104e-5, FP32 masters within 3.577e-6, first moments within 7.532e-5 and second moments within 2.413e-7.; loss atol=0.015625 rtol=0.01; 37 model tensors and 36 FP32 masters atol=0.0005 rtol=0.01; 36 Adam first moments atol=0.001 rtol=0.01, second moments atol=0.0001 rtol=0.01; optimizer step exact. | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic tiny BF16 two-rank data-parallel configuration at L1; external models/datasets, other precisions and ZeRO layouts remain separate cases. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/deepspeed_finetune_demo` / cuda | reason: Run the pinned unchanged supervised fine-tuning script on one RTX 4090 using a local tiny OPT and 40 Alpaca-format records; compare BF16 ZeRO-0 training and checkpoint continuation with native PyTorch on fixed identical samples.; target_level: L3; command: Original finetune_llama.py; Jittor Slurm 158019 then 158034, native PyTorch 158035 then 158037. Each restores its own step_2 checkpoint.; reference_command: python tools/run_official_example.py --backend torch --device cuda --script &lt;pinned-examples>/training/deepspeed_finetune_demo/finetune_llama.py --examples-root &lt;pinned-examples> --evidence &lt;server-state> --model_name &lt;tiny-opt-no-dropout> --dataset_name &lt;identical-alpaca-samples> --batch_size 1 --max_steps 2 --max_length 32 --save_final_checkpoint --deepspeed_config &lt;bf16-zero0-config>; resume with --resume_tag step_2 --max_steps 3 | Verified; Acceptance covers the selected deterministic tiny BF16 two-rank data-parallel configuration at L1; external models/datasets, other precisions and ZeRO layouts remain separate cases.; Published runtime and native PyTorch ran two BF16 ZeRO-0 updates, saved and independently reloaded step_2, then reached step_3. Loss differences never exceeded 0.0004 at displayed precision. At steps 2 and 3 all 37 model tensors, 36 FP32 masters, 36 Adam first and second moments and step counts met the declared tolerances. The maximum saved model difference was 0.000122071 at both checkpoints. Jittor CUDA fallback was zero. |
| `official-examples:training/deepspeed_finetune_demo` / ascend | reason: Pinned finetune_llama training entry with deterministic local tiny Llama and Alpaca-format records; two Ascend ranks, two updates, checkpoint save and resumed third update; target_level: L1; command: Slurm 9033: official training entry through deterministic evidence wrapper, Jittor strict fallback mode; reference_command: Slurm 9033: identical independent native PyTorch-NPU invocation | Verified; Acceptance covers the selected deterministic tiny BF16 two-rank data-parallel configuration at L1; external models/datasets, other precisions and ZeRO layouts remain separate cases.; The official fine-tuning entry completed two BF16 data-parallel updates, model and DeepSpeed optimizer checkpoint save, then resumed for step 3. Losses matched PyTorch exactly; 21 model tensors and 105 checkpoint tensors per step had matching keys/shapes; both Jittor workers recorded fallback 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-text-generation"></a>

## Text-generation inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/text-generation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned textgen jittor 157987](#execution-cuda-pinned-textgen-jittor-157987) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend text generation jittor 12460](#execution-ascend-text-generation-jittor-12460) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/text-generation` | {"models": ["Deterministic offline RAC tiny causal language model fixture."], "parameters": {"device": "one Ascend 910B3", "dtype": "FP32", "input": "Unmodified official DeepSpeed prompt, batch size 1, greedy generation of two new tokens.", "world_size": 1}} | Official decoded output matched exactly. All 1,024 retained FP32 logits matched exactly (maximum absolute difference 0), and the final-token argmax matched.; Generated text and token IDs exact; FP32 logits and all 32 model parameter/buffer tensors atol=1e-4, rtol=1e-4; backward not applicable to inference. | f5af15c / Not rec / Not rec | Single-rank FP32 greedy inference with one deterministic tiny model and the official prompt; larger checkpoints, sampling, tensor parallelism and performance remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/text-generation` / cuda | reason: Run the unchanged pinned text-generation script on one RTX 4090 with a local tiny GPT-2, then compare fixed-token logits, model tensors and generated tokens against native PyTorch.; target_level: L2; command: Original inference-test.py and fixed-input comparison, Slurm 157987 (Transformers 4.56.1).; reference_command: python tools/run_official_example.py --backend torch --device cuda --script &lt;pinned-examples>/inference/huggingface/text-generation/inference-test.py --examples-root &lt;pinned-examples> --evidence &lt;server-state> --model &lt;tiny-gpt2> --dtype float32 --max_tokens 64 --max_new_tokens 2 --greedy --batch_size 1 | Verified; Single-rank FP32 greedy inference with one deterministic tiny model and the official prompt; larger checkpoints, sampling, tensor parallelism and performance remain unverified.; Both official scripts returned identical generated text on CUDA. All 32 model tensors and generated token IDs matched exactly; the maximum FP32 logit difference was 5.96e-8. Lossless safetensors serialization of the same local GPT-2 weights was used. |
| `official-examples:inference/huggingface/text-generation` / ascend | target_level: L1; reason: Validate the official DeepSpeed inference-engine text-generation path and retain a full deterministic logits tensor for numerical comparison.; command: Slurm job 12460; run inference/huggingface/text-generation/inference-test.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12460; run the same script and fixture under native torch_npu. | Verified; Single-rank FP32 greedy inference with one deterministic tiny model and the official prompt; larger checkpoints, sampling, tensor parallelism and performance remain unverified.; Unmodified official text-generation script plus an independent retained-logit probe on one Ascend 910B3; native torch_npu and Jittor both executed on npu:0 with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step1-supervised-finetuning"></a>

## Chat supervised fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step1_supervised_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat step1 supervised finetuning jittor 176407](#execution-cuda-chat-step1-supervised-finetuning-jittor-176407) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend chat sft current 20261123](#execution-ascend-chat-sft-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step1_supervised_finetuning` | {"models": ["Local tiny OPT causal LM (2 layers, hidden 32, 2 heads; fixed 40-token embedding)"], "parameters": {"dtype": "bf16", "input": "64 local train and 16 local eval prompt/chosen/rejected records; phase-1 split yields 12 train and 4 eval samples; batch 1, max length 32, dropout 0, ZeRO-0."}} | Independent native PyTorch plus torch_npu used the same model, examples, seed, dtype and optimizer configuration.; All 37 saved model tensors finite with global max absolute error &lt;=0.02; final evaluation loss absolute difference &lt;=0.02; both runs lower evaluation loss after training. | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step1_supervised_finetuning` / cuda | reason: Run the unchanged pinned DeepSpeed-Chat SFT entry point with local tiny OPT assets and synthetic prompt/preference data on one RTX 4090.; target_level: L1; command: Slurm job 176407: tools/run_official_example.py --backend jittor --device cuda with the recorded official-script arguments.; reference_command: Slurm job 176407: the same unchanged official script and recorded inputs under independent native PyTorch CUDA. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; Both backends completed 12 training microbatches plus pre/post evaluation and model save. The Jittor run used CUDA with fallback count 0 before and after execution. This accepts the recorded representative configuration; larger models, other precisions and other ZeRO stages are separate scenarios. |
| `official-examples:applications/DeepSpeed-Chat/training/step1_supervised_finetuning` / ascend | reason: The pinned official SFT entry completed two BF16 optimizer steps in native torch_npu and Jittor; loss maximum absolute difference was 3.281e-4 and 40 saved state tensors differed by at most 8.916e-4.; target_level: L3; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, deterministic tiny chat OPT fixture, BF16, two optimizer steps; both runtimes completed and Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step2-dpo-finetuning"></a>

## Chat DPO preference optimization

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step2_dpo_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat step2 dpo finetuning jittor 177906](#execution-cuda-chat-step2-dpo-finetuning-jittor-177906) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend chat dpo current 20261123](#execution-ascend-chat-dpo-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_dpo_finetuning` | {"models": ["Local tiny OPT causal LM (2 layers, hidden 32, 2 heads; fixed 40-token embedding)"], "parameters": {"dtype": "bf16", "input": "64 repeated train and 16 repeated eval prompt/chosen/rejected records; phase-2 split yields 26 train and 6 eval samples; batch 1, max length 32, dropout 0, ZeRO-0."}} | Independent native PyTorch plus torch_npu used identical chosen/rejected records, weights, seed, dtype and optimizer configuration.; All 37 saved model tensors finite with global max absolute error &lt;=0.02; final evaluation loss absolute difference &lt;=0.02. | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_dpo_finetuning` / cuda | reason: Run the unchanged pinned DeepSpeed-Chat DPO entry point with local tiny OPT assets and synthetic prompt/preference data on one RTX 4090.; target_level: L1; command: Slurm job 177906: tools/run_official_example.py --backend jittor --device cuda with the recorded official-script arguments.; reference_command: Slurm job 177906: the same unchanged official script and recorded inputs under independent native PyTorch CUDA. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; Both backends completed 26 preference-training steps plus reward evaluation and model save. The Jittor run used CUDA with fallback count 0 before and after execution. This accepts the recorded representative configuration; larger models, other precisions and other ZeRO stages are separate scenarios. |
| `official-examples:applications/DeepSpeed-Chat/training/step2_dpo_finetuning` / ascend | reason: The pinned official DPO entry completed real BF16 updates in native torch_npu and Jittor; loss maximum absolute difference was 5.868e-3 and 40 state arrays differed by at most 5.398e-4.; target_level: L3; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, deterministic tiny preference fixture and tiny chat OPT model; both runtimes updated parameters by 4.883e-4 and Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step2-reward-model-finetuning"></a>

## Chat reward-model training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step2_reward_model_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat step2 reward model finetuning jittor 177907](#execution-cuda-chat-step2-reward-model-finetuning-jittor-177907) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend chat reward current 20261123](#execution-ascend-chat-reward-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_reward_model_finetuning` | {"models": ["Local tiny OPT reward model (2-layer backbone, hidden 32, 2 heads, fixed 40-token embedding; test-only deterministic value-head vector for numerical comparison)"], "parameters": {"dtype": "bf16", "input": "64 repeated train and 16 repeated eval prompt/chosen/rejected records; phase-2 split yields 26 train and 6 eval samples; batch 1, max length 32, dropout 0, ZeRO-0."}} | Independent native PyTorch plus torch_npu used identical pairwise records, weights, seed, dtype and optimizer configuration.; All 37 saved model tensors finite with global max absolute error &lt;=0.02; final chosen/rejected reward score absolute differences &lt;=0.02; final preference accuracy exactly equal. | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_reward_model_finetuning` / cuda | reason: Run the unchanged pinned DeepSpeed-Chat reward-model training entry point with local tiny OPT assets and synthetic prompt/preference data on one RTX 4090.; target_level: L1; command: Slurm job 177907: tools/run_official_example.py --backend jittor --device cuda with the recorded official-script arguments.; reference_command: Slurm job 177907: the same unchanged official script and recorded inputs under independent native PyTorch CUDA. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; Both backends completed 26 training steps plus pre/post evaluation and model save. The Jittor run used CUDA with fallback count 0 before and after execution. This accepts the recorded representative configuration; larger models, other precisions and other ZeRO stages are separate scenarios. |
| `official-examples:applications/DeepSpeed-Chat/training/step2_reward_model_finetuning` / ascend | reason: The pinned official reward-model entry completed real BF16 updates in native torch_npu and Jittor; losses matched exactly and 41 state arrays differed by at most 5.417e-4.; target_level: L3; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, deterministic tiny preference fixture and reward model; both runtimes updated parameters by 4.883e-4 and Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step3-rlhf-finetuning"></a>

## Chat RLHF training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step3_rlhf_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat step3 rlhf finetuning jittor 177909](#execution-cuda-chat-step3-rlhf-finetuning-jittor-177909) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend chat rlhf current 20261124](#execution-ascend-chat-rlhf-current-20261124) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step3_rlhf_finetuning` | {"models": ["Local tiny OPT actor (2-layer backbone, hidden 32, 2 heads, 40-token embedding) and prior verified tiny reward-model critic; test-only exact critic checkpoint alignment for numerical comparison"], "parameters": {"dtype": "bf16", "input": "64 repeated train and 16 repeated eval local prompt/chosen/rejected records; batch 1, generation_batches 1, PPO epochs 1, prompt 16, answer 8, actor/critic ZeRO-0, dropout 0, seed 1234."}} | Independent native PyTorch plus torch_npu used the same generated tokens, weights, reward, seed, dtype and optimizer configuration.; All 37 actor and 37 critic saved tensors finite; global max absolute error &lt;=0.02 for each; 26 paired batch reward-score absolute differences &lt;=0.02; both actor and critic must change from initial weights in both backends. | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step3_rlhf_finetuning` / cuda | reason: Run the unchanged pinned DeepSpeed-Chat RLHF/PPO entry point with local tiny OPT assets and synthetic prompt/preference data on one RTX 4090.; target_level: L1; command: Slurm job 177909: tools/run_official_example.py --backend jittor --device cuda with the recorded official-script arguments.; reference_command: Slurm job 177909: the same unchanged official script and recorded inputs under independent native PyTorch CUDA. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; Both backends completed generation, PPO actor/critic updates, reward reporting and actor/critic save. The Jittor run used CUDA with fallback count 0 before and after execution. This accepts the recorded representative configuration; larger models, other precisions and other ZeRO stages are separate scenarios. |
| `official-examples:applications/DeepSpeed-Chat/training/step3_rlhf_finetuning` / ascend | reason: The pinned official RLHF entry completed generation plus one PPO actor/critic update in native torch_npu and Jittor. Terminal reward matched within 1.46e-7, loss maximum absolute difference was 1.216e-5, and 81 state arrays differed by at most 4.883e-4.; target_level: L3; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, deterministic tiny actor/ref/critic/reward fixtures, BF16 and one PPO update; both actor and critic updated by 2.441e-4 and Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-offload-states"></a>

## Training-state offload

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/offload_states)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda offload states optim states jittor 185040](#execution-cuda-offload-states-optim-states-jittor-185040) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training offload states 11974](#execution-ascend-historical-training-offload-states-11974) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/offload_states` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in OFFLOAD_STATES_ALL_PASS, and the Jittor fallback delta was zero.; For every variant, each fixed-input loss before and after offload/reload must differ by no more than 1e-5; all original assertions and training iterations must pass; Jittor CUDA fallback must remain zero. | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/offload_states` / cuda | reason: The pinned official state-offload script completed all ten state, dtype and transfer-switch variants on one RTX 4090. Each variant preserved a fixed-input loss across offload and reload.; target_level: L1; command: Unmodified official offload_states.py across ten CUDA variants, Slurm 185040.; reference_command: The same official script and ten variants in independent native PyTorch, Slurm 185040. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; optimizer states, high-precision parameters, low-precision parameters and gradients, contiguous gradient buffer, FP16, FP32, pinned memory, non-blocking transfer, and pinned plus non-blocking transfer; two training iterations plus one warmup per variant; zero CUDA fallback. |
| `official-examples:training/offload_states` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11974; official task training/offload_states.; reference_command: Retained native torch_npu execution from Slurm job 11974; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11974, the final marker was OFFLOAD_STATES_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-tensor-parallel-basic-example"></a>

## Basic tensor-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/tensor_parallel/basic_example)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda autotp basic jittor 185082 r0](#execution-cuda-autotp-basic-jittor-185082-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training tensor parallel basic example 11990](#execution-ascend-historical-training-tensor-parallel-basic-example-11990) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/tensor_parallel/basic_example` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "2 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in TP_BASIC_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/tensor_parallel/basic_example` / cuda | reason: Both pinned basic AutoTP scripts completed on two CUDA ranks, including the memory-comparison script in configuration and traditional modes.; target_level: L1; command: Unmodified basic AutoTP and memory-comparison scripts on two CUDA ranks, Slurm 185082.; reference_command: The same three runs and arguments in independent native PyTorch, Slurm 185082. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Two RTX 4090 GPUs; local tiny OPT; FP32; TP=2, DP=1; the basic path uses ZeRO-0 and the memory comparison uses ZeRO-2 in config and traditional modes; two requested optimizer updates; zero CUDA fallback. |
| `official-examples:training/tensor_parallel/basic_example` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11990; official task training/tensor_parallel/basic_example.; reference_command: Retained native torch_npu execution from Slurm job 11990; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11990, the final marker was TP_BASIC_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-pipeline-parallelism"></a>

## Pipeline-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/pipeline_parallelism)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pipeline parallelism jittor 185107 r0](#execution-cuda-pipeline-parallelism-jittor-185107-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training pipeline parallelism 11966](#execution-ascend-historical-training-pipeline-parallelism-11966) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/pipeline_parallelism` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "2 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in PIPELINE_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/pipeline_parallelism` / cuda | reason: The pinned official CIFAR pipeline-parallel training script completed two steps on both stages of a two-GPU allocation.; target_level: L1; command: Unmodified official pipeline_parallelism/train.py with two stages and two steps, Slurm 185107.; reference_command: The same script, CIFAR fixture and distributed arguments in independent native PyTorch, Slurm 185107. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Two RTX 4090 GPUs; two pipeline stages and two data-parallel ranks; official AlexNet/CIFAR-10 path; two training steps; both Jittor ranks reported last_step=1, identical within-backend loss and zero CUDA fallback. |
| `official-examples:training/pipeline_parallelism` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11966; official task training/pipeline_parallelism.; reference_command: Retained native torch_npu execution from Slurm job 11966; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11966, the final marker was PIPELINE_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-cifar"></a>

## CIFAR image classification and MoE

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/cifar)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda cifar moe jittor 159490](#execution-cuda-cifar-moe-jittor-159490) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training cifar 11980](#execution-ascend-historical-training-cifar-11980) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/cifar` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"data": "CIFAR-10 Python archive SHA-256 6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce", "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "epochs": 1, "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "mode": "single GPU, ZeRO-0, ordinary or --moe --num-experts 2 --top-k 1 --ep-world-size 1", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in CIFAR_ALL_ARMS_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/cifar` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: training/cifar/cifar10_deepspeed.py --epochs 1 --dtype fp32 --stage 0 --deepspeed; repeat with --moe --num-experts 2 --top-k 1 --ep-world-size 1.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official script completed a full epoch and evaluation in both the ordinary classifier and two-expert top-1 MoE configurations. Jittor stayed on CUDA with zero fallback. |
| `official-examples:training/cifar` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11980; official task training/cifar.; reference_command: Retained native torch_npu execution from Slurm job 11980; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11980, the final marker was CIFAR_ALL_ARMS_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-zero-inference"></a>

## ZeRO offloaded inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/zero_inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda zero inference jittor 157384](#execution-cuda-zero-inference-jittor-157384) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend zero inference jittor 12461](#execution-ascend-zero-inference-jittor-12461) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/zero_inference` | {"models": ["Deterministic offline tiny OPT causal language model fixture."], "parameters": {"device": "one Ascend 910B3", "dtype": "FP32", "input": "Official Paris prompt, prompt length 4, two generated tokens; base, CPU offload and pinned CPU offload modes.", "world_size": 1}} | All three modes produced the same decoded output as native torch_npu: 'Paris is the capital city of Paris is the capital city of tok213'.; Not recorded | Not rec / Not rec / Not rec | Single-rank FP32 inference with a deterministic tiny OPT model. NVMe, quantization, KV-cache offload, large checkpoints and multi-rank execution remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/zero_inference` / cuda | reason: Verify the unchanged ZeRO-3 CPU parameter offload inference example with a local checkpoint on the package-pinned Jittor revision 0a23c241.; target_level: L2; command: Jittor worker of Slurm job 157384: weights.sbatch, --cpu-offload --local_rank 0 --batch-size 1 --loops 1 --prompt-len 8 --gen-len 3.; reference_command: Same pinned official script, observation probe, inputs and GPU using independent native PyTorch, job 157384. | Verified; Single-rank FP32 inference with a deterministic tiny OPT model. NVMe, quantization, KV-cache offload, large checkpoints and multi-rank execution remain unverified.; Both backends completed the original program; observed logits on CUDA and all 36 parameter partitions on CPU. Jittor fallback count stayed zero. Job 157374 also exercised the original small-vocabulary tokenizer. |
| `official-examples:inference/huggingface/zero_inference` / ascend | target_level: L1; reason: Cover the official ZeRO-3 inference path and both CPU parameter-offload switches on the current downstream candidate.; command: Slurm job 12461; run inference/huggingface/zero_inference/run_model.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12461; run the same script and fixture under native torch_npu. | Verified; Single-rank FP32 inference with a deterministic tiny OPT model. NVMe, quantization, KV-cache offload, large checkpoints and multi-rank execution remain unverified.; Unmodified official ZeRO-Inference script completed base, CPU offload and pinned CPU offload modes on one Ascend 910B3; every mode initialized the model on npu:0 and Jittor fallback remained zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat"></a>

## End-to-end Chat RLHF

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat sft jittor 185236](#execution-cuda-chat-sft-jittor-185236) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend chat end to end current 20261124](#execution-ascend-chat-end-to-end-current-20261124) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat` | {"models": ["Local tiny OPT language model", "Local tiny OPT reward model with vector head"], "parameters": {"dtype": "bf16", "input": "64 training and 16 evaluation conversations; batch 1; one epoch; maximum sequence length 32 (RLHF prompt 16 plus answer 8); ZeRO-0."}} | Independent native PyTorch plus torch_npu completed the same selected inference and four training workflows with identical fixtures and configurations.; Not recorded | Not rec / Not rec / Not rec | Acceptance aggregates the five selected deterministic single-NPU configurations already documented by their child tasks. Large production checkpoints, public-scale datasets and multi-NPU Chat training remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat` / cuda | reason: All four pinned DeepSpeed-Chat training entry points completed their official CUDA workflows: supervised fine-tuning, DPO, reward-model training and RLHF/PPO.; target_level: L1; command: Unmodified official SFT, DPO, reward-model and RLHF scripts with local offline OPT fixtures, one RTX 4090 each, Slurm 185236-185239.; reference_command: The identical four official scripts, data fixtures and training arguments in independent native PyTorch, Slurm 185236-185239. | Verified; Acceptance aggregates the five selected deterministic single-NPU configurations already documented by their child tasks. Large production checkpoints, public-scale datasets and multi-NPU Chat training remain separate selections.; One RTX 4090 per run; BF16; ZeRO-0; local 64-train/16-eval JSON data; one epoch each. SFT, DPO, reward-model training and RLHF/PPO all saved their final model artifacts with zero Jittor CUDA fallback. |
| `official-examples:applications/DeepSpeed-Chat` / ascend | reason: The complete selected DeepSpeed-Chat workflow is covered on Ascend: official chat inference, SFT, DPO, reward-model training and RLHF/PPO all completed under native torch_npu and Jittor. All five Jittor runs reported zero backend fallback and the training stages produced real updates.; target_level: L1; command: Five pinned official DeepSpeed-Chat entries under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same five entries, fixtures and configurations under independent native PyTorch plus torch_npu. | Verified; Acceptance aggregates the five selected deterministic single-NPU configurations already documented by their child tasks. Large production checkpoints, public-scale datasets and multi-NPU Chat training remain separate selections.; One Ascend 910B3 per retained run; deterministic local tiny OPT fixtures. Inference plus SFT, DPO, reward-model and RLHF/PPO paths completed; Jittor fallback remained 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-inference"></a>

## Chat inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat inference jittor 157365](#execution-cuda-chat-inference-jittor-157365) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend chat inference jittor 9125](#execution-ascend-chat-inference-jittor-9125) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/inference` | {"models": ["Deterministic local two-layer tiny OPT causal language model"], "parameters": {"dtype": "float16", "input": "Single prompt, batch of two prompts, and multi-turn hello/follow-up/clear/new-question; max_new_tokens=2"}} | Independent native PyTorch-NPU used identical weights, tokenized prompts and greedy decoding; tokens and parameters matched exactly and score logits matched within 1.481e-4.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected tiny OPT, float16, one-device L1 inference modes. Large downloaded chat models and longer stochastic decoding remain separate configurations. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/inference` / cuda | reason: Exercise multi-turn generation, clear and quit through the unchanged official chatbot with the package-pinned Jittor revision.; target_level: L2; command: Slurm job 157365, pinned.sbatch: Jittor official chatbot plus parity.py, fixed tiny OPT checkpoint; reference_command: Same inputs and official script plus parity.py using native CUDA PyTorch 2.11.0, job 157365. | Verified; Acceptance covers the selected tiny OPT, float16, one-device L1 inference modes. Large downloaded chat models and longer stochastic decoding remain separate configurations.; Both backends returned identical transcripts. Rounds 1, 2 and 1 show the conversation history was retained, then cleared. All model parameters and measured logits were on CUDA; Jittor fallback count stayed at zero. |
| `official-examples:applications/DeepSpeed-Chat/inference` / ascend | reason: Exercise single, batched and multi-turn clear/restart inference through the pinned official chatbot with a deterministic local model.; target_level: L1; command: Slurm 9125: unchanged chatbot.py on Jittor with strict fallback mode.; reference_command: Slurm 9125: identical native PyTorch-NPU invocations. | Verified; Acceptance covers the selected tiny OPT, float16, one-device L1 inference modes. Large downloaded chat models and longer stochastic decoding remain separate configurations.; Single, two-prompt batch and three-call multi-turn clear/restart modes passed; tokens and 36 parameters matched exactly, scores matched within 1.481e-4, fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-tensor-parallel-hf-integration"></a>

## Hugging Face tensor-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/tensor_parallel/hf_integration)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned hf autotp jittor 157979 r0](#execution-cuda-pinned-hf-autotp-jittor-157979-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend hf autotp jittor 8913](#execution-ascend-hf-autotp-jittor-8913) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/tensor_parallel/hf_integration` | {"models": ["Locally initialized tiny OPT fixture"], "parameters": {"dtype": "float32", "input": "Two ranks, TP=2, ZeRO-0; deterministic one-record dataset, batch=1, sequence&lt;=32, 2 optimizer updates"}} | Independent native PyTorch-NPU used the same checkpoint, data, seed, precision and optimizer configuration. Final loss differed by 2.38e-7; 74 saved checkpoint tensors were compared with maximum absolute error 9.313e-10.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected tiny OPT FP32 two-rank Hugging Face AutoTP configuration at L1; other models, precisions and TP layouts remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/tensor_parallel/hf_integration` / cuda | reason: Unchanged pinned Hugging Face Trainer and AutoTP script, locally generated tiny OPT safetensors checkpoint and one local Alpaca sample; TP=2, DP=1, ZeRO-0, FP32, two optimizer updates; target_level: L1; command: tp_hf: Slurm 157979, ranks 0 and 1; native PyTorch reference 157256.; reference_command: Same sbatch script with independent native PyTorch worker (job 157256, ranks 0 and 1) | Verified; Acceptance covers the selected tiny OPT FP32 two-rank Hugging Face AutoTP configuration at L1; other models, precisions and TP layouts remain unverified.; Both ranks of the unchanged Hugging Face AutoTP script completed two steps and saved the model. All 37 saved tensors matched the independent native PyTorch reference in names, shapes and dtypes; maximum absolute difference 9.984e-7. Both Jittor ranks recorded zero fallback. |
| `official-examples:training/tensor_parallel/hf_integration` / ascend | reason: Pinned Hugging Face AutoTP script with a local tiny OPT fixture; two Ascend ranks, TP=2, ZeRO-0, FP32 and two optimizer updates; target_level: L1; command: Slurm 8913: unchanged official script through a deterministic evidence wrapper, Jittor strict fallback mode; reference_command: Slurm 8913: identical independent native PyTorch-NPU invocation | Verified; Acceptance covers the selected tiny OPT FP32 two-rank Hugging Face AutoTP configuration at L1; other models, precisions and TP layouts remain unverified.; The official Hugging Face AutoTP script completed two updates on both ranks; final loss differed from PyTorch by 2.38e-7 and 74 checkpoint tensors matched with maximum absolute error 9.313e-10; both Jittor workers recorded fallback 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-expert-parallel"></a>

## MoE expert-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/expert_parallel)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda expert parallel jittor 179587 r0](#execution-cuda-expert-parallel-jittor-179587-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training expert parallel 11977](#execution-ascend-historical-training-expert-parallel-11977) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/expert_parallel` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "2 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in EXPERT_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/expert_parallel` / cuda | reason: Run the unchanged official expert-parallel trainer through its Mixtral AutoEP path with deterministic local model weights and rank-specific synthetic batches.; target_level: L2; command: Slurm job 179587: two CUDA ranks, official training/expert_parallel/train.py, Mixtral AutoEP, two optimizer steps.; reference_command: The same job 179587, inputs, official script and two ranks using native CUDA PyTorch 2.11.0. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official trainer was imported by pinned blob hash and executed on two RTX 4090 ranks for two optimizer steps. Both backends completed on both ranks; Jittor stayed on CUDA with zero fallback. |
| `official-examples:training/expert_parallel` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11977; official task training/expert_parallel.; reference_command: Retained native torch_npu execution from Slurm job 11977; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11977, the final marker was EXPERT_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bingbertglue"></a>

## BERT GLUE fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/BingBertGlue)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda sst2 jittor 159476](#execution-cuda-sst2-jittor-159476) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend bing glue current 20261123](#execution-ascend-bing-glue-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/BingBertGlue` | {"models": ["Official randomly initialized BERT-base classifier; BERT cased vocabulary"], "parameters": {"batch_size": 4, "dataset_revision": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c", "dev_sha256": "e9844b39bf1c9b9d1f0ce99a2d7bfd99041c51859e4a4cafe8a0f367c62b2b5d", "dtype": "FP32", "input": "16 SST-2 training sentences and 8 development sentences tokenized to sequence length 32", "max_sequence_length": 32, "split": "SST-2: 16 train and 8 development examples", "train_sha256": "5d7764b73e88842fa6df90c5ef5635795c768a10863a03bf03334959d605e48e", "zero_stage": 2}} | Independent native PyTorch plus torch_npu used the same vocabulary, train/dev rows, initialization, seed, dtype and learning-rate schedule.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/BingBertGlue` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: run_glue_classifier_bert_base.py --task_name sst-2 --do_train --do_eval --max_seq_length 32 --num_train_epochs 1 --train_batch_size 4 --eval_batch_size 4 --deepspeed; full per-run arguments and config in the records.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; The unchanged official script completed all four ZeRO-2 training updates and evaluated all eight SST-2 development examples on CUDA with zero Jittor fallback. |
| `official-examples:training/BingBertGlue` / ascend | reason: The pinned official BingBertGlue entry completed training and checkpoint output in both runtimes. Loss maximum absolute difference was 2.441e-4; parameter relative L2 difference was 1.560e-3 and optimizer relative L2 difference was 1.938e-5.; target_level: L3; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, local tiny BERT/GLUE fixture, identical schedule and selected steps; checkpoint output was non-empty and Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bingbertsquad"></a>

## BERT question-answering fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/BingBertSquad)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda squad jittor 159487](#execution-cuda-squad-jittor-159487) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training BingBertSquad 11964](#execution-ascend-historical-training-bingbertsquad-11964) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/BingBertSquad` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"dataset": "SQuAD v1.1", "device": "1 Ascend 910B3 device(s)", "distribution": "https://rajpurkar.github.io/SQuAD-explorer/", "dtype": "task-specific", "eval_questions": 8, "eval_sha256": "af323b5196f2e4464ce5f9c3503f18f61873f01232b4b8032bd1223857974e42", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "max_query_length": 32, "micro_batch": 4, "sequence_length": 128, "source_dev_sha256": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9", "source_train_sha256": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955", "stride": 32, "train_questions": 16, "train_sha256": "ca96c7f2cb7c4f0a977b210f7e970d73496efb17cec6111a57e7495fe987a721", "world_size": 1, "zero_stage": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in SQUAD_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/BingBertSquad` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: nvidia_run_squad_deepspeed.py --do_train --do_predict --num_train_epochs 1 --max_seq_length 128 --doc_stride 32 --train_batch_size 4 --predict_batch_size 4 --deepspeed; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official script completed five ZeRO-2 mini-batches and emitted finite ranked predictions for all eight evaluation question IDs on CUDA with zero Jittor fallback. |
| `official-examples:training/BingBertSquad` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11964; official task training/BingBertSquad.; reference_command: Retained native torch_npu execution from Slurm job 11964; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11964, the final marker was SQUAD_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bing-bert"></a>

## BERT pretraining

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/bing_bert)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Huawei IT21HMDC_Bin6 (1 NPU, cscg-hw01) | Verified | [Jittor — ascend bing bert jittor 9142](#execution-ascend-bing-bert-jittor-9142) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/bing_bert` | {"models": ["Official Bing BERT pretraining model: 2 layers, 2 heads, hidden size 16, vocabulary 64, 6754 parameters."], "parameters": {"batch_size": 2, "dtype": "float16", "input": "Four deterministic synthetic pretraining batches", "job": 185274, "loss_scale": 1.0, "optimizer_steps": 4, "sequence_length": 16, "tasks": ["masked-language-modeling", "next-sentence-prediction"], "zero_stage": 1}} | Native torch_npu on the same Ascend NPU used identical initialization and batches. Learning rates and four Adam updates matched; loss max difference was 3.1739e-3, final parameter max/relative-L2 differences 8.5640e-4/1.6969e-4 and optimizer-state differences 3.2153e-5/2.7280e-5.; Not recorded | Not rec / Not rec / Not rec | L1 uses a local tiny BERT and deterministic synthetic MLM/NSP batches rather than external corpora. The pinned official entry, model, train loop, ZeRO-1 update and checkpoint path execute unchanged; the harness only replaces optional download/reporting dependencies and the dataset provider. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/bing_bert` / cuda | reason: 迁入 BingBert 最终作业 185274；重新校验正式记录哈希、完整生命周期及零回退。; target_level: L1; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; L1 uses a local tiny BERT and deterministic synthetic MLM/NSP batches rather than external corpora. The pinned official entry, model, train loop, ZeRO-1 update and checkpoint path execute unchanged; the harness only replaces optional download/reporting dependencies and the dataset provider.; 单卡 RTX 4090；tiny BERT 配置和本地 tokenizer；官方训练入口完成。 |
| `official-examples:training/bing_bert` / ascend | reason: Validate official Bing BERT pretraining against native torch_npu with deterministic local data.; target_level: L1; command: python training/bing_bert/deepspeed_train.py --config-file tiny-bing-bert.json --max_seq_length 16 --max_steps 4 --deepspeed_config deepspeed.json; reference_command: DS_ACCELERATOR=npu python training/bing_bert/deepspeed_train.py --config-file tiny-bing-bert.json --max_seq_length 16 --max_steps 4 --deepspeed_config deepspeed.json | Verified; L1 uses a local tiny BERT and deterministic synthetic MLM/NSP batches rather than external corpora. The pinned official entry, model, train loop, ZeRO-1 update and checkpoint path execute unchanged; the harness only replaces optional download/reporting dependencies and the dataset provider. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-imagenet"></a>

## ImageNet image classification

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/imagenet)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda imagenet jittor 185164](#execution-cuda-imagenet-jittor-185164) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training imagenet 11992](#execution-ascend-historical-training-imagenet-11992) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/imagenet` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in IMAGENET_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/imagenet` / cuda | reason: The pinned official ImageNet training script completed one CUDA training epoch, validation and checkpoint save with the AlexNet path.; target_level: L1; command: Unmodified official training/imagenet/main.py on one RTX 4090, Slurm 185164.; reference_command: The same official script, fixture and arguments in independent native PyTorch, Slurm 185164. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; FP32 AlexNet; ZeRO-0; eight training and eight validation images across two classes; one epoch, checkpoint and best-model save; zero CUDA fallback. |
| `official-examples:training/imagenet` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11992; official task training/imagenet.; reference_command: Retained native torch_npu execution from Slurm job 11992; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11992, the final marker was IMAGENET_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-text2text-generation"></a>

## Text-to-text generation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/text2text-generation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda test t5 jittor 157426](#execution-cuda-test-t5-jittor-157426) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend text2text jittor 12449](#execution-ascend-text2text-jittor-12449) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/text2text-generation` | {"models": ["Deterministic offline fixture: text2text-tiny-t5; config SHA-256 ed7ca7645b7b5a999c16aa26bc3a9a169e0239d74d4e6c9213aea7152c502ed6."], "parameters": {"device": "one Ascend 910B3", "dtype": "FP32", "input": "Unmodified official example input, with deterministic offline model/data fixtures substituted only through the validation harness.", "world_size": 1}} | Generated output matched exactly. All 90 retained FP32 logits matched exactly (maximum absolute difference 0).; Not recorded | Not rec / Not rec / Not rec | Single-rank FP32 inference with the deterministic local tiny T5 fixture and the official prompt; larger checkpoints, other decoding settings and multi-rank inference remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/text2text-generation` / cuda | reason: Use the complete official pretrained weights, stock example and package-pinned Jittor, with per-step CUDA logits compared to independent PyTorch.; target_level: L2; command: CUDA Jittor, Slurm job 157426, official.sbatch text2text-generation/test-t5.py with the pinned model available offline; reference_command: Native PyTorch, same job 157426, script, weights and tokenizer. | Verified; Single-rank FP32 inference with the deterministic local tiny T5 fixture and the official prompt; larger checkpoints, other decoding settings and multi-rank inference remain unverified.; Official test-t5.py ran on one RTX 4090 under both backends. The measured generation logits were on CUDA and Jittor fallback was zero. |
| `official-examples:inference/huggingface/text2text-generation` / ascend | target_level: L1; reason: Validate the official generation path on the current downstream candidate with an offline deterministic tiny T5 fixture and retained logits.; command: Slurm job 12449; run inference/huggingface/text2text-generation/test-t5.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12449; run the same script and fixture under native torch_npu. | Verified; Single-rank FP32 inference with the deterministic local tiny T5 fixture and the official prompt; larger checkpoints, other decoding settings and multi-rank inference remain unverified.; Unmodified official T5 text-to-text script on one Ascend 910B3; native torch_npu and Jittor both executed the model on npu:0, with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-translation"></a>

## Translation inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/translation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned 456 test t5 base jittor 157844](#execution-cuda-pinned-456-test-t5-base-jittor-157844) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend translation jittor 12450](#execution-ascend-translation-jittor-12450) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/translation` | {"models": ["Deterministic offline fixture: text2text-tiny-t5; config SHA-256 ed7ca7645b7b5a999c16aa26bc3a9a169e0239d74d4e6c9213aea7152c502ed6."], "parameters": {"device": "one Ascend 910B3", "dtype": "FP32", "input": "Unmodified official example input, with deterministic offline model/data fixtures substituted only through the validation harness.", "world_size": 1}} | Translated output matched exactly. All 90 retained FP32 logits matched exactly (maximum absolute difference 0).; Not recorded | Not rec / Not rec / Not rec | Single-rank FP32 inference with the deterministic local tiny T5 fixture and the official sentence; larger checkpoints, beam search and multi-rank inference remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/translation` / cuda | target_level: L2; reason: Compare the package-pinned runtime and native PyTorch using full local checkpoints on Transformers 4.56.1.; command: CUDA jobs 157844; run test-t5-base.py with translation_en_to_fr.num_beams=1.; reference_command: Native PyTorch, same GPU allocation, Transformers version, local model, input and entry points. | Verified; Single-rank FP32 inference with the deterministic local tiny T5 fixture and the official sentence; larger checkpoints, beam search and multi-rank inference remain unverified.; Greedy generation on a single RTX 4090 is verified. Both PyTorch and Jittor reject the checkpoint default of four beams in the upstream DeepSpeed engine. Earlier Transformers 4.28 evidence remains recorded separately. |
| `official-examples:inference/huggingface/translation` / ascend | target_level: L1; reason: Validate the official translation path on the current downstream candidate with an offline deterministic tiny T5 fixture and retained logits.; command: Slurm job 12450; run inference/huggingface/translation/test-t5-base.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12450; run the same script and fixture under native torch_npu. | Verified; Single-rank FP32 inference with the deterministic local tiny T5 fixture and the official sentence; larger checkpoints, beam search and multi-rank inference remain unverified.; Unmodified official T5 translation script on one Ascend 910B3; native torch_npu and Jittor both executed the model on npu:0, with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-fill-mask"></a>

## Masked-token inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/fill-mask)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda fill mask bert jittor 178398](#execution-cuda-fill-mask-bert-jittor-178398) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend fill mask jittor 12451](#execution-ascend-fill-mask-jittor-12451) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/fill-mask` | {"models": ["Deterministic offline fixture: fill-mask-tiny-bert; config SHA-256 a9ad55f963db8399913987c7b19ce28787d3afd5c1ff17e421965cc2202a7a23."], "parameters": {"device": "one Ascend 910B3", "dtype": "FP32", "input": "Unmodified official example input, with deterministic offline model/data fixtures substituted only through the validation harness.", "world_size": 1}} | The complete top-five token IDs and filled sequences matched; maximum score difference was 3.3527612686157227e-08.; Not recorded | Not rec / Not rec / Not rec | Single-rank FP32 inference with one deterministic local BERT fixture and the official prompt; other model families, prompts and multi-rank inference remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/fill-mask` / cuda | target_level: L2; reason: Revalidate all three original fill-mask scripts on the current Jittor baseline after closing the position_ids dtype and torch_xla.amp import gaps.; command: CUDA jobs 178398 and 178414; run test-bert.py, test-roberta.py and test-electra.py unchanged with local pinned checkpoints, using the trusted safetensors conversion for the legacy ELECTRA checkpoint.; reference_command: Independent native PyTorch in the same jobs with identical Transformers version, checkpoints, input prompts and entry points. | Verified; Single-rank FP32 inference with one deterministic local BERT fixture and the official prompt; other model families, prompts and multi-rank inference remain unverified.; The unmodified BERT, RoBERTa and ELECTRA scripts completed on CUDA with zero Jittor fallback. All named parameters and buffers, including int64 position_ids, match native PyTorch exactly; logits and the complete top-five outputs satisfy the declared tolerances. |
| `official-examples:inference/huggingface/fill-mask` / ascend | target_level: L1; reason: Validate the official masked-token inference path on the current downstream candidate with an offline deterministic tiny BERT fixture.; command: Slurm job 12451; run inference/huggingface/fill-mask/test-bert.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12451; run the same script and fixture under native torch_npu. | Verified; Single-rank FP32 inference with one deterministic local BERT fixture and the official prompt; other model families, prompts and multi-rank inference remain unverified.; Unmodified official BERT fill-mask script on one Ascend 910B3; native torch_npu and Jittor both executed the model on npu:0, with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-automatic-speech-recognition"></a>

## Speech recognition inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/automatic-speech-recognition)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend asr jittor 12452](#execution-ascend-asr-jittor-12452) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/automatic-speech-recognition` | {"models": ["Deterministic offline fixture: asr-tiny-wav2vec2; config SHA-256 835822c0e3e3cdd41b96fc3bc453cc94c417857cc2818e9d20390924248e6faf."], "parameters": {"dataset": "LibriSpeech test-clean", "device": "one Ascend 910B3", "dtype": "FP32", "input": "Unmodified official example input, with deterministic offline model/data fixtures substituted only through the validation harness.", "shards": 4, "utterances": 2620, "world_size": 1}} | References and both decoded transcriptions matched exactly. Across 312 retained FP32 logits, maximum absolute difference was 0.000653143972158432 and mean absolute difference was 8.016555810359139e-05 (atol=1e-3, rtol=1e-3).; Not recorded | Not rec / Not rec / Not rec | Single-rank FP32 inference with a deterministic tiny Wav2Vec2 model and two local WAV files; public full-dataset accuracy, larger checkpoints and multi-rank inference remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/automatic-speech-recognition` / cuda | reason: 迁入 LibriSpeech 四分片最终作业 189171–189174；重新校验八份记录哈希、完整生命周期和2620条唯一音频。; target_level: L2; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; Single-rank FP32 inference with a deterministic tiny Wav2Vec2 model and two local WAV files; public full-dataset accuracy, larger checkpoints and multi-rank inference remain unverified.; 完整 LibriSpeech test-clean 2620条；四个分片各655条；真实 Wav2Vec2 checkpoint；零回退。 |
| `official-examples:inference/huggingface/automatic-speech-recognition` / ascend | target_level: L1; reason: Validate the official ASR pipeline on the current downstream candidate with offline model and audio fixtures while retaining transcriptions and logits.; command: Slurm job 12452; run inference/huggingface/automatic-speech-recognition/test-wav2vec2.py unchanged under Jittor with the current downstream candidate.; reference_command: Slurm job 12452; run the same script and fixture under native torch_npu. | Verified; Single-rank FP32 inference with a deterministic tiny Wav2Vec2 model and two local WAV files; public full-dataset accuracy, larger checkpoints and multi-rank inference remain unverified.; Unmodified official Wav2Vec2 speech-recognition script on one Ascend 910B3 using a deterministic two-utterance fixture; native torch_npu and Jittor both executed the model on npu:0, with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-stable-diffusion"></a>

## Stable Diffusion image generation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/stable-diffusion)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend stable diffusion current 20261123](#execution-ascend-stable-diffusion-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/stable-diffusion` | {"models": ["prompthero/openjourney at f4572661b028c732b2b97c8fbdc32fa5db3afe03"], "parameters": {"dtype": "FP16", "guidance_scale": 7.5, "input": "单卡 RTX 4090；FP16；OpenJourney checkpoint；官方提示词完成端到端推理。", "prompt": "A dog on a rocket", "seed": "0xABEDABE7", "steps": 50}} | Independent native PyTorch plus torch_npu used identical local weights, scheduler state, prompt, seed, dtype and inference steps.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/stable-diffusion` / cuda | reason: 迁入 Stable Diffusion 最终作业 184014；重新校验正式记录哈希、完整生命周期、CUDA 参数放置和零回退。; target_level: L1; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; 单卡 RTX 4090；FP16；OpenJourney checkpoint；官方提示词完成端到端推理。 |
| `official-examples:inference/huggingface/stable-diffusion` / ascend | reason: The pinned official Stable Diffusion inference entry completed baseline and DeepSpeed paths in native torch_npu and Jittor. Generated uint8 images differed by at most one level with mean absolute difference 0.0944.; target_level: L2; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, deterministic locally generated tiny diffusion pipeline and fixed prompt/seed; baseline and DeepSpeed outputs completed and Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-stable-diffusion"></a>

## Stable Diffusion distillation and LoRA

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/stable_diffusion)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda stable diffusion training jittor 185145](#execution-cuda-stable-diffusion-training-jittor-185145) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend stable diffusion training jittor 13056](#execution-ascend-stable-diffusion-training-jittor-13056) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/stable_diffusion` | {"models": ["Local offline tiny Stable Diffusion pipeline fixture"], "parameters": {"device": "1 Ascend 910B3 device", "dtype": "fp32", "input": "Default prompt 'a colored square'; resolution 32; batch 1; gradient accumulation 1; learning rate 5e-6; two training steps; seed 42.", "world_size": 1}} | Independent native torch_npu completed the identical official entry, DeepSpeed configuration, example order and random tensor inputs; two-step loss maximum absolute difference 1.38282776e-05, and all 208 saved UNet tensors had maximum absolute difference 1.59358606e-05.; Two-step loss and every saved UNet tensor must have maximum absolute difference &lt;= 1e-3; both runtimes must update parameters; Jittor fallback must remain zero. | Not rec / Not rec / Not rec | This is functional L1 coverage of a two-step offline tiny-resolution single-device run with controlled example order and random inputs. Full-resolution training, longer trajectories, multi-device execution and strict optimizer-state parity remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/stable_diffusion` / cuda | reason: The pinned official Stable Diffusion distillation/LoRA training script completed two CUDA optimizer steps and saved a reloadable pipeline from the local offline model fixture.; target_level: L1; command: Unmodified official train_sd_distil_lora.py on one RTX 4090, Slurm array 185145 task 1.; reference_command: The same official script, model and arguments in independent native PyTorch, Slurm array 185145 task 0 (job 185146). | Verified; This is functional L1 coverage of a two-step offline tiny-resolution single-device run with controlled example order and random inputs. Full-resolution training, longer trajectories, multi-device execution and strict optimizer-state parity remain unverified.; One RTX 4090; FP32; local Stable Diffusion fixture; resolution 32, batch 1, two optimizer steps and complete pipeline save; zero CUDA fallback. |
| `official-examples:training/stable_diffusion` / ascend | target_level: L1; reason: The pinned official Stable Diffusion training entry completed two DeepSpeed optimizer steps and saved a reloadable UNet.; command: Jittor execution from Slurm job 13056; official train_sd_distil_lora.py through Accelerate and DeepSpeed ZeRO-2.; reference_command: Native torch_npu execution from Slurm job 13056; identical model, data, seed and DeepSpeed configuration. | Verified; This is functional L1 coverage of a two-step offline tiny-resolution single-device run with controlled example order and random inputs. Full-resolution training, longer trajectories, multi-device execution and strict optimizer-state parity remain unverified.; One Ascend 910B3; FP32; local Stable Diffusion fixture; resolution 32, batch 1, two optimizer steps through DeepSpeed ZeRO-2; fixed example order and matched random inputs; native torch_npu/Jittor comparison; zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-visualchat-training"></a>

## VisualChat multimodal training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-VisualChat/training)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda visualchat training jittor 178246](#execution-cuda-visualchat-training-jittor-178246) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend visualchat training jittor 14321](#execution-ascend-visualchat-training-jittor-14321) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-VisualChat/training` | {"models": ["Offline tiny LLaMA causal language model and tiny CLIP vision encoder"], "parameters": {"device": "1 Ascend 910B3 device", "dtype": "fp32", "input": "Four 32x32 local image-text examples; batch 1; DeepSpeed ZeRO-2; four optimizer steps.", "world_size": 1}} | Independent native torch_npu used identical initial states, inputs and optimizer configuration; maximum loss absolute difference 1.97887421e-05, and all 49 final tensors matched exactly.; All losses finite with maximum absolute and relative difference &lt;=1e-3; saved states must match within 1e-3; both runtimes must update parameters; Jittor fallback must remain zero. | Not rec / Not rec / Not rec | Functional L1 coverage of a four-step offline tiny-model, single-device FP32 ZeRO-2 run; large pretrained models, longer training and multi-device execution remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-VisualChat/training` / cuda | reason: 用本地生成的微型 LLaMA、CLIP 和 11 条图文样本运行官方完整训练入口，并以独立原生 PyTorch 为功能参考。; target_level: L1; command: training/main.py，单卡、ZeRO-0、FP16、batch=1、1 epoch；精确参数见运行记录。; reference_command: 原生 PyTorch 运行相同官方脚本、模型、数据及配置（Slurm 177980）。 | Verified; Functional L1 coverage of a four-step offline tiny-model, single-device FP32 ZeRO-2 run; large pretrained models, longer training and multi-device execution remain separate selections.; 未修改的官方 VisualChat 训练脚本在一张 RTX 4090 上完成 11 条本地 MiniGPT4 样本的一轮 FP16 训练、训练前后评估及 checkpoint 保存；评估损失由 3.574395 降至 3.493304，Jittor CUDA 回退为 0。独立原生 PyTorch 同配置也完整通过。 |
| `official-examples:applications/DeepSpeed-VisualChat/training` / ascend | target_level: L1; reason: Validate the official multimodal training path, DeepSpeedEngine construction, optimizer updates and checkpoint output on Ascend.; command: Jittor execution from Slurm job 14321; official training/main.py with the pinned offline fixture.; reference_command: Native torch_npu execution from Slurm job 14321; identical fixture and configuration. | Verified; Functional L1 coverage of a four-step offline tiny-model, single-device FP32 ZeRO-2 run; large pretrained models, longer training and multi-device execution remain separate selections.; One Ascend 910B3; FP32; offline tiny LLaMA/CLIP and four local image-text examples; official VisualChat training entry; DeepSpeed ZeRO-2; four optimizer steps; native torch_npu/Jittor comparison; zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-visualchat-chat"></a>

## VisualChat multimodal chat

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-VisualChat/chat)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda visualchat chat jittor 178269](#execution-cuda-visualchat-chat-jittor-178269) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend visualchat chat jittor 14330](#execution-ascend-visualchat-chat-jittor-14330) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-VisualChat/chat` | {"models": ["Offline tiny LLaMA/CLIP VisualChat checkpoint produced by the paired training run"], "parameters": {"device": "1 Ascend 910B3 device", "dtype": "fp32", "input": "One local cat image and the prompt 'please describe the image'; eight generated tokens.", "world_size": 1}} | Independent native torch_npu loaded the same checkpoint and produced the exact same eight generated token IDs and decoded text.; Generated token IDs and decoded text must match exactly; Jittor fallback must remain zero. | Not rec / Not rec / Not rec | Functional L1 coverage of one deterministic single-turn tiny-model interaction; large models, long conversations and quality metrics remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-VisualChat/chat` / cuda | reason: 验证官方交互入口、checkpoint 加载、图像与文本输入、多模态生成及退出控制。; target_level: L1; command: chat/chat.py，输入一张 eval_single 猫图和 describe the image，generation_length_per_round=8。; reference_command: 原生 PyTorch 使用其独立训练 checkpoint 运行相同交互脚本和输入（Slurm 178274）。 | Verified; Functional L1 coverage of one deterministic single-turn tiny-model interaction; large models, long conversations and quality metrics remain separate selections.; 未修改的官方 chat.py 加载训练 checkpoint，接收一张真实图像和一轮文本问题，生成 8 token 回复并正常处理 quit；Jittor CUDA 回退为 0。独立原生 PyTorch 同交互流程也完整通过。 |
| `official-examples:applications/DeepSpeed-VisualChat/chat` / ascend | target_level: L1; reason: Validate checkpoint loading, image/text input, multimodal generation and interactive exit handling on Ascend.; command: Jittor execution from Slurm job 14330; official chat/chat.py and the trained tiny checkpoint.; reference_command: Native torch_npu execution from Slurm job 14330; identical checkpoint and interaction. | Verified; Functional L1 coverage of one deterministic single-turn tiny-model interaction; large models, long conversations and quality metrics remain separate selections.; One Ascend 910B3; official chat entry; one local image and one text question; eight-token response; identical native/Jittor tokens; zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-visualchat-eval"></a>

## VisualChat multimodal evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-VisualChat/eval)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda visualchat eval jittor 178259](#execution-cuda-visualchat-eval-jittor-178259) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend visualchat eval jittor 14332](#execution-ascend-visualchat-eval-jittor-14332) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-VisualChat/eval` | {"models": ["Offline tiny LLaMA/CLIP VisualChat checkpoint produced by the paired training run"], "parameters": {"device": "1 Ascend 910B3 device", "dtype": "fp32", "input": "All nine local eval_single image/question samples; 256 generated steps per sample.", "world_size": 1}} | Independent native torch_npu completed the same nine prompts. Along the same teacher-forced token path, all 89856 logits had maximum absolute difference 0.000305175781; the sole argmax difference was an exact native tie versus a 0.0001220703125 Jittor margin.; All full-vocabulary teacher-forced logits must have maximum absolute difference &lt;=5e-4; any argmax mismatch must be confined to a &lt;=5e-4 near-tie; all nine samples must complete; Jittor fallback must remain zero. | Not rec / Not rec / Not rec | Functional L1 coverage of the complete nine-sample offline tiny-model eval set. One unforced sequence diverges after a BF16-scale near-tie, so semantic quality and exact long-horizon tokens for large models remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-VisualChat/eval` / cuda | reason: 验证官方批量评估入口、checkpoint 加载、图像预处理、多模态生成和 CSV 输出。; target_level: L1; command: eval/batch_generation.py --eval_data eval_single，使用本地微型模型及训练 checkpoint。; reference_command: 原生 PyTorch 使用其独立训练 checkpoint 运行同一官方 eval_single 流程（Slurm 178273）。 | Verified; Functional L1 coverage of the complete nine-sample offline tiny-model eval set. One unforced sequence diverges after a BF16-scale near-tie, so semantic quality and exact long-horizon tokens for large models remain separate selections.; 未修改的官方 batch_generation.py 加载训练 checkpoint，完整处理 eval_single 的 9 组真实图像问题并写出 10 行 results.csv；Jittor CUDA 回退为 0。独立原生 PyTorch 同流程也完整通过。 |
| `official-examples:applications/DeepSpeed-VisualChat/eval` / ascend | target_level: L1; reason: Validate checkpoint loading, image preprocessing, batch generation and full-step numerical parity on Ascend.; command: Jittor execution from Slurm jobs 14331/14332; official eval/batch_generation.py with the trained tiny checkpoint.; reference_command: Native torch_npu execution from Slurm jobs 14331/14332; identical checkpoint, images and questions. | Verified; Functional L1 coverage of the complete nine-sample offline tiny-model eval set. One unforced sequence diverges after a BF16-scale near-tie, so semantic quality and exact long-horizon tokens for large models remain separate selections.; One Ascend 910B3; official batch evaluation entry; nine local image/question samples; 256 steps each; unforced outputs exact for 8/9 samples; full-vocabulary teacher-forced comparison for all samples; zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-opsd"></a>

## On-policy self-distillation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/opsd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda training opsd jittor 185014](#execution-cuda-training-opsd-jittor-185014) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training opsd 11919](#execution-ascend-historical-training-opsd-11919) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/opsd` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in OPSD_AUTOTP_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/opsd` / cuda | reason: The pinned official OPSD training entry point and its 37 bundled tests completed on an RTX 4090 using the local tiny configuration.; target_level: L1; command: Unmodified official training/opsd/main.py with opsd-tiny.json, Slurm 185014.; reference_command: The same official script, tests and configuration in independent native PyTorch, Slurm 185013. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; BF16; two OPSD training steps covering rollout, teacher and student phases; 37 bundled tests passed; zero CUDA fallback. |
| `official-examples:training/opsd` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11919; official task training/opsd.; reference_command: Retained native torch_npu execution from Slurm job 11919; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11919, the final marker was OPSD_AUTOTP_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-data-efficiency-gpt-finetuning"></a>

## Data-efficient GPT fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/data_efficiency/gpt_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda wiki gpt jittor 159488](#execution-cuda-wiki-gpt-jittor-159488) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training data efficiency gpt finetuning 10231](#execution-ascend-historical-training-data-efficiency-gpt-finetuning-10231) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/data_efficiency/gpt_finetuning` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"batch_size": 2, "corpus": "WikiText-2; nonoverlapping selections from train", "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "evaluation_passages": 4, "evaluation_sha256": "806f3f925c08576c681ad3d20a08756bfa6edd76abed00c59c7b622b0452b2e6", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "model_sha256": "eba7618e5285e4c798ef03e089dd7116c78d178351271f585f48bad3845f43b5", "seed": 928, "sequence_length": 32, "steps": 4, "train_passages": 16, "train_sha256": "7191ad3c82bd127683731c5226a469d60cc95b87bf51c60ab379ff6f05aefae8", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in GPT_FINETUNING_ALL_ARMS_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/data_efficiency/gpt_finetuning` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: run_clm_no_trainer.py --max_train_steps 4 --block_size 32 --per_device_train_batch_size 2 --learning_rate 0.0001 --deepspeed; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official script completed four updates, evaluation and model saving on CUDA. All 33 saved tensors were finite and shape-compatible; Jittor fallback remained zero. |
| `official-examples:training/data_efficiency/gpt_finetuning` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 10231; official task training/data_efficiency/gpt_finetuning.; reference_command: Retained native torch_npu execution from Slurm job 10231; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 10231, the final marker was GPT_FINETUNING_ALL_ARMS_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-data-efficiency-vit-finetuning"></a>

## Data-efficient ViT fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/data_efficiency/vit_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend vit random ltd jittor 9076](#execution-ascend-vit-random-ltd-jittor-9076) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/data_efficiency/vit_finetuning` | {"models": ["Deterministically initialized local tiny ViT with two transformer blocks"], "parameters": {"batch_size": 2, "dtype": "float32", "epochs": 1, "input": "Eight deterministic 3x16x16 training images and four validation images; DP=2, batch=2 per device, four optimizer steps, RandomLTD sequence 17 reduced to 12 tokens", "random_ltd": true, "train_samples": 40, "validation_samples": 20}} | Independent native PyTorch-NPU used identical parameters, samples, optimizer, scheduler, DeepSpeed configuration and tensor-only RandomLTD semantics. Four losses and learning rates matched exactly; all 19 model tensors and 76 DeepSpeed checkpoint tensors matched with maximum absolute errors 7.451e-9 and 3.632e-8.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic tiny-ViT, float32, dual-rank RandomLTD configuration at L1. Full CIFAR/ImageNet datasets, pretrained timm weights, other precisions and longer schedules remain separate configurations. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/data_efficiency/vit_finetuning` / cuda | reason: 迁入 ViT Random-LTD 最终摘要；重新校验摘要哈希、官方运行、完整数值对照和零回退。; target_level: L3; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; Acceptance covers the selected deterministic tiny-ViT, float32, dual-rank RandomLTD configuration at L1. Full CIFAR/ImageNet datasets, pretrained timm weights, other precisions and longer schedules remain separate configurations.; RTX 4090；ViT-B/16；ImageNette 40/20样本；20个训练 batch；参数、梯度和轨迹全部通过。 |
| `official-examples:training/data_efficiency/vit_finetuning` / ascend | reason: Exercise the pinned official CIFAR ViT entry with real RandomLTD token dropping on two Ascend workers and no external model or dataset download.; target_level: L1; command: Slurm 9076: unchanged main_cifar.py with deterministic tiny-ViT/image fixture, RandomLTD and four Jittor optimizer steps in strict fallback mode.; reference_command: Slurm 9076: identical independent native PyTorch-NPU invocation on the same two Ascend 910B3 devices. | Verified; Acceptance covers the selected deterministic tiny-ViT, float32, dual-rank RandomLTD configuration at L1. Full CIFAR/ImageNet datasets, pretrained timm weights, other precisions and longer schedules remain separate configurations.; The unchanged official main_cifar.py entry completed four dual-rank updates with two RandomLTD-wrapped transformer blocks; losses, learning rates and token-drop state matched native PyTorch-NPU exactly, checkpoints matched within 3.632e-8, and both Jittor workers recorded fallback 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-data-efficiency-variable-batch-size-and-lr"></a>

## Variable batch-size and learning-rate training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/data_efficiency/variable_batch_size_and_lr)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda dynamic batch jittor 159513](#execution-cuda-dynamic-batch-jittor-159513) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training data efficiency variable batch size and lr 11965](#execution-ascend-historical-training-data-efficiency-variable-batch-size-and-lr-11965) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/data_efficiency/variable_batch_size_and_lr` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"batches_per_epoch": 13, "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "epochs": 2, "filtered": 499, "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "pipeline_stages": 0, "samples": 1000, "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in VARIABLE_BATCH_ALL_ARMS_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/data_efficiency/variable_batch_size_and_lr` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: variable_batch_size_and_lr_example.py --pipeline-num-stages 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official script completed two epochs and 26 CUDA updates, returning the expected four-element CUDA float32 tensor with zero Jittor fallback. |
| `official-examples:training/data_efficiency/variable_batch_size_and_lr` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11965; official task training/data_efficiency/variable_batch_size_and_lr.; reference_command: Retained native torch_npu execution from Slurm job 11965; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11965, the final marker was VARIABLE_BATCH_ALL_ARMS_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bf16-master-weight"></a>

## BF16 master-weight training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/bf16_master_weight)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda bf16 master jittor tp2 185129 r0](#execution-cuda-bf16-master-jittor-tp2-185129-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training bf16 master weight 11967](#execution-ascend-historical-training-bf16-master-weight-11967) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/bf16_master_weight` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in BF16_MASTER_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/bf16_master_weight` / cuda | reason: The pinned official BF16 master-weight script completed on both ranks of one two-GPU RTX 4090 allocation with the BF16 full configuration.; target_level: L1; command: Unmodified official train.py with configs/bf16_full.json on two CUDA ranks, Slurm 185129.; reference_command: The same official script and configuration in independent native PyTorch on two CUDA ranks, Slurm 185129. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Two RTX 4090 GPUs; BF16 parameters, optimizer states and gradients; two training steps on both ranks; all processes exited 0 with zero CUDA fallback. |
| `official-examples:training/bf16_master_weight` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11967; official task training/bf16_master_weight.; reference_command: Retained native torch_npu execution from Slurm job 11967; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11967, the final marker was BF16_MASTER_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-autotp-equivalence"></a>

## Automatic tensor-parallel training comparison

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/autotp_equivalence)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned tp equiv 158016 r0](#execution-cuda-pinned-tp-equiv-158016-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training autotp equivalence 10704](#execution-ascend-historical-training-autotp-equivalence-10704) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/autotp_equivalence` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "2 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in AUTOTP_JITTOR_COMPARE_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/autotp_equivalence` / cuda | reason: Unchanged pinned AutoTP equivalence script; locally generated tiny OPT safetensors checkpoint; FP32, ZeRO-0, seed 42, two training steps; compare TP=1 with TP=2; target_level: L1; command: Original train.py using TP=1 in Slurm 158038 and TP=2 in Slurm 158016; official compare_loss.py on both frameworks.; reference_command: Same two sbatch scripts with independent native PyTorch (jobs 157202 and 157216) | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; On the published pin, the official two-step FP32 TP=1 and TP=2 scripts and compare_loss.py passed. The first Jittor loss matched exactly, and the maximum TP=1 versus TP=2 absolute difference was 2.38e-7 (relative 6.78e-8). The original PyTorch reference curves matched exactly. All three Jittor processes reported CUDA with zero fallback. This measures equivalence within each framework; cross-framework gradients were not measured. |
| `official-examples:training/autotp_equivalence` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 10704; official task training/autotp_equivalence.; reference_command: Retained native torch_npu execution from Slurm job 10704; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 10704, the final marker was AUTOTP_JITTOR_COMPARE_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-tensor-parallel-custom-patterns"></a>

## Custom tensor-parallel patterns

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/tensor_parallel/custom_patterns)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda autotp custom patterns jittor 185075 r0](#execution-cuda-autotp-custom-patterns-jittor-185075-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training tensor parallel custom patterns 11991](#execution-ascend-historical-training-tensor-parallel-custom-patterns-11991) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/tensor_parallel/custom_patterns` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "2 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in TP_CUSTOM_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/tensor_parallel/custom_patterns` / cuda | reason: The pinned custom-pattern AutoTP training script completed on both ranks of a two-GPU allocation using TP=2, DP=1 and ZeRO-2.; target_level: L1; command: Unmodified official autotp_custom_patterns.py on two CUDA ranks, Slurm 185075.; reference_command: The same official script and arguments in independent native PyTorch on two CUDA ranks, Slurm 185075. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Two RTX 4090 GPUs; local tiny GPT-NeoX; FP32; TP=2, DP=1, ZeRO-2; batch 1, sequence length 16 and two requested optimizer updates; both ranks exited successfully with zero CUDA fallback. |
| `official-examples:training/tensor_parallel/custom_patterns` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11991; official task training/tensor_parallel/custom_patterns.; reference_command: Retained native torch_npu execution from Slurm job 11991; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11991, the final marker was TP_CUSTOM_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-superoffload"></a>

## SuperOffload model fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-SuperOffload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda superoffload jittor 185001](#execution-cuda-superoffload-jittor-185001) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Unsupported | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/DeepSpeed-SuperOffload` | {"models": ["Local tiny OPT causal language model"], "parameters": {"dtype": "fp32", "input": "Local Alpaca fixture; batch 2; maximum sequence length 64; four training steps."}} | Not recorded; Not recorded | Not rec / Not rec / Not rec | This run covers the selected tiny-model single-GPU configuration; full-size models, longer training and multi-GPU variants remain outside this claim. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/DeepSpeed-SuperOffload` / cuda | reason: The pinned official SuperOffload fine-tuning script completed four ZeRO-3 offload training steps on one RTX 4090 with a local tiny OPT model.; target_level: L1; command: Unmodified selected official script through tools/run_official_example.py, Slurm 185001.; reference_command: The same official script in the independent native PyTorch environment, Slurm 184288. | Verified; This run covers the selected tiny-model single-GPU configuration; full-size models, longer training and multi-GPU variants remain outside this claim.; One RTX 4090; ZeRO-3 SuperOffload; four training steps; local tiny OPT checkpoint and local Alpaca fixture; zero CUDA fallback. |
| `official-examples:training/DeepSpeed-SuperOffload` / ascend | reason: The pinned official SuperOffload script was executed on a real Ascend NPU with a local tiny Llama fixture to determine whether the feature can initialize.; target_level: L1; command: Official finetune_zero3.py with ZeRO-3 super_offload=true, generated Alpaca samples and a local tiny Llama model; Slurm 14343.; reference_command: The same official script and configuration in the independent native PyTorch/torch_npu environment; Slurm 14343. | Unsupported; This run covers the selected tiny-model single-GPU configuration; full-size models, longer training and multi-GPU variants remain outside this claim.; A real Ascend NPU was reached with zero fallback, but pinned DeepSpeed rejects the configuration in superoffload_stage3.py: SuperOffload only supports NVIDIA CUDA GPUs and found accelerator npu. Native log SHA-256 604cc1d60050e725a5f4c713cf9a28686619121ded04ee6ea28e6f364ccb3ecf. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-zenflow-finetuning"></a>

## ZenFlow model fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-ZenFlow/finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda zenflow finetuning jittor 185088](#execution-cuda-zenflow-finetuning-jittor-185088) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend zenflow finetuning jittor 12373](#execution-ascend-zenflow-finetuning-jittor-12373) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/finetuning` | {"models": ["Local tiny OPT causal language model (vocabulary 65,536)", "Local tiny Llama causal language model"], "parameters": {"dtype": "fp32 on CUDA; bf16 on Ascend", "input": "Local 64-example instruction fixture; batch 8; one epoch; eight optimizer steps. The Ascend pair used identical records, model weights, seed and optimizer configuration."}} | Independent native PyTorch DeepSpeed 0.19.7 completed the same official script and eight-step configuration on CUDA. On Ascend, native PyTorch plus torch_npu completed the identical tiny-Llama run: loss maximum absolute difference was 0.001253366470336914, final-parameter maximum absolute difference was 0.000244140625, initial parameters matched exactly and both runtimes updated parameters by 0.1162109375 at maximum.; Not recorded | Not rec / Not rec / Not rec | This is functional L1 coverage of selected tiny-model single-accelerator configurations. Larger models, longer training and multi-accelerator ZenFlow configurations remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/finetuning` / cuda | reason: The pinned official ZenFlow fine-tuning script completed one epoch and eight optimizer steps on one RTX 4090 with a local tiny OPT model.; target_level: L1; command: Unmodified official finetune_llama.py with zf_config.json on CUDA, Slurm array 185088 task 1.; reference_command: The same script, data and arguments in independent native PyTorch, Slurm array 185088 task 0. | Verified; This is functional L1 coverage of selected tiny-model single-accelerator configurations. Larger models, longer training and multi-accelerator ZenFlow configurations remain unverified.; One RTX 4090; local tiny OPT with vocabulary 65,536; official ZenFlow configuration; batch 8; one epoch and eight optimizer steps; training completed with zero CUDA fallback. |
| `official-examples:training/DeepSpeed-ZenFlow/finetuning` / ascend | reason: The pinned official ZenFlow fine-tuning script completed one epoch and eight optimizer steps on one Ascend 910B3 with a local tiny Llama model; two additional independent asynchronous runs reproduced the same result.; target_level: L1; command: Unmodified official finetune_llama.py with zf_config.json on Ascend, Slurm job 12373.; reference_command: The same script, model, synthetic data, seed and arguments in independent native PyTorch plus torch_npu, Slurm job 12359. | Verified; This is functional L1 coverage of selected tiny-model single-accelerator configurations. Larger models, longer training and multi-accelerator ZenFlow configurations remain unverified.; One Ascend 910B3; local tiny Llama; BF16 ZeRO stage 2 with CPU optimizer offload; ZenFlow top-k ratio 0.1, update interval 4 and overlap enabled; batch 8; one epoch and eight optimizer steps; training completed with zero backend fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-domino"></a>

## Domino overlapped training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-Domino)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda domino jittor 198793](#execution-cuda-domino-jittor-198793) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/DeepSpeed-Domino` | {"models": ["官方 Domino GPT 入口的紧凑两层配置"], "parameters": {"attention_heads": 4, "dtype": "float32", "global_batch_size": 4, "hidden_size": 64, "input": "确定性生成的 GPT token 数据；每个 rank 两个 micro-batch，共执行两次参数更新。", "layers": 2, "micro_batch_size": 2, "seed": 1234, "sequence_length": 16, "tensor_model_parallel_size": 2, "train_iterations": 2}} | 原生 PyTorch 与 Jittor 的两个 rank 均退出 0；PyTorch 两步 loss 为 10.851、10.682，Jittor 为 10.823、10.660；Jittor 严格 fallback 计数保持 0。; Not recorded | Not rec / Not rec / Not rec | 验收覆盖所列紧凑 GPT 配置；官方 6.7B/13B 规模、混合精度和多机配置未纳入本次选择。 |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/DeepSpeed-Domino` / cuda | reason: 在同一台双卡 RTX 4090 节点上，以官方 Domino 入口和锁定的 Megatron 子模块运行独立 PyTorch/Jittor 对照。; target_level: L1; command: Slurm job 198793：双进程、张量并行 2、两步 GPT 训练，Jittor 启用严格 CUDA fallback 校验。; reference_command: 同一作业先以原生 PyTorch、相同脚本、数据、模型配置、seed 和双卡拓扑运行。 | Verified; 验收覆盖所列紧凑 GPT 配置；官方 6.7B/13B 规模、混合精度和多机配置未纳入本次选择。; 单机双 RTX 4090；2 层、hidden 64、4 attention heads、sequence length 16、micro batch 2、global batch 4、两步训练。 |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-mii-non-persistent"></a>

## MII non-persistent inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/mii/non-persistent)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Blocked | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/mii/non-persistent` | {"models": ["本地 tiny Llama checkpoint"], "parameters": {"dtype": "按原始运行记录", "generated_tokens": 4, "input": "单卡 RTX 4090；本地 tiny Llama；非持久管线完成两批生成。", "mode": "non-persistent"}} | Not recorded; Not recorded | Not rec / Not rec / Not rec | Not recorded |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/mii/non-persistent` / cuda | reason: 迁入 MII non-persistent 最终作业 189101；重新校验日志哈希、生成结果和零回退。; target_level: L1; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; 单卡 RTX 4090；本地 tiny Llama；非持久管线完成两批生成。 |
| `official-examples:inference/mii/non-persistent` / ascend | reason: The pinned task imports DeepSpeed-MII, so its mandatory runtime dependencies and device implementation were checked on the Ascend aarch64 server.; target_level: L1; command: Install deepspeed-mii 0.3.3 without replacing the framework, inspect its mandatory dependencies, and resolve deepspeed-kernels on the Ascend aarch64 package index.; reference_command: Inspect the same pinned MII source paths used by the official task, including ragged_batching.py and the legacy model providers. | Blocked; Blocked before model execution: deepspeed-mii requires deepspeed-kernels, but no aarch64 distribution is available on the configured index. The installed MII source also hard-codes torch.cuda synchronization and cuda device placement. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-mii-persistent"></a>

## MII persistent inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/mii/persistent)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Blocked | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/mii/persistent` | {"models": ["本地 tiny Llama checkpoint"], "parameters": {"dtype": "按原始运行记录", "generated_tokens": 4, "input": "单卡 RTX 4090；本地 tiny Llama；持久服务启动、请求和 terminate 流程完成。", "mode": "persistent"}} | Not recorded; Not recorded | Not rec / Not rec / Not rec | Not recorded |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/mii/persistent` / cuda | reason: 迁入 MII persistent 最终作业 189123；重新校验日志哈希、多进程零回退和服务终止。; target_level: L1; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; 单卡 RTX 4090；本地 tiny Llama；持久服务启动、请求和 terminate 流程完成。 |
| `official-examples:inference/mii/persistent` / ascend | reason: The pinned task imports DeepSpeed-MII, so its mandatory runtime dependencies and device implementation were checked on the Ascend aarch64 server.; target_level: L1; command: Install deepspeed-mii 0.3.3 without replacing the framework, inspect its mandatory dependencies, and resolve deepspeed-kernels on the Ascend aarch64 package index.; reference_command: Inspect the same pinned MII source paths used by the official task, including ragged_batching.py and the legacy model providers. | Blocked; Blocked before model execution: deepspeed-mii requires deepspeed-kernels, but no aarch64 distribution is available on the configured index. The installed MII source also hard-codes torch.cuda synchronization and cuda device placement. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-sglang"></a>

## SGLang offloaded inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/sglang)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda sglang cpu offload jittor 198600](#execution-cuda-sglang-cpu-offload-jittor-198600) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Blocked | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/sglang` | {"models": ["本地 tiny Llama checkpoint（两层、hidden size 32、四个 attention heads、context length 128）"], "parameters": {"dtype": "float16", "input": "单卡 CUDA；ZeRO-3 CPU 参数卸载；随机数据集；1 个请求；输入 8 token；贪心生成 4 token；mem-fraction-static=0.05。"}} | L1 验收：SGLang 离线推理 API 在 CUDA worker 上完成真实生成，结果文件记录 successful_requests=1、total_input_tokens=8、total_output_tokens=4；推理任务无 backward。; Not recorded | Not rec / Not rec / Not rec | 覆盖单卡 FP16、tiny Llama 和 ZeRO-3 CPU 参数卸载。当前节点缺少 libaio，无法运行 NVMe AIO；缺少 cuFile 且 /tmp 不是 GDS 文件系统，无法运行 NVMe GDS。大模型、多卡、CUDA Graph、其他 attention backend 与 L2 数值对照保持未验证。 |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/sglang` / cuda | reason: 在可用 RTX 4090 上选择官方 SGLang 任务的 ZeRO-3 CPU 参数卸载配置，以本地 tiny Llama checkpoint 完成真实离线生成。; target_level: L1; command: Slurm job 198600：单卡 CUDA，1 条随机提示，输入 8 token、生成 4 token，禁用 CUDA Graph 与 overlap schedule，使用 torch_native attention。; reference_command: L1 可执行验收不要求独立数值参考；同一 tiny Llama 的原生 PyTorch CUDA 基线已在 job 197425 完成。 | Verified; 覆盖单卡 FP16、tiny Llama 和 ZeRO-3 CPU 参数卸载。当前节点缺少 libaio，无法运行 NVMe AIO；缺少 cuFile 且 /tmp 不是 GDS 文件系统，无法运行 NVMe GDS。大模型、多卡、CUDA Graph、其他 attention backend 与 L2 数值对照保持未验证。; 真实 SGLang worker 完成模型加载、ZeRO-3 CPU 参数卸载、KV Cache 分配和一次贪心生成；1 个请求成功，输入 8 token、输出 4 token。父进程及 worker 的 Jittor fallback 计数均保持 0，worker 确认为 CUDA 后端。 |
| `official-examples:inference/sglang` / ascend | reason: Rechecked both the current upstream Ascend kernel project and the exact SGLang fork required by the pinned DeepSpeed example instead of relying only on the configured package index.; target_level: L1; command: Inspect the pinned DeepSpeedExamples README and scripts, resolve the required tjruwase/sglang zero-inference branch, and compare its device support with the current sgl-project/sgl-kernel-npu Ascend release/build requirements.; reference_command: Run the official run_llama3_1B.sh representative commands only after the DeepSpeed zero-inference integration and Ascend SGLang runtime exist in the same SGLang source line. | Blocked; 覆盖单卡 FP16、tiny Llama 和 ZeRO-3 CPU 参数卸载。当前节点缺少 libaio，无法运行 NVMe AIO；缺少 cuFile 且 /tmp 不是 GDS 文件系统，无法运行 NVMe GDS。大模型、多卡、CUDA Graph、其他 attention backend 与 L2 数值对照保持未验证。; Blocked before server/model execution. The configured aarch64 package index has no sgl-kernel-npu distribution, although an upstream Ascend kernel repository and source-build path now exist. The pinned DeepSpeed example explicitly requires tjruwase/sglang@zero-inference; its resolved commit 9be6074db1b1ec7e238cf864d763bbb7fa9c4dae (2025-04-08) has no Ascend platform integration. Current prebuilt Ascend kernel assets also target Python 3.12/CANN 9.1 or newer, while this validation runtime is CANN 9.0. Completing the task therefore requires porting DeepSpeed zero-inference integration into a current NPU-capable SGLang line (or porting NPU support into the required fork), not merely installing a missing wheel. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-deepnvme-model-checkpoint"></a>

## DeepNVMe model checkpoints

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/deepnvme/model_checkpoint)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda gpt2 roundtrip jittor 157785](#execution-cuda-gpt2-roundtrip-jittor-157785) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical deepnvme model checkpoint 12238](#execution-ascend-historical-deepnvme-model-checkpoint-12238) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:deepnvme/model_checkpoint` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "seed": 42, "serialization": "regular GPU torch.save with the ZIP format", "transformers": "4.56.1", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in MODEL_CHECKPOINT_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:deepnvme/model_checkpoint` / cuda | target_level: L2; reason: Verify CUDA serialization and reload of a complete causal LM against native PyTorch on the identical published weights and input.; command: torch_save_load_model.py --model gpt2-large --gpu --zipfile --regular_torch_save --folder &lt;scratch>; Transformers 4.56.1, one RTX 4090, job 157785.; reference_command: Native CUDA PyTorch with identical options and Transformers 4.56.1, job 157784. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Official torch_save_load_model.py, ordinary ZIP checkpoint save and reload on one RTX 4090, package-pinned Jittor, zero CPU fallback. |
| `official-examples:deepnvme/model_checkpoint` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 12238; official task deepnvme/model_checkpoint.; reference_command: Retained native torch_npu execution from Slurm job 12238; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 12238, the final marker was MODEL_CHECKPOINT_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-deepnvme-file-access"></a>

## DeepNVMe tensor file access

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/deepnvme/file_access)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda file access load jittor 178465](#execution-cuda-file-access-load-jittor-178465) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical deepnvme file access 11953](#execution-ascend-historical-deepnvme-file-access-11953) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:deepnvme/file_access` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in FILE_ACCESS_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:deepnvme/file_access` / cuda | reason: Exercise both ordinary Python DeepNVMe file paths on a real CUDA GPU and verify the transferred bytes, including Tensor.numpy(force=True) used by the writer.; target_level: L1; command: Slurm 178465, py_load_gpu_tensor.py --input_file &lt;deterministic 1 MiB fixture> --loop 3; py_store_gpu_tensor.py --nvme_folder &lt;job-local> --mb_size 1 --loop 3.; reference_command: Native PyTorch, the same unchanged scripts, fixture, sizes and iteration counts on the same RTX 4090 in job 178465. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official Python CUDA reader and writer each completed three 1 MiB iterations. Jittor matched native PyTorch byte-for-byte for every read and write with zero CPU fallback. |
| `official-examples:deepnvme/file_access` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11953; official task deepnvme/file_access.; reference_command: Retained native torch_npu execution from Slurm job 11953; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11953, the final marker was FILE_ACCESS_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-autotuning"></a>

## Training autotuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/autotuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda training autotuning jittor 180408](#execution-cuda-training-autotuning-jittor-180408) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Huawei IT21HMDC_Bin6 (1 NPU, cscg-hw01) | Verified | [Jittor — ascend autotuning jittor 8837](#execution-ascend-autotuning-jittor-8837) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/autotuning` | {"models": ["Deterministic offline 212-parameter MLP fixture replacing only the unavailable external Hugging Face BERT/MNLI dependency; official test_tune.sh and ds_config_tune.json remained byte-identical."], "parameters": {"dtype": "float32", "input": "One Ascend NPU, ZeRO-0, six autotuner candidates plus profile and final optimal run; deterministic eight-step trajectories for full candidates."}} | Native torch_npu and Jittor both completed the profile, six experiments and final optimal run, and selected z0_gas1_tmbspg1024. Four complete eight-step loss trajectories matched exactly; the maximum final parameter-sum absolute difference was 2.9802e-8.; Not recorded | Not rec / Not rec / Not rec | L1 acceptance covers the pinned BERT-base tune entrypoint with the selected deterministic tiny offline FP32 ZeRO-0 workload on one Ascend NPU. The other seven model-specific shell entries, larger downloaded checkpoints/datasets, multi-NPU autotuning, mixed precision and other ZeRO stages remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/autotuning` / cuda | reason: Exercise the full DeepSpeed autotuner control flow offline on a real CUDA GPU, including profiling, candidate scheduling, metric collection, best-configuration emission and the post-tuning run, with an independent native PyTorch reference.; target_level: L1; command: Slurm 180408 on one RTX 4090: unchanged training/autotuning/hf/bert-base/test_tune.sh tune and ds_config_tune.json, with the unavailable Hugging Face model/data endpoint replaced by a deterministic 212-parameter FP32 MLP fixture that preserves the official autotuning arguments and metric protocol.; reference_command: Slurm 180364, native PyTorch running the same unchanged official scripts, deterministic fixture, seed, candidate space and CUDA hardware class. | Verified; L1 acceptance covers the pinned BERT-base tune entrypoint with the selected deterministic tiny offline FP32 ZeRO-0 workload on one Ascend NPU. The other seven model-specific shell entries, larger downloaded checkpoints/datasets, multi-NPU autotuning, mixed precision and other ZeRO stages remain unverified.; The unchanged official test_tune.sh and ds_config_tune.json completed model profiling, six tuning experiments, optimal-configuration selection and the final optimal run on CUDA. Jittor and independent native PyTorch selected the same micro-batch size 1024; all comparable deterministic loss values matched exactly, parameter sums differed by at most 1.20e-7, and every Jittor worker reported zero fallback. |
| `official-examples:training/autotuning` / ascend | reason: Validate the unchanged pinned BERT-base autotuning entrypoint with a deterministic tiny offline training workload on one physical Ascend NPU.; target_level: L1; command: bash training/autotuning/hf/bert-base/test_tune.sh tune; Slurm 8837; strict post-run audit 8876.; reference_command: Native torch_npu on the same Ascend NPU, pinned official entrypoint/config and identical deterministic workload; Slurm 8789. | Verified; L1 acceptance covers the pinned BERT-base tune entrypoint with the selected deterministic tiny offline FP32 ZeRO-0 workload on one Ascend NPU. The other seven model-specific shell entries, larger downloaded checkpoints/datasets, multi-NPU autotuning, mixed precision and other ZeRO stages remain unverified.; The unchanged official tune lifecycle completed its model profile, all six experiments, best-configuration selection and final optimal run. Seven experiment workers plus the final worker reported npu:0 with zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-zenflow-benchmark"></a>

## ZenFlow training benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-ZenFlow/benchmark)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda zenflow benchmark arm1 jittor 161610](#execution-cuda-zenflow-benchmark-arm1-jittor-161610) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend zenflow benchmark current 20261123](#execution-ascend-zenflow-benchmark-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/benchmark` | {"models": ["Original synthetic two-layer MLP, width 128"], "parameters": {"dtype": "bfloat16", "input": "48 synthetic BF16 feature vectors of width 128 with integer labels in [0, 128), micro-batch size 1", "iteration": 12, "pin_memory_and_overlap": [[0, 0], [1, 1]], "topk_ratio": 0.1, "update_interval": 4}} | Independent native PyTorch plus torch_npu used identical model state, input, seed, dtype and ZenFlow configuration.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/benchmark` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: zf_benchmark.py --hidden_dim 128 --nlayers 2 --iteration 12 --pin_memory_opts {0,1} --overlap_steps {0,1} --topk_ratios 0.1 --update_intervals 4; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; The unchanged official benchmark completed all 48 training steps in both selected configurations: ordinary optimizer execution and pinned-memory overlapped optimizer execution. Jittor remained on CUDA with zero fallback in both runs. |
| `official-examples:training/DeepSpeed-ZenFlow/benchmark` / ascend | reason: The pinned official ZenFlow benchmark selected case completed in native torch_npu and Jittor. Initial parameters, losses and final parameters matched exactly, and parameters changed by at least 4.001e-6.; target_level: L3; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, selected tiny-model benchmark configuration with a real optimizer update; Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-deepnvme-ds-io"></a>

## DeepNVMe storage-bandwidth benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/deepnvme/ds_io)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda deepnvme ds io jittor 179682](#execution-cuda-deepnvme-ds-io-jittor-179682) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend ds io current 20261123](#execution-ascend-ds-io-current-20261123) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:deepnvme/ds_io` | {"models": ["No model. Stock DeepNVMe asynchronous I/O benchmark frontend."], "parameters": {"dtype": "uint8 byte buffers", "input": "16 MiB per configuration with --validate; read and write; CPU and CUDA buffers; overlap and sequential requests; batched and single submission; io_parallel 1 and 8; block size 1 and 2 MiB; queue depth 8 and 128."}} | Independent native PyTorch plus torch_npu ran the same official write/read commands and AIO engine configuration.; Not recorded | Not rec / Not rec / Not rec | Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:deepnvme/ds_io` / cuda | reason: Exercise every non-GDS ds_io switch combination used by the official sweep scripts on a real CUDA GPU, with independent native PyTorch reference runs and byte validation.; target_level: L1; command: Slurm arrays 179650 and 179660: ds_io --io_size 16M --validate across 128 unique read/write, buffer, request, submit, parallelism, block-size and queue-depth configurations; formal record job 179682 used GPU read, sequential single-submit, io_parallel=4, block=2M and queue_depth=128.; reference_command: Native PyTorch in Slurm array 179650, the same 128 unique configurations, files, sizes and RTX 4090 class nodes. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; The unchanged DeepNVMe ds_io frontend completed a bounded 128-configuration CUDA matrix covering read/write, CPU/GPU buffers, overlap/sequential requests, batched/single submission, io_parallel 1/8, 1/2 MiB blocks and queue depths 8/128. Native PyTorch and Jittor each passed 128/128 configurations with byte validation; the formal Jittor run reported zero CPU fallback. |
| `official-examples:deepnvme/ds_io` / ascend | reason: The pinned official DeepNVMe ds_io frontend completed validated 1 MiB AIO device write and read in native torch_npu and Jittor using the same aio_handle configuration.; target_level: L1; command: Pinned official task entry under Jittor on Slurm-allocated Ascend 910B3.; reference_command: The same selected task, fixture and configuration under independent native PyTorch plus torch_npu. | Verified; Acceptance covers the selected deterministic single-NPU configuration. Other models, scales, precisions and multi-NPU configurations remain separate selections.; One Ascend 910B3, one 1 MiB file, 256 KiB blocks, queue depth four, one loop, accelerator buffer and validation enabled; Jittor fallback stayed 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-evaluation-inference-human-eval"></a>

## HumanEval code-generation evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/evaluation/inference/human_eval)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Blocked | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:evaluation/inference/human_eval` | {"models": ["本地 tiny Llama checkpoint，context length 1024"], "parameters": {"dtype": "按原始运行记录", "input": "完整 HumanEval 164题；基础管线与 MII 管线均完成评测并得到相同 pass@1。", "metric": "pass@1", "problems": 164}} | Not recorded; Not recorded | Not rec / Not rec / Not rec | Not recorded |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:evaluation/inference/human_eval` / cuda | reason: 迁入 HumanEval 最终作业 189140；重新校验日志及两份164题结果文件的哈希和数量。; target_level: L2; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; 完整 HumanEval 164题；基础管线与 MII 管线均完成评测并得到相同 pass@1。 |
| `official-examples:evaluation/inference/human_eval` / ascend | reason: The pinned task imports DeepSpeed-MII, so its mandatory runtime dependencies and device implementation were checked on the Ascend aarch64 server.; target_level: L1; command: Install deepspeed-mii 0.3.3 without replacing the framework, inspect its mandatory dependencies, and resolve deepspeed-kernels on the Ascend aarch64 package index.; reference_command: Inspect the same pinned MII source paths used by the official task, including ragged_batching.py and the legacy model providers. | Blocked; Blocked before model execution: deepspeed-mii requires deepspeed-kernels, but no aarch64 distribution is available on the configured index. The installed MII source also hard-codes torch.cuda synchronization and cuda device placement. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-compression-reasoning-aware-compression"></a>

## Reasoning-aware model compression

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/compression/reasoning_aware_compression)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda rac jittor 185144](#execution-cuda-rac-jittor-185144) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical compression reasoning aware compression 11962](#execution-ascend-historical-compression-reasoning-aware-compression-11962) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:compression/reasoning_aware_compression` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in RAC_ALL_PASS, and the Jittor fallback delta was zero.; Every selected layer must realise 50% unstructured sparsity within the official layer-size rounding, every 2:4 group must contain exactly two zeros, mask hashes must match PyTorch, and maximum absolute logit error must not exceed 1e-6. | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:compression/reasoning_aware_compression` / cuda | reason: The pinned RAC implementation completed SparseGPT, Wanda and magnitude pruning on a tiny Qwen2 model on one RTX 4090, including 2:4 structured sparsity and post-pruning CUDA inference.; target_level: L1; command: Pinned RAC pruning modules through the CUDA correctness harness, Slurm 185144.; reference_command: The same model, inputs and pruning methods in independent native PyTorch, Slurm 185144. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; FP32; tiny two-block Qwen2; SparseGPT and Wanda calibrated pruning, magnitude pruning, unstructured 50% sparsity, structured 2:4 sparsity and post-pruning inference; zero CUDA fallback. |
| `official-examples:compression/reasoning_aware_compression` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11962; official task compression/reasoning_aware_compression.; reference_command: Retained native torch_npu execution from Slurm job 11962; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11962, the final marker was RAC_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-gan"></a>

## GAN image-generation training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/gan)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda gan jittor 159511](#execution-cuda-gan-jittor-159511) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical training gan 11968](#execution-ascend-historical-training-gan-11968) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/gan` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"batch_size": 64, "dataset_sha256": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce", "device": "2 Ascend 910B3 device(s)", "discriminator_channels": 8, "dtype": "task-specific", "epochs": 1, "generator_channels": 8, "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "latent_size": 16, "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in GAN_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/gan` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: training/gan/gan_deepspeed_train.py --dataset cifar10 --cuda --ngf 8 --ndf 8 --nz 16 --batchSize 64 --epochs 1 --deepspeed; exact arguments in the runtime records.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official GAN script completed the entire CIFAR-10 epoch: generator and discriminator each performed 782 CUDA updates and wrote event/image artifacts with zero Jittor fallback. |
| `official-examples:training/gan` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11968; official task training/gan.; reference_command: Retained native torch_npu execution from Slurm job 11968; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11968, the final marker was GAN_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-finetune-demo-evaluate-gsm8k"></a>

## GSM8K mathematical reasoning evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/deepspeed_finetune_demo/evaluate/gsm8k)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend vllm evals jittor 14555](#execution-ascend-vllm-evals-jittor-14555) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/deepspeed_finetune_demo/evaluate/gsm8k` | {"models": ["Offline Qwen3-0.6B checkpoint"], "parameters": {"dataset": "gsm8k test[:2]", "dtype": "bfloat16", "input": "One Ascend 910B3, TP=1, deterministic temperature=0 generation, 64 output tokens for each of two real cached test samples.", "samples": 2}} | The official generator and evaluator must both exit successfully, write and consume exactly two sample records, execute the Jittor NPU platform with zero fallback, and produce non-empty raw completions. Inference has no backward pass.; Not recorded | Not rec / Not rec / Not rec | L1 functional coverage only. The tiny model did not emit an extractable final number within 64 tokens, so no accuracy claim is made. The independent native vLLM-Ascend comparison was blocked because that isolated server environment lacks NNAL libatb.so. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/deepspeed_finetune_demo/evaluate/gsm8k` / cuda | reason: 迁入 GSM8K 最终官方作业 197379；重新校验日志哈希、Jittor零回退及两条样本跨框架精确一致。; target_level: L2; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; L1 functional coverage only. The tiny model did not emit an extractable final number within 64 tokens, so no accuracy claim is made. The independent native vLLM-Ascend comparison was blocked because that isolated server environment lacks NNAL libatb.so.; 真实 gsm8k test[:2]；未修改官方生成和评测脚本；原生 PyTorch 与 Jittor 样本精确一致。 |
| `official-examples:training/deepspeed_finetune_demo/evaluate/gsm8k` / ascend | reason: Run the pinned official GSM8K generator and evaluator with the Jittor vLLM NPU platform plugin, an offline Qwen3-0.6B checkpoint, and two cached real test samples on Ascend.; target_level: L1; command: Slurm 14555: unchanged official gen_gsm8k.py and eval_gsm8k.py, test[:2], TP=1, BF16, 64 generated tokens, strict Jittor Ascend fallback mode.; reference_command: Slurm 14538 attempted the identical native vLLM-Ascend path; the isolated native environment stopped before model execution because its required NNAL libatb.so was not installed. | Verified; L1 functional coverage only. The tiny model did not emit an extractable final number within 64 tokens, so no accuracy claim is made. The independent native vLLM-Ascend comparison was blocked because that isolated server environment lacks NNAL libatb.so.; The unchanged official generator loaded two cached GSM8K test samples, initialized Qwen3-0.6B through the Jittor vLLM NPU plugin, generated 64 tokens for both prompts, wrote samples.jsonl, and the unchanged evaluator consumed both records. The model produced non-empty text but no extractable numeric answer for this tiny representative run; Jittor fallback remained 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-finetune-demo-evaluate-mmlu"></a>

## MMLU knowledge evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/deepspeed_finetune_demo/evaluate/mmlu)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend vllm evals jittor 14555](#execution-ascend-vllm-evals-jittor-14555) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/deepspeed_finetune_demo/evaluate/mmlu` | {"models": ["Offline Qwen3-0.6B checkpoint"], "parameters": {"dataset": "cais/mmlu abstract_algebra/test[:2]", "dtype": "bfloat16", "input": "One Ascend 910B3, TP=1, deterministic temperature=0 generation, 10 output tokens for each of two real cached test samples.", "samples": 2}} | The official generator and evaluator must both exit successfully, write and consume exactly two sample records, parse a non-empty answer for each sample, execute the Jittor NPU platform with zero fallback, and finish without runtime errors. Inference has no backward pass.; Not recorded | Not rec / Not rec / Not rec | L1 functional coverage only; the two-sample tiny-model run is not an accuracy benchmark. The independent native vLLM-Ascend comparison was blocked because that isolated server environment lacks NNAL libatb.so. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/deepspeed_finetune_demo/evaluate/mmlu` / cuda | reason: 迁入 MMLU 最终官方作业 197379；重新校验日志哈希、Jittor零回退及两条样本跨框架精确一致。; target_level: L2; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; L1 functional coverage only; the two-sample tiny-model run is not an accuracy benchmark. The independent native vLLM-Ascend comparison was blocked because that isolated server environment lacks NNAL libatb.so.; 真实 cais/mmlu abstract_algebra/test[:2]；未修改官方生成和评测脚本；原生 PyTorch 与 Jittor样本精确一致。 |
| `official-examples:training/deepspeed_finetune_demo/evaluate/mmlu` / ascend | reason: Run the pinned official MMLU generator and evaluator with the Jittor vLLM NPU platform plugin, an offline Qwen3-0.6B checkpoint, and two cached abstract-algebra test samples on Ascend.; target_level: L1; command: Slurm 14555: unchanged official gen_mmlu.py and eval_mmlu.py, abstract_algebra/test[:2], TP=1, BF16, 10 generated tokens, strict Jittor Ascend fallback mode.; reference_command: Slurm 14538 attempted the identical native vLLM-Ascend path; the isolated native environment stopped before model execution because its required NNAL libatb.so was not installed. | Verified; L1 functional coverage only; the two-sample tiny-model run is not an accuracy benchmark. The independent native vLLM-Ascend comparison was blocked because that isolated server environment lacks NNAL libatb.so.; The unchanged official generator loaded two cached MMLU abstract-algebra test samples, initialized Qwen3-0.6B through the Jittor vLLM NPU plugin, generated completions for both prompts, wrote samples.jsonl, and the unchanged evaluator parsed both records with Empty=0. Jittor fallback remained 0->0. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-communication"></a>

## Distributed communication benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/communication)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda comm jittor complete 178341 r0](#execution-cuda-comm-jittor-complete-178341-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks communication 11970](#execution-ascend-historical-benchmarks-communication-11970) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/communication` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "2 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 2}} | The retained native torch_npu and Jittor arms completed, the log ended in COMM_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/communication` / cuda | reason: Validate all five official communication modes after adding the missing single-buffer All-to-All path.; target_level: L1; command: Jobs 178341 and 178352 on two RTX 4090 ranks: unchanged run_all.py with --all-reduce --all-gather --broadcast --all-to-all --pt2pt, followed by asymmetric All-to-All and blocking/asynchronous/batched P2P regressions.; reference_command: Independent native PyTorch ranks 0 and 1 in the same jobs, plus rank-dependent exact-value checks for 4/8/16 FP32 elements. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Both Jittor ranks completed all five official communication modes with zero CUDA fallback. Exact-value collective checks passed on both ranks; asymmetric All-to-All and blocking, asynchronous and batched P2P regressions passed 5/5 per rank. Singleton CPU/CUDA coverage passed 2/2. |
| `official-examples:benchmarks/communication` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11970; official task benchmarks/communication.; reference_command: Retained native torch_npu execution from Slurm job 11970; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 2 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11970, the final marker was COMM_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-inference"></a>

## Transformer inference benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda gpt bench jittor 185169](#execution-cuda-gpt-bench-jittor-185169) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks inference 11961](#execution-ascend-historical-benchmarks-inference-11961) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/inference` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in INFERENCE_BENCH_ALL_PASS, and the Jittor fallback delta was zero.; All parameter hashes, generated token IDs and decoded texts must match PyTorch exactly; every logit must be finite and match within atol 1e-5, rtol 1e-4; Jittor CUDA fallback must remain zero. | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/inference` / cuda | reason: The pinned official GPT inference benchmark completed five DeepSpeed CUDA generation trials with a local offline OPT checkpoint.; target_level: L2; command: Unmodified official gpt-bench.py for five FP32 CUDA trials, Slurm 185169.; reference_command: The identical official script, checkpoint and arguments in independent native PyTorch, Slurm 185169. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; FP32; DeepSpeed inference without kernel injection or CUDA graphs; five trials and six generated tokens per trial; zero CUDA fallback. |
| `official-examples:benchmarks/inference` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11961; official task benchmarks/inference.; reference_command: Retained native torch_npu execution from Slurm job 11961; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11961, the final marker was INFERENCE_BENCH_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-inference-deepspeedometer"></a>

## Inference-service throughput and latency

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/inference/deepspeedometer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda deepspeedometer jittor 185217](#execution-cuda-deepspeedometer-jittor-185217) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend deepspeedometer jittor 14339](#execution-ascend-deepspeedometer-jittor-14339) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/inference/deepspeedometer` | {"models": ["Offline tiny tokenizer fixture exposed as facebook/opt-125m"], "parameters": {"device": "1 Ascend 910B3 allocation", "dtype": "not applicable (dummy client)", "input": "Prompt length 16; maximum prompt length 32; four requested generated tokens; one and two clients; four measured responses per setting.", "world_size": 1}} | Independent native torch_npu and Jittor each passed all six official tests and produced identical request-count, prompt-token and generated-token summaries for both client settings.; Both official suites must pass 6/6; both real-device probes must pass; functional response counts and token-count summaries must match exactly; Jittor fallback must remain zero. | Not rec / Not rec / Not rec | DeepSpeedometer's official suite and documented quick test use its dummy client and tokenizer only, so they do not execute model-serving kernels. FastGen, vLLM, AzureML/OpenAI endpoints, serving performance and production tokenizers remain outside this claim. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/inference/deepspeedometer` / cuda | reason: The complete pinned DeepSpeedometer official test suite and its documented dummy-client command-line workflow completed under the Jittor compatibility runtime.; target_level: L1; command: All six unmodified official tests plus the documented dummy API CLI with one and two clients, one RTX 4090, Slurm 185217.; reference_command: The identical official tests, tokenizer fixture and CLI arguments in independent native PyTorch, Slurm 185218. | Verified; DeepSpeedometer's official suite and documented quick test use its dummy client and tokenizer only, so they do not execute model-serving kernels. FastGen, vLLM, AzureML/OpenAI endpoints, serving performance and production tokenizers remain outside this claim.; One RTX 4090 CUDA environment; all six official DeepSpeedometer tests; dummy API CLI with one and two clients, four measured responses per result and zero Jittor CUDA fallback. |
| `official-examples:benchmarks/inference/deepspeedometer` / ascend | target_level: L1; reason: Validate the officially documented no-server DeepSpeedometer path, its complete test suite, request generation, concurrency and result serialization in the Ascend environment.; command: Jittor official suite and dummy CLI from Slurm job 14339; corrected recursive result comparison completed separately with exit code 0.; reference_command: Native torch_npu official suite and dummy CLI from Slurm job 14339; identical tokenizer fixture and CLI settings. | Verified; DeepSpeedometer's official suite and documented quick test use its dummy client and tokenizer only, so they do not execute model-serving kernels. FastGen, vLLM, AzureML/OpenAI endpoints, serving performance and production tokenizers remain outside this claim.; One Ascend 910B3 allocation; native and Jittor real-device probes; complete official DeepSpeedometer test directory; documented dummy client with one and two concurrent clients; offline tokenizer fixture; exact functional summary comparison; zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory"></a>

## ZeRO-3 pinned-memory offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda root pin0 jittor 185194](#execution-cuda-root-pin0-jittor-185194) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks pin memory 10963](#execution-ascend-historical-benchmarks-pin-memory-10963) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in PIN_MEMORY_ROOT_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory` / cuda | reason: The pinned official root pin-memory wrapper and its delegated model tensor-offload benchmark completed CUDA training with pin_memory disabled and enabled.; target_level: L1; command: Unmodified official zero3_offload_bench.py plus standard evidence for its delegated model_tensor_offload/bench.py, one RTX 4090, pin 0/1, Slurm 185180, 185194 and 185192.; reference_command: The same official wrapper, delegated script and arguments in independent native PyTorch, Slurm 185180, 185204 and 185203. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; BF16 ZeRO-3 with CPU optimizer and parameter offload; pin_memory disabled and enabled; three measured steps after one warmup; zero CUDA fallback. |
| `official-examples:benchmarks/pin_memory` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 10963; official task benchmarks/pin_memory.; reference_command: Retained native torch_npu execution from Slurm job 10963; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 10963, the final marker was PIN_MEMORY_ROOT_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-activation-offload"></a>

## Activation offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/activation_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda activation pin1 jittor 161192](#execution-cuda-activation-pin1-jittor-161192) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks pin memory activation offload 11949](#execution-ascend-historical-benchmarks-pin-memory-activation-offload-11949) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/activation_offload` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"batch": 1, "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "hidden": 32, "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "layers": 2, "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1, "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in ACTIVATION_OFFLOAD_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/activation_offload` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: bench.py --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --pin {0,1}; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official activation-offload benchmark completed one warmup plus three measured CUDA steps for pin=0 and pin=1 using non-reentrant checkpointing, with zero Jittor fallback. |
| `official-examples:benchmarks/pin_memory/activation_offload` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11949; official task benchmarks/pin_memory/activation_offload.; reference_command: Retained native torch_npu execution from Slurm job 11949; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11949, the final marker was ACTIVATION_OFFLOAD_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-grad-offload"></a>

## Gradient offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/grad_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda grad pin1 jittor 161123](#execution-cuda-grad-pin1-jittor-161123) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks pin memory grad offload 11958](#execution-ascend-historical-benchmarks-pin-memory-grad-offload-11958) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/grad_offload` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"batch": 1, "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1, "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in GRAD_OFFLOAD_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/grad_offload` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original benchmarks/pin_memory/grad_offload/bench.py --pin {0,1} --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --register 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official gradient-offload wrapper completed one warmup plus three measured CUDA steps for both pageable and pinned-memory settings. Jittor fallback remained zero. |
| `official-examples:benchmarks/pin_memory/grad_offload` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11958; official task benchmarks/pin_memory/grad_offload.; reference_command: Retained native torch_npu execution from Slurm job 11958; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11958, the final marker was GRAD_OFFLOAD_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-model-tensor-offload"></a>

## Model tensor offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/model_tensor_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda model pin1 jittor 161195](#execution-cuda-model-pin1-jittor-161195) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks pin memory model tensor offload 11959](#execution-ascend-historical-benchmarks-pin-memory-model-tensor-offload-11959) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/model_tensor_offload` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"batch": 1, "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "hidden": 32, "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "layers": 2, "pin": [0, 1], "register": 0, "sequence_length": 8, "steps": 3, "warmup": 1, "world_size": 1, "zero_stage": 3}} | The retained native torch_npu and Jittor arms completed, the log ended in MODEL_OFFLOAD_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/model_tensor_offload` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: bench.py --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --pin {0,1} --zero-stage 3 --register 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; The unchanged official ZeRO-3 model-tensor offload benchmark completed one warmup plus three measured CUDA steps for pin=0 and pin=1 with zero Jittor fallback. |
| `official-examples:benchmarks/pin_memory/model_tensor_offload` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11959; official task benchmarks/pin_memory/model_tensor_offload.; reference_command: Retained native torch_npu execution from Slurm job 11959; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11959, the final marker was MODEL_OFFLOAD_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-h2d-d2h"></a>

## Host-device transfer benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/h2d_d2h)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda h2d torch jittor 178481](#execution-cuda-h2d-torch-jittor-178481) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks pin memory h2d d2h 11960](#execution-ascend-historical-benchmarks-pin-memory-h2d-d2h-11960) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/h2d_d2h` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"arms": ["pageable", "torch", "native-unregistered", "native-registered"], "correctness_probe": "1 MiB deterministic float32 sequence, H2D then zero host storage then D2H; SHA-256 must match before and after.", "device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "iterations": 3, "sizes_mib": [1, 4], "warmup": 1, "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in H2D_D2H_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/h2d_d2h` / cuda | target_level: L1; reason: Run every official transfer arm on the same RTX 4090, then verify H2D followed by D2H with deterministic bytes for each allocation mode.; command: Jobs 178481 and 178511, bench.py --arm &lt;all four arms> --sizes-mib 1 4 --warmup 1 --iters 3; job 178517, deterministic 1 MiB H2D/D2H round trip for all arms.; reference_command: Native PyTorch in the same jobs, scripts, arms, sizes, warmup and iteration counts. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; All four unchanged official H2D/D2H arms completed at 1 and 4 MiB on CUDA: pageable, torch-managed pinned, native mlock, and native device-registered memory. Jittor reported zero fallback and a separate 1 MiB deterministic round trip matched byte-for-byte in every arm. |
| `official-examples:benchmarks/pin_memory/h2d_d2h` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11960; official task benchmarks/pin_memory/h2d_d2h.; reference_command: Retained native torch_npu execution from Slurm job 11960; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11960, the final marker was H2D_D2H_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-cpu-pin"></a>

## CPU memory pinning benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/cpu_pin)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda cpu pin jittor 185156](#execution-cuda-cpu-pin-jittor-185156) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks pin memory cpu pin 11957](#execution-ascend-historical-benchmarks-pin-memory-cpu-pin-11957) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/cpu_pin` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in CPU_PIN_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/cpu_pin` / cuda | reason: The pinned official CPU pin-memory benchmark completed native pin, is_pinned verification and unpin on the CUDA accelerator host.; target_level: L1; command: Unmodified official cpu_pin/bench.py with 2,048 FP32 elements on one RTX 4090, Slurm array 185156 task 1.; reference_command: The same official script and input in independent native PyTorch, Slurm array 185156 task 0 (job 185157). | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090 host; 2,048 FP32 elements; native CPU memory pin, is_pinned query and unpin; official assertions passed with zero CUDA fallback. |
| `official-examples:benchmarks/pin_memory/cpu_pin` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11957; official task benchmarks/pin_memory/cpu_pin.; reference_command: Retained native torch_npu execution from Slurm job 11957; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11957, the final marker was CPU_PIN_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-deepcompile-activation"></a>

## DeepCompile activation offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/deepcompile_activation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda deepcompile pin0 jittor 158055](#execution-cuda-deepcompile-pin0-jittor-158055) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Unsupported | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/deepcompile_activation` | {"models": ["Official synthetic training model, hidden size 32, 2 layers"], "parameters": {"batch": 1, "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1}} | Independent Jittor and PyTorch CUDA runs failed on the same CompileConfig validation before the benchmark started.; Not recorded | Not rec / Not rec / Not rec | DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/deepcompile_activation` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original benchmarks/pin_memory/deepcompile_activation/bench.py --pin {0,1} --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch.; DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch. |
| `official-examples:benchmarks/pin_memory/deepcompile_activation` / ascend | reason: The selected official DeepCompile activation configuration was executed on a real Ascend device in independent native PyTorch and Jittor environments.; target_level: L1; command: DeepCompile activation configuration through the Jittor Torch frontend on Ascend; Slurm 10973.; reference_command: The same configuration in native PyTorch/torch_npu on Ascend; Slurm 10971. | Unsupported; DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch.; Native Ascend completed. The tested adapter raised NotImplementedError. Activation offload is still unsupported. Native/Jittor log SHA-256: cf23855d63f6d2bb6aa3b1a5d531f15cab2aa691d17da57a19ed1c1609e9b77e / 1edae09c418df3893e42d944f81306045e87894f0f1b2f3e0198f50e769217b4. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-autosp"></a>

## Automatic sequence-parallel benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/autosp)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Blocked | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/autosp` | {"models": ["官方 AutoSP 合成注意力模型"], "parameters": {"data_parallel": 1, "dtype": "按原始运行记录", "input": "双卡 RTX 4090；ZeRO-0/1；PyTorch 与 Jittor 的 AutoSP/compile 基线均低于官方 1e-2 门槛。", "sequence_parallel": 2, "zero_stage": [0, 1]}} | Not recorded; Not recorded | Not rec / Not rec / Not rec | Not recorded |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/autosp` / cuda | reason: 迁入双卡 AutoSP 最终正确性作业 197135；重新校验完整日志哈希、四组误差门槛和八条零回退记录。; target_level: L2; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; 双卡 RTX 4090；ZeRO-0/1；PyTorch 与 Jittor 的 AutoSP/compile 基线均低于官方 1e-2 门槛。 |
| `official-examples:benchmarks/autosp` / ascend | reason: Rechecked AutoSP with the newly available torch 2.10.0/torch-npu 2.10.0 runtime, then ran the selected two-rank baseline and AutoSP paths on real Ascend 910B3 devices.; target_level: L2; command: Slurm 14610: execute the pinned AutoSP compatibility gate with torch 2.10.0/torch-npu 2.10.0 on Ascend. Slurm 14681: run the selected two-rank eager-backend baseline and AutoSP paths. Slurm 14684: repeat AutoSP with dynamic shape compilation explicitly enabled. Slurm 14685/14686: restore the official Inductor backend and repeat the two-rank compile baseline with and without the correctness harness's deterministic flag.; reference_command: The eager-backend two-rank compile baseline in Slurm 14681 completed three loss points on both ranks. With the official Inductor backend, Slurm 14686 compiled and executed the forward pass on both ranks before the NPU Triton backward kernel failed. | Blocked; Blocked by compiler capability rather than device availability. The torch 2.10.0/torch-npu 2.10.0 gate passed and the eager-backend two-rank baseline completed, but both AutoSP ranks failed in DeepSpeed shard_tensor_node because the sequence dimension had no symbolic placeholder; compile_kwargs={dynamic: true} produced the same failure. Restoring the official Inductor backend exposed two additional NPU compiler boundaries: the deterministic run was rejected by Inductor autotuning, while the non-deterministic run completed compiled forward on both ranks (loss 5.8154 / 5.7375) and then failed in the torch-npu Triton backward kernel with an incompatible [8,16,1,1,1] versus [1,16,1,1,1] broadcast. Jittor also explicitly rejects DeepCompile/pluggable torch.compile backends, so no Jittor AutoSP correctness comparison can be claimed. Gate/eager baseline-AutoSP/dynamic/Inductor deterministic/Inductor non-deterministic log SHA-256: eb62f736c11e9e47192efe3ada243751082ce3c9984d74769094fcabe47c08d3 / 10ecedeebf2979ad9c18f57ad7afe7a01c86673d4db878cf2de59c42cb4c16d9 / ddb2f43d483d49d782592928d7cd58cb52f813e8a19d2ba672c750381862d50a / 39e8b10654133708c3f2b6af247c9fcc400bec06711c36a327bfef4360264ade / 68121426f639fac9bee36703cfdd818b9c5ba2d54027bfc11447bf25fc0a35f6. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-deepcompile"></a>

## DeepCompile training benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/deepcompile)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda deepcompile jittor 192745 192746](#execution-cuda-deepcompile-jittor-192745-192746) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Unsupported | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/deepcompile` | {"models": ["本地确定性 tiny Llama：1 层、BF16"], "parameters": {"backend": "inductor", "batch_size": 1, "dtype": "BF16", "input": "单机单张 RTX 4090；固定整数 token 输入；同一固定参数；1 层 tiny Llama；两次更新；整数输入不可微。", "sequence_length": 32, "steps": 2, "zero_stage": 3}} | 固定权重与输入下，Jittor/PyTorch 损失最大绝对差 2.217293e-4，logits 最大绝对差 2.568066e-3，12 个完整参数梯度最大绝对差 9.765625e-4，两步更新后参数最大绝对差 1.220703e-4；全部有限，Jittor fallback 为 0。; Not recorded | Not rec / Not rec / Not rec | 验收覆盖单卡 RTX 4090、BF16、ZeRO-3、1 层 tiny Llama 和基础 DeepCompile；激活卸载、编译调度、更多卡数与性能不在本项范围内。 |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/deepcompile` / cuda | reason: 运行未修改的官方 DeepCompile 训练脚本，并以固定权重、固定输入的独立 PyTorch CUDA 运行核对两步损失、logits 与更新后参数。; target_level: L2; command: run_bench_lm.py --batch_size 1 --seq_length 32 --num_layers 1 --compile --backend inductor --bench_step 2 --warmup_step 0 --zero_stage 3 --deterministic; reference_command: 原生 PyTorch CUDA 运行同一官方脚本；另以相同固定权重、输入、BF16、ZeRO-3 和两个更新步执行数值对照。 | Verified; 验收覆盖单卡 RTX 4090、BF16、ZeRO-3、1 层 tiny Llama 和基础 DeepCompile；激活卸载、编译调度、更多卡数与性能不在本项范围内。; 官方脚本在 Jittor CUDA 上完成两步 ZeRO-3 BF16 DeepCompile 训练，回退为零；固定输入对照覆盖损失、logits、12 个完整参数梯度和更新后参数。整数 token 输入不可微，不适用输入梯度。 |
| `official-examples:benchmarks/deepcompile` / ascend | reason: The original Ascend assessment used a guard that rejected all DeepCompile configurations. Basic DeepCompile needs an Ascend rerun.; target_level: L1; command: Initialize the pinned DeepCompile-enabled DeepSpeed configuration through the Jittor Torch frontend on Ascend with the previous adapter.; reference_command: Native PyTorch/torch_npu DeepCompile initialization was exercised by the paired activation benchmark on Ascend, Slurm 10971. | Unsupported; 验收覆盖单卡 RTX 4090、BF16、ZeRO-3、1 层 tiny Llama 和基础 DeepCompile；激活卸载、编译调度、更多卡数与性能不在本项范围内。; The previous adapter rejected DeepCompile during initialization. No successful Ascend run is recorded for the new basic mode. The official benchmark additionally targets 4x8 A100/H100 CUDA nodes. Adapter guard evidence is shared with Slurm 10973. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-opsd"></a>

## Hybrid-engine rollout benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/opsd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda benchmarks opsd jittor 185032](#execution-cuda-benchmarks-opsd-jittor-185032) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations; Ascend 910B3 | Verified | [Jittor — ascend historical benchmarks opsd 11918](#execution-ascend-historical-benchmarks-opsd-11918) | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/opsd` | {"models": ["Task-specific deterministic fixture retained by the original validation run."], "parameters": {"device": "1 Ascend 910B3 device(s)", "dtype": "task-specific", "input": "The original task-specific deterministic fixture recorded by the retained Slurm run.", "world_size": 1}} | The retained native torch_npu and Jittor arms completed, the log ended in OPSD_ALL_PASS, and the Jittor fallback delta was zero.; Not recorded | Not rec / Not rec / Not rec | This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/opsd` / cuda | reason: The pinned official hybrid-engine rollout benchmark completed all 16 selected shape combinations in BF16 with inference-cache release enabled.; target_level: L1; command: Unmodified official benchmark_hybrid_engine_rollout.py on CUDA, Slurm 185032.; reference_command: The same official benchmark, model and arguments in independent native PyTorch, Slurm 185033. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; One RTX 4090; BF16; batch sizes 1/2, samples per prompt 1/2, prompt lengths 4/8 and response lengths 2/3; one warmup and two measured iterations; cache release enabled; 16/16 cases completed with zero CUDA fallback. |
| `official-examples:benchmarks/opsd` / ascend | target_level: L1; reason: Register the previously completed real-device validation without rerunning it.; command: Retained Jittor execution from Slurm job 11918; official task benchmarks/opsd.; reference_command: Retained native torch_npu execution from Slurm job 11918; identical task fixture. | Verified; This entry preserves the exact historical representative configuration at L1. It does not claim unmeasured models, precisions, scales, performance or multi-node coverage.; Retained official-task validation on 1 Ascend 910B3 device(s); native torch_npu and Jittor arms completed in Slurm job 11918, the final marker was OPSD_ALL_PASS, and Jittor fallback stayed zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-inference-mii"></a>

## MII inference benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/inference/mii)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda history migration jittor 198630](#execution-cuda-history-migration-jittor-198630) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | 1 configurations;  | Blocked | — | Other nodes, models and devices |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/inference/mii` | {"models": ["本地 tiny Llama checkpoint"], "parameters": {"clients": 1, "dtype": "按原始运行记录", "generated_tokens": 4, "input": "单卡 RTX 4090；tiny Llama；1 client；8 token prompt；4 token generation。", "prompt_tokens": 8}} | Not recorded; Not recorded | Not rec / Not rec / Not rec | Not recorded |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/inference/mii` / cuda | reason: 迁入 MII benchmark 最终 Jittor 作业 189125；重新校验日志哈希、成功部署、请求完成和零回退。; target_level: L1; command: Slurm job 198630：在当前 CUDA 候选上校验历史成功文件的 SHA-256、运行结论、fallback 和关键数值。; reference_command: 各任务的原生 PyTorch 与 Jittor 原始作业号、配置和结果保存在迁移记录及当前说明中。 | Verified; 单卡 RTX 4090；tiny Llama；1 client；8 token prompt；4 token generation。 |
| `official-examples:benchmarks/inference/mii` / ascend | reason: The pinned task imports DeepSpeed-MII, so its mandatory runtime dependencies and device implementation were checked on the Ascend aarch64 server.; target_level: L1; command: Install deepspeed-mii 0.3.3 without replacing the framework, inspect its mandatory dependencies, and resolve deepspeed-kernels on the Ascend aarch64 package index.; reference_command: Inspect the same pinned MII source paths used by the official task, including ragged_batching.py and the legacy model providers. | Blocked; Blocked before model execution: deepspeed-mii requires deepspeed-kernels, but no aarch64 distribution is available on the configured index. The installed MII source also hard-codes torch.cuda synchronization and cuda device placement. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="execution-results"></a>

## Execution results

<a id="execution-cuda-config-jittor-20261103"></a>

### Jittor — cuda config jittor 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 24 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-config-torch-20261103"></a>

### PyTorch — cuda config torch 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 24 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-textgen-jittor-20261103"></a>

### Jittor — cuda textgen jittor 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-textgen-torch-20261103"></a>

### PyTorch — cuda textgen torch 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-failed-20261103"></a>

### Jittor — cuda offload failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-torch-rank0-20261103"></a>

### PyTorch — cuda autotp torch rank0 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-torch-rank1-20261103"></a>

### PyTorch — cuda autotp torch rank1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-infer-torch-20261103"></a>

### PyTorch — cuda chat infer torch 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-infer-jittor-20261103"></a>

### Jittor — cuda chat infer jittor 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-jittor-rank0-failed-20261103"></a>

### Jittor — cuda autotp jittor rank0 failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-autotp-jittor-rank1-failed-20261103"></a>

### Jittor — cuda autotp jittor rank1 failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zero-infer-torch-failed-20261103"></a>

### PyTorch — cuda zero infer torch failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zero-infer-jittor-failed-20261103"></a>

### Jittor — cuda zero infer jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 1 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: Not recorded

<a id="execution-cuda-hf-tp-torch-failed-20261103"></a>

### PyTorch — cuda hf tp torch failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-hf-tp-jittor-failed-20261103"></a>

### Jittor — cuda hf tp jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-hello-torch-failed-20261103"></a>

### PyTorch — cuda hello torch failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-hello-jittor-failed-20261103"></a>

### Jittor — cuda hello jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 1 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: Not recorded

<a id="execution-cuda-finetune-torch-20261103"></a>

### PyTorch — cuda finetune torch 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-finetune-jittor-failed-20261103"></a>

### Jittor — cuda finetune jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 1 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: Not recorded

<a id="execution-cuda-chat-sft-torch-failed-20261103"></a>

### PyTorch — cuda chat sft torch failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-chat-sft-jittor-failed-20261103"></a>

### Jittor — cuda chat sft jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 1 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: Not recorded

<a id="execution-cuda-cpu-pin-torch-20261103"></a>

### PyTorch — cuda cpu pin torch 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cpu-pin-jittor-failed-20261103"></a>

### Jittor — cuda cpu pin jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-h2d-torch-20261103"></a>

### PyTorch — cuda h2d torch 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-jittor-20261103"></a>

### Jittor — cuda h2d jittor 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-activation-offload-torch-failed-20261103"></a>

### PyTorch — cuda activation offload torch failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-activation-offload-jittor-failed-20261103"></a>

### Jittor — cuda activation offload jittor failed 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-benchmarks-pin-memory-model-tensor-offload-torch-l1-20261103"></a>

### PyTorch — cuda benchmarks pin memory model tensor offload torch l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-benchmarks-pin-memory-model-tensor-offload-jittor-l1-20261103"></a>

### Jittor — cuda benchmarks pin memory model tensor offload jittor l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-benchmarks-pin-memory-deepcompile-activation-torch-l1-20261103"></a>

### PyTorch — cuda benchmarks pin memory deepcompile activation torch l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-benchmarks-pin-memory-deepcompile-activation-jittor-l1-20261103"></a>

### Jittor — cuda benchmarks pin memory deepcompile activation jittor l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-bf16-master-weight-torch-l1-20261103"></a>

### PyTorch — cuda training bf16 master weight torch l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-training-bf16-master-weight-jittor-l1-20261103"></a>

### Jittor — cuda training bf16 master weight jittor l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-data-efficiency-variable-batch-size-and-lr-torch-l1-20261103"></a>

### PyTorch — cuda training data efficiency variable batch size and lr torch l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-data-efficiency-variable-batch-size-and-lr-jittor-l1-20261103"></a>

### Jittor — cuda training data efficiency variable batch size and lr jittor l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-autotp-equivalence-torch-l1-20261103"></a>

### PyTorch — cuda training autotp equivalence torch l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-autotp-equivalence-jittor-l1-20261103"></a>

### Jittor — cuda training autotp equivalence jittor l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-tensor-parallel-custom-patterns-torch-l1-20261103"></a>

### PyTorch — cuda training tensor parallel custom patterns torch l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-training-tensor-parallel-custom-patterns-jittor-l1-20261103"></a>

### Jittor — cuda training tensor parallel custom patterns jittor l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-comm-allreduce-torch-r0-l1-20261103"></a>

### PyTorch — cuda comm allreduce torch r0 l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-allreduce-torch-r1-l1-20261103"></a>

### PyTorch — cuda comm allreduce torch r1 l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-allreduce-jittor-r0-l1-20261103"></a>

### Jittor — cuda comm allreduce jittor r0 l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-allreduce-jittor-r1-l1-20261103"></a>

### Jittor — cuda comm allreduce jittor r1 l1 20261103

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-real-jittor-155509"></a>

### Jittor — cuda hello real jittor 155509

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-real-torch-155509"></a>

### PyTorch — cuda hello real torch 155509

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-real-plain-jittor-155510"></a>

### Jittor — cuda hello real plain jittor 155510

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-real-plain-torch-155510"></a>

### PyTorch — cuda hello real plain torch 155510

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-real-resume-jittor-155520"></a>

### Jittor — cuda hello real resume jittor 155520

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-real-resume-torch-155520"></a>

### PyTorch — cuda hello real resume torch 155520

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sft-first40-jittor-155538"></a>

### Jittor — cuda sft first40 jittor 155538

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sft-first40-torch-155538"></a>

### PyTorch — cuda sft first40 torch 155538

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sft-parity-jittor-155568"></a>

### Jittor — cuda sft parity jittor 155568

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sft-parity-torch-155568"></a>

### PyTorch — cuda sft parity torch 155568

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sft-resume-jittor-155573"></a>

### Jittor — cuda sft resume jittor 155573

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sft-resume-torch-155573"></a>

### PyTorch — cuda sft resume torch 155573

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-textgen-original-jittor-155678"></a>

### Jittor — cuda textgen original jittor 155678

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-textgen-original-torch-155678"></a>

### PyTorch — cuda textgen original torch 155678

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-sft-torch-155737"></a>

### PyTorch — cuda chat sft torch 155737

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-sft-jittor-155737"></a>

### Jittor — cuda chat sft jittor 155737

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-dpo-diverse-torch-156315"></a>

### PyTorch — cuda chat dpo diverse torch 156315

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-dpo-diverse-jittor-156315"></a>

### Jittor — cuda chat dpo diverse jittor 156315

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-dpo-fixed-torch-156345"></a>

### PyTorch — cuda chat dpo fixed torch 156345

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-dpo-fixed-jittor-156345"></a>

### Jittor — cuda chat dpo fixed jittor 156345

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-reward-default-torch-156349"></a>

### PyTorch — cuda chat reward default torch 156349

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-reward-default-jittor-156349"></a>

### Jittor — cuda chat reward default jittor 156349

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-reward-fixed-torch-156353"></a>

### PyTorch — cuda chat reward fixed torch 156353

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-reward-fixed-jittor-156353"></a>

### Jittor — cuda chat reward fixed jittor 156353

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-rlhf-default-torch-156364"></a>

### PyTorch — cuda chat rlhf default torch 156364

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-rlhf-default-jittor-156364"></a>

### Jittor — cuda chat rlhf default jittor 156364

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-rlhf-controlled-torch-156375"></a>

### PyTorch — cuda chat rlhf controlled torch 156375

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-rlhf-controlled-jittor-156375"></a>

### Jittor — cuda chat rlhf controlled jittor 156375

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-roundtrip-torch-156583"></a>

### PyTorch — cuda offload roundtrip torch 156583

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-roundtrip-jittor-156592"></a>

### Jittor — cuda offload roundtrip jittor 156592

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-default-torch-156887-r0"></a>

### PyTorch — cuda autotp default torch 156887 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-default-torch-156887-r1"></a>

### PyTorch — cuda autotp default torch 156887 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-default-jittor-156874-r0"></a>

### Jittor — cuda autotp default jittor 156874 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-default-jittor-156874-r1"></a>

### Jittor — cuda autotp default jittor 156874 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-main-jittor-156962-r0"></a>

### Jittor — cuda autotp stage2 main jittor 156962 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-main-jittor-156962-r1"></a>

### Jittor — cuda autotp stage2 main jittor 156962 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-main-torch-156963-r0"></a>

### PyTorch — cuda autotp stage2 main torch 156963 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-main-torch-156963-r1"></a>

### PyTorch — cuda autotp stage2 main torch 156963 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-config-jittor-156956-r0"></a>

### Jittor — cuda autotp stage2 memory config jittor 156956 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-config-jittor-156956-r1"></a>

### Jittor — cuda autotp stage2 memory config jittor 156956 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-config-torch-156931-r0"></a>

### PyTorch — cuda autotp stage2 memory config torch 156931 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-config-torch-156931-r1"></a>

### PyTorch — cuda autotp stage2 memory config torch 156931 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-traditional-jittor-156932-r0"></a>

### Jittor — cuda autotp stage2 memory traditional jittor 156932 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-traditional-jittor-156932-r1"></a>

### Jittor — cuda autotp stage2 memory traditional jittor 156932 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-traditional-torch-156933-r0"></a>

### PyTorch — cuda autotp stage2 memory traditional torch 156933 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-stage2-memory-traditional-torch-156933-r1"></a>

### PyTorch — cuda autotp stage2 memory traditional torch 156933 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-custom-patterns-jittor-157095-r0"></a>

### Jittor — cuda autotp custom patterns jittor 157095 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-custom-patterns-jittor-157095-r1"></a>

### Jittor — cuda autotp custom patterns jittor 157095 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-custom-patterns-torch-156992-r0"></a>

### PyTorch — cuda autotp custom patterns torch 156992 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-custom-patterns-torch-156992-r1"></a>

### PyTorch — cuda autotp custom patterns torch 156992 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-equivalence-torch-tp1-157202"></a>

### PyTorch — cuda autotp equivalence torch tp1 157202

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-equivalence-jittor-tp1-157202"></a>

### Jittor — cuda autotp equivalence jittor tp1 157202

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-equivalence-torch-tp2-157216-r0"></a>

### PyTorch — cuda autotp equivalence torch tp2 157216 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-equivalence-torch-tp2-157216-r1"></a>

### PyTorch — cuda autotp equivalence torch tp2 157216 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-equivalence-jittor-tp2-157216-r0"></a>

### Jittor — cuda autotp equivalence jittor tp2 157216 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-equivalence-jittor-tp2-157216-r1"></a>

### Jittor — cuda autotp equivalence jittor tp2 157216 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hf-autotp-torch-157256-r0"></a>

### PyTorch — cuda hf autotp torch 157256 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hf-autotp-torch-157256-r1"></a>

### PyTorch — cuda hf autotp torch 157256 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hf-autotp-jittor-157256-r0"></a>

### Jittor — cuda hf autotp jittor 157256 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hf-autotp-jittor-157256-r1"></a>

### Jittor — cuda hf autotp jittor 157256 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-inference-jittor-157365"></a>

### Jittor — cuda chat inference jittor 157365

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-inference-torch-157365"></a>

### PyTorch — cuda chat inference torch 157365

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zero-inference-torch-157374"></a>

### PyTorch — cuda zero inference torch 157374

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zero-inference-jittor-157374"></a>

### Jittor — cuda zero inference jittor 157374

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zero-inference-torch-157384"></a>

### PyTorch — cuda zero inference torch 157384

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zero-inference-jittor-157384"></a>

### Jittor — cuda zero inference jittor 157384

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-jittor-all-reduce-157393-r0"></a>

### Jittor — cuda comm jittor all reduce 157393 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-jittor-all-to-all-157393-r0"></a>

### Jittor — cuda comm jittor all to all 157393 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-comm-jittor-pt2pt-157393-r0"></a>

### Jittor — cuda comm jittor pt2pt 157393 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-comm-torch-all-reduce-157393-r0"></a>

### PyTorch — cuda comm torch all reduce 157393 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-torch-all-to-all-157393-r0"></a>

### PyTorch — cuda comm torch all to all 157393 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-torch-pt2pt-157393-r0"></a>

### PyTorch — cuda comm torch pt2pt 157393 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-jittor-all-reduce-157393-r1"></a>

### Jittor — cuda comm jittor all reduce 157393 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-jittor-all-to-all-157393-r1"></a>

### Jittor — cuda comm jittor all to all 157393 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-comm-jittor-pt2pt-157393-r1"></a>

### Jittor — cuda comm jittor pt2pt 157393 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-comm-torch-all-reduce-157393-r1"></a>

### PyTorch — cuda comm torch all reduce 157393 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-torch-all-to-all-157393-r1"></a>

### PyTorch — cuda comm torch all to all 157393 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-torch-pt2pt-157393-r1"></a>

### PyTorch — cuda comm torch pt2pt 157393 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-t5-torch-157426"></a>

### PyTorch — cuda test t5 torch 157426

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-t5-jittor-157426"></a>

### Jittor — cuda test t5 jittor 157426

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-pageable-torch-157473"></a>

### PyTorch — h2d pageable torch 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-torch-torch-157473"></a>

### PyTorch — h2d torch torch 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-native-unregistered-torch-157473"></a>

### PyTorch — h2d native unregistered torch 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-native-registered-torch-157473"></a>

### PyTorch — h2d native registered torch 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-pageable-jittor-157473"></a>

### Jittor — h2d pageable jittor 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-torch-jittor-157473"></a>

### Jittor — h2d torch jittor 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-h2d-native-unregistered-jittor-157473"></a>

### Jittor — h2d native unregistered jittor 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-h2d-native-registered-jittor-157473"></a>

### Jittor — h2d native registered jittor 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-file-load-torch-157465"></a>

### PyTorch — cuda file load torch 157465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-store-torch-157465"></a>

### PyTorch — cuda file store torch 157465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-load-jittor-157465"></a>

### Jittor — cuda file load jittor 157465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-store-jittor-157478"></a>

### Jittor — cuda file store jittor 157478

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-librispeech-jittor-smoke-157461"></a>

### Jittor — cuda librispeech jittor smoke 157461

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-librispeech-torch-full-157460"></a>

### PyTorch — cuda librispeech torch full 157460

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-librispeech-jittor-full-157485"></a>

### Jittor — cuda librispeech jittor full 157485

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-t5-base-torch-157426"></a>

### PyTorch — cuda test t5 base torch 157426

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-t5-base-jittor-157426"></a>

### Jittor — cuda test t5 base jittor 157426

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-test-t5-base-jittor-157462"></a>

### Jittor — cuda test t5 base jittor 157462

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-bert-torch-157436"></a>

### PyTorch — cuda test bert torch 157436

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-bert-jittor-157436"></a>

### Jittor — cuda test bert jittor 157436

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-test-bert-jittor-157504"></a>

### Jittor — cuda test bert jittor 157504

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-roberta-torch-157436"></a>

### PyTorch — cuda test roberta torch 157436

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-roberta-jittor-157436"></a>

### Jittor — cuda test roberta jittor 157436

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-test-roberta-jittor-157504"></a>

### Jittor — cuda test roberta jittor 157504

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-electra-torch-157452"></a>

### PyTorch — cuda test electra torch 157452

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-test-electra-jittor-157452"></a>

### Jittor — cuda test electra jittor 157452

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-test-electra-jittor-157505"></a>

### Jittor — cuda test electra jittor 157505

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt-bench-jittor-157479"></a>

### Jittor — cuda gpt bench jittor 157479

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-gpt-bench-torch-157479"></a>

### PyTorch — cuda gpt bench torch 157479

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt-bench-jittor-157484"></a>

### Jittor — cuda gpt bench jittor 157484

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-upstream-zero-nodes-jittor-157642"></a>

### Jittor — cuda upstream zero nodes jittor 157642

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 7 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-upstream-engine-nodes-jittor-157643"></a>

### Jittor — cuda upstream engine nodes jittor 157643

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 15 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sd-jittor-157548"></a>

### Jittor — cuda sd jittor 157548

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-sd-jittor-157565"></a>

### Jittor — cuda sd jittor 157565

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-sd-torch-157736"></a>

### PyTorch — cuda sd torch 157736

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gan-torch-157631"></a>

### PyTorch — cuda gan torch 157631

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gan-jittor-157713"></a>

### Jittor — cuda gan jittor 157713

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-gan-jittor-157714"></a>

### Jittor — cuda gan jittor 157714

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sst2-jittor-157480"></a>

### Jittor — cuda sst2 jittor 157480

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-sst2-torch-157644"></a>

### PyTorch — cuda sst2 torch 157644

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sst2-jittor-157650"></a>

### Jittor — cuda sst2 jittor 157650

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-sst2-torch-157733"></a>

### PyTorch — cuda sst2 torch 157733

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sst2-jittor-157734"></a>

### Jittor — cuda sst2 jittor 157734

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt2-roundtrip-torch-157737"></a>

### PyTorch — cuda gpt2 roundtrip torch 157737

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt2-roundtrip-jittor-157772"></a>

### Jittor — cuda gpt2 roundtrip jittor 157772

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt2-roundtrip-torch-157784"></a>

### PyTorch — cuda gpt2 roundtrip torch 157784

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt2-roundtrip-jittor-157785"></a>

### Jittor — cuda gpt2 roundtrip jittor 157785

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt2-roundtrip-jittor-157771"></a>

### Jittor — cuda gpt2 roundtrip jittor 157771

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-jittor-157496"></a>

### Jittor — cuda cifar jittor 157496

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-jittor-157506"></a>

### Jittor — cuda cifar jittor 157506

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-torch-157529"></a>

### PyTorch — cuda cifar torch 157529

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-jittor-157649"></a>

### Jittor — cuda cifar jittor 157649

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-torch-157709"></a>

### PyTorch — cuda cifar torch 157709

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-jittor-157710"></a>

### Jittor — cuda cifar jittor 157710

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-jittor-157773"></a>

### Jittor — cuda cifar jittor 157773

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-t5-base-torch-157844"></a>

### PyTorch — cuda pinned 456 test t5 base torch 157844

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-t5-base-jittor-157844"></a>

### Jittor — cuda pinned 456 test t5 base jittor 157844

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-456-beam-torch"></a>

### PyTorch — cuda 456 beam torch

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-456-beam-jittor"></a>

### Jittor — cuda 456 beam jittor

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-456-test-bert-torch-157834"></a>

### PyTorch — cuda pinned 456 test bert torch 157834

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-bert-jittor-157834"></a>

### Jittor — cuda pinned 456 test bert jittor 157834

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-roberta-torch-157834"></a>

### PyTorch — cuda pinned 456 test roberta torch 157834

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-roberta-jittor-157834"></a>

### Jittor — cuda pinned 456 test roberta jittor 157834

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-electra-torch-157835"></a>

### PyTorch — cuda pinned 456 test electra torch 157835

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-456-test-electra-jittor-157835"></a>

### Jittor — cuda pinned 456 test electra jittor 157835

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-activation-torch-pin0-157473"></a>

### PyTorch — cuda offload activation torch pin0 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-activation-torch-pin1-157473"></a>

### PyTorch — cuda offload activation torch pin1 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-activation-jittor-pin0-157473"></a>

### Jittor — cuda offload activation jittor pin0 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-offload-activation-jittor-pin1-157473"></a>

### Jittor — cuda offload activation jittor pin1 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-offload-model-torch-pin0-157473"></a>

### PyTorch — cuda offload model torch pin0 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-model-torch-pin1-157473"></a>

### PyTorch — cuda offload model torch pin1 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-model-jittor-pin0-157473"></a>

### Jittor — cuda offload model jittor pin0 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-offload-model-jittor-pin1-157473"></a>

### Jittor — cuda offload model jittor pin1 157473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zero-context-diagnostic-157730"></a>

### Jittor — cuda zero context diagnostic 157730

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 10 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["tests/unit/runtime/zero/test_zero_context.py::TestSerialContext::test_ext_param_getattr"]

<a id="execution-cuda-zero-context-diagnostic-157777"></a>

### Jittor — cuda zero context diagnostic 157777

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 10 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["tests/unit/runtime/zero/test_zero_context.py::TestSerialContext::test_ext_param_getattr"]

<a id="execution-cuda-zero-context-diagnostic-157849"></a>

### Jittor — cuda zero context diagnostic 157849

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 11 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-pipeline-torch-157530-r0"></a>

### PyTorch — cuda cifar pipeline torch 157530 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-pipeline-torch-157530-r1"></a>

### PyTorch — cuda cifar pipeline torch 157530 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-pipeline-jittor-157498-r0"></a>

### Jittor — cuda cifar pipeline jittor 157498 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157498-r1"></a>

### Jittor — cuda cifar pipeline jittor 157498 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157841-r0"></a>

### Jittor — cuda cifar pipeline jittor 157841 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157841-r1"></a>

### Jittor — cuda cifar pipeline jittor 157841 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157847-r0"></a>

### Jittor — cuda cifar pipeline jittor 157847 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157847-r1"></a>

### Jittor — cuda cifar pipeline jittor 157847 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157857-r0"></a>

### Jittor — cuda cifar pipeline jittor 157857 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157857-r1"></a>

### Jittor — cuda cifar pipeline jittor 157857 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-cifar-pipeline-jittor-157897-r0"></a>

### Jittor — cuda cifar pipeline jittor 157897 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-pipeline-jittor-157897-r1"></a>

### Jittor — cuda cifar pipeline jittor 157897 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-squad-jittor-157932"></a>

### Jittor — cuda squad jittor 157932

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-squad-torch-157937"></a>

### PyTorch — cuda squad torch 157937

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-squad-jittor-157938"></a>

### Jittor — cuda squad jittor 157938

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-dynamic-batch-torch-157859"></a>

### PyTorch — cuda dynamic batch torch 157859

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-dynamic-batch-jittor-157781"></a>

### Jittor — cuda dynamic batch jittor 157781

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-dynamic-batch-jittor-157782"></a>

### Jittor — cuda dynamic batch jittor 157782

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-dynamic-batch-jittor-157854"></a>

### Jittor — cuda dynamic batch jittor 157854

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-dynamic-batch-jittor-157898"></a>

### Jittor — cuda dynamic batch jittor 157898

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-dynamic-batch-jittor-157930"></a>

### Jittor — cuda dynamic batch jittor 157930

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-imagenet-torch-157943"></a>

### PyTorch — cuda imagenet torch 157943

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-imagenet-jittor-157944"></a>

### Jittor — cuda imagenet jittor 157944

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-imagenet-jittor-157953"></a>

### Jittor — cuda imagenet jittor 157953

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-wiki-gpt-torch-157939"></a>

### PyTorch — cuda wiki gpt torch 157939

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-wiki-gpt-jittor-157940"></a>

### Jittor — cuda wiki gpt jittor 157940

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-wiki-gpt-jittor-157945"></a>

### Jittor — cuda wiki gpt jittor 157945

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-wiki-gpt-jittor-157950"></a>

### Jittor — cuda wiki gpt jittor 157950

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-wiki-gpt-jittor-157976"></a>

### Jittor — cuda wiki gpt jittor 157976

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-textgen-torch-157987"></a>

### PyTorch — cuda pinned textgen torch 157987

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-textgen-jittor-157987"></a>

### Jittor — cuda pinned textgen jittor 157987

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-textgen-bin-jittor-157971"></a>

### Jittor — cuda pinned textgen bin jittor 157971

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-hf-autotp-jittor-157979-r0"></a>

### Jittor — cuda pinned hf autotp jittor 157979 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-hf-autotp-jittor-157979-r1"></a>

### Jittor — cuda pinned hf autotp jittor 157979 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-custom-157978-r1"></a>

### Jittor — cuda pinned tp custom 157978 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-tp-custom-157978-r0"></a>

### Jittor — cuda pinned tp custom 157978 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-hello-157984"></a>

### Jittor — cuda pinned hello 157984

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-offload-157984"></a>

### Jittor — cuda pinned offload 157984

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-sft-158014"></a>

### Jittor — cuda pinned sft 158014

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-sft-158019"></a>

### Jittor — cuda pinned sft 158019

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-native-sft-158035"></a>

### PyTorch — cuda pinned native sft 158035

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-resume-sft-158034"></a>

### Jittor — cuda pinned resume sft 158034

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-resume-native-sft-158037"></a>

### PyTorch — cuda pinned resume native sft 158037

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-chat-158014"></a>

### Jittor — cuda pinned chat 158014

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-chat-158025"></a>

### Jittor — cuda pinned chat 158025

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-dpo-158015"></a>

### Jittor — cuda pinned dpo 158015

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-dpo-158026"></a>

### Jittor — cuda pinned dpo 158026

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-reward-158015"></a>

### Jittor — cuda pinned reward 158015

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-reward-158026"></a>

### Jittor — cuda pinned reward 158026

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-rlhf-158015"></a>

### Jittor — cuda pinned rlhf 158015

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-rlhf-158027"></a>

### Jittor — cuda pinned rlhf 158027

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-pinned-tp-basic-157978-r0"></a>

### Jittor — cuda pinned tp basic 157978 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 124 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-basic-157978-r1"></a>

### Jittor — cuda pinned tp basic 157978 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 124 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-basic-158016-r0"></a>

### Jittor — cuda pinned tp basic 158016 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 124 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-basic-158016-r1"></a>

### Jittor — cuda pinned tp basic 158016 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 124 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-equiv-157979-r0"></a>

### Jittor — cuda pinned tp equiv 157979 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 124 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-equiv-157979-r1"></a>

### Jittor — cuda pinned tp equiv 157979 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 0 | 0 | 0 | 124 |

Device: Not recorded; cuda

Versions: Not recorded

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-equiv-158016-r0"></a>

### Jittor — cuda pinned tp equiv 158016 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-equiv-158016-r1"></a>

### Jittor — cuda pinned tp equiv 158016 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pinned-tp-single-158038-r0"></a>

### Jittor — cuda pinned tp single 158038 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-reference-native-chat-158035"></a>

### PyTorch — cuda reference native chat 158035

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-reference-native-dpo-158036"></a>

### PyTorch — cuda reference native dpo 158036

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-reference-native-reward-158036"></a>

### PyTorch — cuda reference native reward 158036

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-reference-native-rlhf-158043"></a>

### PyTorch — cuda reference native rlhf 158043

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-torch-full-157836"></a>

### PyTorch — cuda asr 456 torch full 157836

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-smoke-157837"></a>

### Jittor — cuda asr 456 jittor smoke 157837

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-asr-456-torch-smoke-157836"></a>

### PyTorch — cuda asr 456 torch smoke 157836

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-smoke-157845"></a>

### Jittor — cuda asr 456 jittor smoke 157845

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-smoke-157949"></a>

### Jittor — cuda asr 456 jittor smoke 157949

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part0-157933"></a>

### Jittor — cuda asr 456 jittor part0 157933

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part1-157934"></a>

### Jittor — cuda asr 456 jittor part1 157934

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part2-157935"></a>

### Jittor — cuda asr 456 jittor part2 157935

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part3-157936"></a>

### Jittor — cuda asr 456 jittor part3 157936

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part0-157954"></a>

### Jittor — cuda asr 456 jittor part0 157954

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part1-157955"></a>

### Jittor — cuda asr 456 jittor part1 157955

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part2-157956"></a>

### Jittor — cuda asr 456 jittor part2 157956

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part3-157957"></a>

### Jittor — cuda asr 456 jittor part3 157957

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-torch-mismatch-158046"></a>

### PyTorch — cuda asr 456 torch mismatch 158046

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-mismatch-158047"></a>

### Jittor — cuda asr 456 jittor mismatch 158047

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-asr-456-jittor-part0-158023"></a>

### Jittor — cuda asr 456 jittor part0 158023

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin0-torch-158053"></a>

### PyTorch — cuda grad pin0 torch 158053

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin0-jittor-158053"></a>

### Jittor — cuda grad pin0 jittor 158053

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-grad-pin1-torch-158053"></a>

### PyTorch — cuda grad pin1 torch 158053

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin1-jittor-158053"></a>

### Jittor — cuda grad pin1 jittor 158053

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-root-pin0-torch-158054"></a>

### PyTorch — cuda root pin0 torch 158054

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-root-pin0-jittor-158054"></a>

### Jittor — cuda root pin0 jittor 158054

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-root-pin1-torch-158054"></a>

### PyTorch — cuda root pin1 torch 158054

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-root-pin1-jittor-158054"></a>

### Jittor — cuda root pin1 jittor 158054

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-deepcompile-pin0-torch-158055"></a>

### PyTorch — cuda deepcompile pin0 torch 158055

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-deepcompile-pin0-jittor-158055"></a>

### Jittor — cuda deepcompile pin0 jittor 158055

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-deepcompile-pin1-torch-158055"></a>

### PyTorch — cuda deepcompile pin1 torch 158055

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-deepcompile-pin1-jittor-158055"></a>

### Jittor — cuda deepcompile pin1 jittor 158055

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zenflow-benchmark-arm0-torch-158070"></a>

### PyTorch — cuda zenflow benchmark arm0 torch 158070

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-benchmark-arm0-jittor-158070"></a>

### Jittor — cuda zenflow benchmark arm0 jittor 158070

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zenflow-benchmark-arm1-torch-158070"></a>

### PyTorch — cuda zenflow benchmark arm1 torch 158070

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-benchmark-arm1-jittor-158070"></a>

### Jittor — cuda zenflow benchmark arm1 jittor 158070

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zenflow-finetuning-finetune-torch-158077"></a>

### PyTorch — cuda zenflow finetuning finetune torch 158077

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-finetuning-finetune-jittor-158078"></a>

### Jittor — cuda zenflow finetuning finetune jittor 158078

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-exact-baseline-torch-158058"></a>

### PyTorch — cuda bf16 master exact baseline torch 158058

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-exact-baseline-jittor-158058"></a>

### Jittor — cuda bf16 master exact baseline jittor 158058

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-ranked-baseline-jittor-157385"></a>

### Jittor — cuda bf16 master ranked baseline jittor 157385

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-adoption-baseline-jittor-158052"></a>

### Jittor — cuda bf16 master adoption baseline jittor 158052

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-three-steps-baseline-jittor-158063"></a>

### Jittor — cuda bf16 master three steps baseline jittor 158063

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-controlled-baseline-torch-158084"></a>

### PyTorch — cuda bf16 master controlled baseline torch 158084

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-controlled-baseline-jittor-158085"></a>

### Jittor — cuda bf16 master controlled baseline jittor 158085

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-zero-state-baseline-torch-158091"></a>

### PyTorch — cuda bf16 master zero state baseline torch 158091

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-zero-state-baseline-jittor-158093"></a>

### Jittor — cuda bf16 master zero state baseline jittor 158093

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-exact-bf16-full-torch-158058"></a>

### PyTorch — cuda bf16 master exact bf16 full torch 158058

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-exact-bf16-full-jittor-158058"></a>

### Jittor — cuda bf16 master exact bf16 full jittor 158058

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-ranked-bf16-full-jittor-157385"></a>

### Jittor — cuda bf16 master ranked bf16 full jittor 157385

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-adoption-bf16-full-jittor-158052"></a>

### Jittor — cuda bf16 master adoption bf16 full jittor 158052

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-bf16-master-three-steps-bf16-full-jittor-158063"></a>

### Jittor — cuda bf16 master three steps bf16 full jittor 158063

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-controlled-bf16-full-torch-158084"></a>

### PyTorch — cuda bf16 master controlled bf16 full torch 158084

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-controlled-bf16-full-jittor-158085"></a>

### Jittor — cuda bf16 master controlled bf16 full jittor 158085

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-zero-state-bf16-full-torch-158091"></a>

### PyTorch — cuda bf16 master zero state bf16 full torch 158091

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-zero-state-bf16-full-jittor-158093"></a>

### Jittor — cuda bf16 master zero state bf16 full jittor 158093

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-vit-random-ltd-torch-158065"></a>

### PyTorch — cuda vit random ltd torch 158065

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-vit-random-ltd-jittor-158066"></a>

### Jittor — cuda vit random ltd jittor 158066

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-vit-random-ltd-jittor-158067"></a>

### Jittor — cuda vit random ltd jittor 158067

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-vit-random-ltd-jittor-158073"></a>

### Jittor — cuda vit random ltd jittor 158073

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-vit-random-ltd-jittor-158083"></a>

### Jittor — cuda vit random ltd jittor 158083

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-vit-random-ltd-jittor-158086"></a>

### Jittor — cuda vit random ltd jittor 158086

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-deepcompile-jittor-192745-192746"></a>

### Jittor — cuda deepcompile jittor 192745 192746

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-vit-random-ltd-jittor-158097"></a>

### Jittor — cuda vit random ltd jittor 158097

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 0 | 1 | 0 | 0 | 1 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Failed/skipped nodes: ["test_selected_example.py::test_original_script"]

<a id="execution-cuda-zenflow-benchmark-arm0-torch-161610"></a>

### PyTorch — cuda zenflow benchmark arm0 torch 161610

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-benchmark-arm0-jittor-161610"></a>

### Jittor — cuda zenflow benchmark arm0 jittor 161610

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-benchmark-arm1-torch-161610"></a>

### PyTorch — cuda zenflow benchmark arm1 torch 161610

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-benchmark-arm1-jittor-161610"></a>

### Jittor — cuda zenflow benchmark arm1 jittor 161610

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-plain-torch-159473"></a>

### PyTorch — cuda cifar plain torch 159473

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-plain-jittor-159474"></a>

### Jittor — cuda cifar plain jittor 159474

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-moe-torch-159489"></a>

### PyTorch — cuda cifar moe torch 159489

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cifar-moe-jittor-159490"></a>

### Jittor — cuda cifar moe jittor 159490

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sst2-torch-159475"></a>

### PyTorch — cuda sst2 torch 159475

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sst2-jittor-159476"></a>

### Jittor — cuda sst2 jittor 159476

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-squad-torch-159486"></a>

### PyTorch — cuda squad torch 159486

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-squad-jittor-159487"></a>

### Jittor — cuda squad jittor 159487

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-wiki-gpt-torch-159479"></a>

### PyTorch — cuda wiki gpt torch 159479

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-wiki-gpt-jittor-159488"></a>

### Jittor — cuda wiki gpt jittor 159488

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gan-torch-159510"></a>

### PyTorch — cuda gan torch 159510

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gan-jittor-159511"></a>

### Jittor — cuda gan jittor 159511

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-dynamic-batch-torch-159512"></a>

### PyTorch — cuda dynamic batch torch 159512

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-dynamic-batch-jittor-159513"></a>

### Jittor — cuda dynamic batch jittor 159513

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin0-torch-161123"></a>

### PyTorch — cuda grad pin0 torch 161123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin0-jittor-161123"></a>

### Jittor — cuda grad pin0 jittor 161123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin1-torch-161123"></a>

### PyTorch — cuda grad pin1 torch 161123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-grad-pin1-jittor-161123"></a>

### Jittor — cuda grad pin1 jittor 161123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-model-pin0-torch-161195"></a>

### PyTorch — cuda model pin0 torch 161195

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-model-pin0-jittor-161195"></a>

### Jittor — cuda model pin0 jittor 161195

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-model-pin1-torch-161195"></a>

### PyTorch — cuda model pin1 torch 161195

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-model-pin1-jittor-161195"></a>

### Jittor — cuda model pin1 jittor 161195

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-activation-pin0-torch-161192"></a>

### PyTorch — cuda activation pin0 torch 161192

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-activation-pin0-jittor-161192"></a>

### Jittor — cuda activation pin0 jittor 161192

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-activation-pin1-torch-161192"></a>

### PyTorch — cuda activation pin1 torch 161192

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-activation-pin1-jittor-161192"></a>

### Jittor — cuda activation pin1 jittor 161192

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step1-supervised-finetuning-torch-176407"></a>

### PyTorch — cuda chat step1 supervised finetuning torch 176407

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step1-supervised-finetuning-jittor-176407"></a>

### Jittor — cuda chat step1 supervised finetuning jittor 176407

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step2-dpo-finetuning-torch-177906"></a>

### PyTorch — cuda chat step2 dpo finetuning torch 177906

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step2-dpo-finetuning-jittor-177906"></a>

### Jittor — cuda chat step2 dpo finetuning jittor 177906

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step2-reward-model-finetuning-torch-177907"></a>

### PyTorch — cuda chat step2 reward model finetuning torch 177907

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step2-reward-model-finetuning-jittor-177907"></a>

### Jittor — cuda chat step2 reward model finetuning jittor 177907

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step3-rlhf-finetuning-torch-177909"></a>

### PyTorch — cuda chat step3 rlhf finetuning torch 177909

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-step3-rlhf-finetuning-jittor-177909"></a>

### Jittor — cuda chat step3 rlhf finetuning jittor 177909

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-visualchat-training-torch-177980"></a>

### PyTorch — cuda visualchat training torch 177980

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-visualchat-training-jittor-178246"></a>

### Jittor — cuda visualchat training jittor 178246

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-visualchat-eval-torch-178273"></a>

### PyTorch — cuda visualchat eval torch 178273

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-visualchat-eval-jittor-178259"></a>

### Jittor — cuda visualchat eval jittor 178259

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-visualchat-chat-torch-178274"></a>

### PyTorch — cuda visualchat chat torch 178274

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-visualchat-chat-jittor-178269"></a>

### Jittor — cuda visualchat chat jittor 178269

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-jittor-complete-178341-r0"></a>

### Jittor — cuda comm jittor complete 178341 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-jittor-complete-178341-r1"></a>

### Jittor — cuda comm jittor complete 178341 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-torch-complete-178341-r0"></a>

### PyTorch — cuda comm torch complete 178341 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-comm-torch-complete-178341-r1"></a>

### PyTorch — cuda comm torch complete 178341 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-fill-mask-bert-jittor-178398"></a>

### Jittor — cuda fill mask bert jittor 178398

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-fill-mask-bert-torch-178398"></a>

### PyTorch — cuda fill mask bert torch 178398

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-fill-mask-roberta-jittor-178398"></a>

### Jittor — cuda fill mask roberta jittor 178398

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-fill-mask-roberta-torch-178398"></a>

### PyTorch — cuda fill mask roberta torch 178398

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-fill-mask-electra-jittor-178414"></a>

### Jittor — cuda fill mask electra jittor 178414

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-fill-mask-electra-torch-178414"></a>

### PyTorch — cuda fill mask electra torch 178414

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-access-load-torch-178465"></a>

### PyTorch — cuda file access load torch 178465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-access-load-jittor-178465"></a>

### Jittor — cuda file access load jittor 178465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-access-store-torch-178465"></a>

### PyTorch — cuda file access store torch 178465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-file-access-store-jittor-178465"></a>

### Jittor — cuda file access store jittor 178465

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-pageable-torch-178481"></a>

### PyTorch — cuda h2d pageable torch 178481

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-pageable-jittor-178481"></a>

### Jittor — cuda h2d pageable jittor 178481

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-torch-torch-178481"></a>

### PyTorch — cuda h2d torch torch 178481

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-torch-jittor-178481"></a>

### Jittor — cuda h2d torch jittor 178481

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-native-unregistered-torch-178511"></a>

### PyTorch — cuda h2d native unregistered torch 178511

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-native-unregistered-jittor-178511"></a>

### Jittor — cuda h2d native unregistered jittor 178511

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-native-registered-torch-178511"></a>

### PyTorch — cuda h2d native registered torch 178511

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-h2d-native-registered-jittor-178511"></a>

### Jittor — cuda h2d native registered jittor 178511

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-expert-parallel-torch-179587-r0"></a>

### PyTorch — cuda expert parallel torch 179587 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-expert-parallel-torch-179587-r1"></a>

### PyTorch — cuda expert parallel torch 179587 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"deepspeed": "0.19.7", "torch_api": "2.11.0+cu128"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-expert-parallel-jittor-179587-r0"></a>

### Jittor — cuda expert parallel jittor 179587 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-expert-parallel-jittor-179587-r1"></a>

### Jittor — cuda expert parallel jittor 179587 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-deepnvme-ds-io-jittor-179682"></a>

### Jittor — cuda deepnvme ds io jittor 179682

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-training-autotuning-jittor-180408"></a>

### Jittor — cuda training autotuning jittor 180408

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-hello-cpu-adam-jittor-184994"></a>

### Jittor — cuda hello cpu adam jittor 184994

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-superoffload-jittor-185001"></a>

### Jittor — cuda superoffload jittor 185001

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-jittor-tp2-185003-r0"></a>

### Jittor — cuda bf16 master jittor tp2 185003 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-jittor-tp2-185003-r1"></a>

### Jittor — cuda bf16 master jittor tp2 185003 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-training-opsd-jittor-185014"></a>

### Jittor — cuda training opsd jittor 185014

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-benchmarks-opsd-jittor-185032"></a>

### Jittor — cuda benchmarks opsd jittor 185032

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-optim-states-jittor-185040"></a>

### Jittor — cuda offload states optim states jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-hp-params-jittor-185040"></a>

### Jittor — cuda offload states hp params jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-lp-params-jittor-185040"></a>

### Jittor — cuda offload states lp params jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-lp-grads-jittor-185040"></a>

### Jittor — cuda offload states lp grads jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-contiguous-grad-buffer-jittor-185040"></a>

### Jittor — cuda offload states contiguous grad buffer jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-fp16-jittor-185040"></a>

### Jittor — cuda offload states fp16 jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-fp32-jittor-185040"></a>

### Jittor — cuda offload states fp32 jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-pin-jittor-185040"></a>

### Jittor — cuda offload states pin jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-nonblocking-jittor-185040"></a>

### Jittor — cuda offload states nonblocking jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-offload-states-pin-nonblocking-jittor-185040"></a>

### Jittor — cuda offload states pin nonblocking jittor 185040

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-custom-patterns-jittor-185075-r0"></a>

### Jittor — cuda autotp custom patterns jittor 185075 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-custom-patterns-jittor-185075-r1"></a>

### Jittor — cuda autotp custom patterns jittor 185075 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-basic-jittor-185082-r0"></a>

### Jittor — cuda autotp basic jittor 185082 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-basic-jittor-185082-r1"></a>

### Jittor — cuda autotp basic jittor 185082 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-memory-config-jittor-185082-r0"></a>

### Jittor — cuda autotp memory config jittor 185082 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-memory-config-jittor-185082-r1"></a>

### Jittor — cuda autotp memory config jittor 185082 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-memory-traditional-jittor-185082-r0"></a>

### Jittor — cuda autotp memory traditional jittor 185082 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-autotp-memory-traditional-jittor-185082-r1"></a>

### Jittor — cuda autotp memory traditional jittor 185082 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-zenflow-finetuning-jittor-185088"></a>

### Jittor — cuda zenflow finetuning jittor 185088

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-zenflow-finetuning-jittor-12373"></a>

### Jittor — ascend zenflow finetuning jittor 12373

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pipeline-parallelism-jittor-185107-r0"></a>

### Jittor — cuda pipeline parallelism jittor 185107 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-pipeline-parallelism-jittor-185107-r1"></a>

### Jittor — cuda pipeline parallelism jittor 185107 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-jittor-tp2-185129-r0"></a>

### Jittor — cuda bf16 master jittor tp2 185129 r0

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-bf16-master-jittor-tp2-185129-r1"></a>

### Jittor — cuda bf16 master jittor tp2 185129 r1

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-rac-jittor-185144"></a>

### Jittor — cuda rac jittor 185144

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-stable-diffusion-training-jittor-185145"></a>

### Jittor — cuda stable diffusion training jittor 185145

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-cpu-pin-jittor-185156"></a>

### Jittor — cuda cpu pin jittor 185156

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-imagenet-jittor-185164"></a>

### Jittor — cuda imagenet jittor 185164

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-gpt-bench-jittor-185169"></a>

### Jittor — cuda gpt bench jittor 185169

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-root-pin0-jittor-185194"></a>

### Jittor — cuda root pin0 jittor 185194

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-root-pin1-jittor-185192"></a>

### Jittor — cuda root pin1 jittor 185192

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-deepspeedometer-jittor-185217"></a>

### Jittor — cuda deepspeedometer jittor 185217

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-sft-jittor-185236"></a>

### Jittor — cuda chat sft jittor 185236

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-dpo-jittor-185237"></a>

### Jittor — cuda chat dpo jittor 185237

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-reward-jittor-185238"></a>

### Jittor — cuda chat reward jittor 185238

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-chat-rlhf-jittor-185239"></a>

### Jittor — cuda chat rlhf jittor 185239

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-text2text-torch-12449"></a>

### PyTorch — ascend text2text torch 12449

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-text2text-jittor-12449"></a>

### Jittor — ascend text2text jittor 12449

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-translation-torch-12450"></a>

### PyTorch — ascend translation torch 12450

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-translation-jittor-12450"></a>

### Jittor — ascend translation jittor 12450

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-fill-mask-torch-12451"></a>

### PyTorch — ascend fill mask torch 12451

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-fill-mask-jittor-12451"></a>

### Jittor — ascend fill mask jittor 12451

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-asr-torch-12452"></a>

### PyTorch — ascend asr torch 12452

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-asr-jittor-12452"></a>

### Jittor — ascend asr jittor 12452

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-text-generation-torch-12460"></a>

### PyTorch — ascend text generation torch 12460

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-text-generation-jittor-12460"></a>

### Jittor — ascend text generation jittor 12460

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-zero-inference-torch-12461"></a>

### PyTorch — ascend zero inference torch 12461

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-zero-inference-jittor-12461"></a>

### Jittor — ascend zero inference jittor 12461

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-hello-deepspeed-torch-12462"></a>

### PyTorch — ascend hello deepspeed torch 12462

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"deepspeed": "0.19.7", "torch": "2.7.1+cpu", "torch_npu": "2.7.1.post4"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-hello-deepspeed-jittor-12462"></a>

### Jittor — ascend hello deepspeed jittor 12462

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-communication-11970"></a>

### Jittor — ascend historical benchmarks communication 11970

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-inference-11961"></a>

### Jittor — ascend historical benchmarks inference 11961

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-opsd-11918"></a>

### Jittor — ascend historical benchmarks opsd 11918

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-pin-memory-10963"></a>

### Jittor — ascend historical benchmarks pin memory 10963

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-pin-memory-activation-offload-11949"></a>

### Jittor — ascend historical benchmarks pin memory activation offload 11949

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-pin-memory-cpu-pin-11957"></a>

### Jittor — ascend historical benchmarks pin memory cpu pin 11957

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-pin-memory-grad-offload-11958"></a>

### Jittor — ascend historical benchmarks pin memory grad offload 11958

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-pin-memory-h2d-d2h-11960"></a>

### Jittor — ascend historical benchmarks pin memory h2d d2h 11960

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-benchmarks-pin-memory-model-tensor-offload-11959"></a>

### Jittor — ascend historical benchmarks pin memory model tensor offload 11959

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-deepnvme-file-access-11953"></a>

### Jittor — ascend historical deepnvme file access 11953

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-deepnvme-model-checkpoint-12238"></a>

### Jittor — ascend historical deepnvme model checkpoint 12238

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-bingbertsquad-11964"></a>

### Jittor — ascend historical training BingBertSquad 11964

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-autotp-equivalence-10704"></a>

### Jittor — ascend historical training autotp equivalence 10704

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-bf16-master-weight-11967"></a>

### Jittor — ascend historical training bf16 master weight 11967

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-cifar-11980"></a>

### Jittor — ascend historical training cifar 11980

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-data-efficiency-gpt-finetuning-10231"></a>

### Jittor — ascend historical training data efficiency gpt finetuning 10231

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-data-efficiency-variable-batch-size-and-lr-11965"></a>

### Jittor — ascend historical training data efficiency variable batch size and lr 11965

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-expert-parallel-11977"></a>

### Jittor — ascend historical training expert parallel 11977

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-gan-11968"></a>

### Jittor — ascend historical training gan 11968

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-imagenet-11992"></a>

### Jittor — ascend historical training imagenet 11992

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-offload-states-11974"></a>

### Jittor — ascend historical training offload states 11974

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-opsd-11919"></a>

### Jittor — ascend historical training opsd 11919

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-pipeline-parallelism-11966"></a>

### Jittor — ascend historical training pipeline parallelism 11966

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-tensor-parallel-basic-example-11990"></a>

### Jittor — ascend historical training tensor parallel basic example 11990

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-training-tensor-parallel-custom-patterns-11991"></a>

### Jittor — ascend historical training tensor parallel custom patterns 11991

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-historical-compression-reasoning-aware-compression-11962"></a>

### Jittor — ascend historical compression reasoning aware compression 11962

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "oracle_torch": "2.7.1+cpu", "oracle_torch_npu": "2.7.1.post4", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-chat-inference-jittor-9125"></a>

### Jittor — ascend chat inference jittor 9125

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-autotuning-jittor-8837"></a>

### Jittor — ascend autotuning jittor 8837

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Huawei IT21HMDC_Bin6 (1 NPU, cscg-hw01); ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-vit-random-ltd-jittor-9076"></a>

### Jittor — ascend vit random ltd jittor 9076

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-deepspeed-finetune-demo-jittor-9033"></a>

### Jittor — ascend deepspeed finetune demo jittor 9033

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-hf-autotp-jittor-8913"></a>

### Jittor — ascend hf autotp jittor 8913

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-bing-bert-jittor-9142"></a>

### Jittor — ascend bing bert jittor 9142

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Huawei IT21HMDC_Bin6 (1 NPU, cscg-hw01); ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-domino-jittor-198793"></a>

### Jittor — cuda domino jittor 198793

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-history-migration-jittor-198630"></a>

### Jittor — cuda history migration jittor 198630

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 13 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-cuda-sglang-cpu-offload-jittor-198600"></a>

### Jittor — cuda sglang cpu offload jittor 198600

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: NVIDIA GeForce RTX 4090; cuda

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2", "torch_api": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-chat-sft-current-20261123"></a>

### Jittor — ascend chat sft current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-chat-dpo-current-20261123"></a>

### Jittor — ascend chat dpo current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-chat-reward-current-20261123"></a>

### Jittor — ascend chat reward current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-chat-rlhf-current-20261124"></a>

### Jittor — ascend chat rlhf current 20261124

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-bing-glue-current-20261123"></a>

### Jittor — ascend bing glue current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-zenflow-benchmark-current-20261123"></a>

### Jittor — ascend zenflow benchmark current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-stable-diffusion-current-20261123"></a>

### Jittor — ascend stable diffusion current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-ds-io-current-20261123"></a>

### Jittor — ascend ds io current 20261123

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-chat-end-to-end-current-20261124"></a>

### Jittor — ascend chat end to end current 20261124

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-stable-diffusion-training-jittor-13056"></a>

### Jittor — ascend stable diffusion training jittor 13056

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-visualchat-training-jittor-14321"></a>

### Jittor — ascend visualchat training jittor 14321

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-visualchat-chat-jittor-14330"></a>

### Jittor — ascend visualchat chat jittor 14330

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-visualchat-eval-jittor-14332"></a>

### Jittor — ascend visualchat eval jittor 14332

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-deepspeedometer-jittor-14339"></a>

### Jittor — ascend deepspeedometer jittor 14339

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 1 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

<a id="execution-ascend-vllm-evals-jittor-14555"></a>

### Jittor — ascend vllm evals jittor 14555

| Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code |
|---|---|---|---|---|
| 2 | 0 | 0 | 0 | 0 |

Device: Ascend 910B3; ascend

Versions: {"compat": "2.0.2", "deepspeed": "0.19.7", "integration": "2.0.0.dev1", "jittor": "2.0.2"}

Upstream source: f5af15c2b4da10411e340850c00ba0cb5b14fd87

Reproduction and acceptance: [testing](testing.en.md). Source hashes and raw-log references: [maintenance record format](../support/README.en.md).
