# Validation records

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
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned hello 157984](#execution-cuda-pinned-hello-157984) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/HelloDeepSpeed` | {"models": ["Tiny RoBERTa MLM (1 layer, 2 heads, hidden 32, feed-forward 64)"], "parameters": {"dtype": "bf16", "input": "Pinned WikiText-2-v1 train split (36,718 rows); batch 2; max sequence 16; 2 updates plus checkpoint resume. Fixed token batches for paired L2/L3 numerical trajectory."}} | On the current package pin: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Earlier configuration only: Native PyTorch with the same DeepSpeed and Transformers versions, source script, WikiText-2 data, initial weights and fixed token batches.; BF16: forward atol=0.001, rtol=0.01; loss atol=0, rtol=0.01; gradients atol=0.004, rtol=0.01; parameter steps atol=0.0005, rtol=0.01; FP32 masters atol=0.0003, rtol=0.01; Adam states atol=0.0002, rtol=0.01. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_hello_real_jittor_155509. Verified one RTX 4090, BF16 ZeRO-1 CPU-offload, tiny tokenizer and one-layer model; other sizes, dtypes and multi-GPU are outside this run. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/HelloDeepSpeed` / cuda | reason: Official pinned BERT training scripts on one RTX 4090 with all 36,718 WikiText-2-v1 train rows and a small local tokenizer/model; DeepSpeed BF16 ZeRO-1 CPU offload is checked through L3 against native PyTorch.; target_level: L3; command: Original selected script with recorded arguments on the published framework, Slurm 157984.; reference_command: cd &lt;server-state>/hello-real && python tools/run_official_example.py --backend torch --device cuda --script &lt;pinned-examples>/training/HelloDeepSpeed/train_bert_ds.py --examples-root &lt;pinned-examples> --evidence &lt;server-state> --local_rank 0 --checkpoint_dir &lt;server-state> --tokenizer &lt;local-tiny-tokenizer> --num_iterations 3 --batch_size 2 --num_layers 1 --num_heads 2 --h_dim 32 --ff_dim 64 --max_seq_length 16 --dtype bf16 | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_hello_real_jittor_155509. Verified one RTX 4090, BF16 ZeRO-1 CPU-offload, tiny tokenizer and one-layer model; other sizes, dtypes and multi-GPU are outside this run.; The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-finetune-demo"></a>

## Language-model supervised fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/deepspeed_finetune_demo)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned sft 158019](#execution-cuda-pinned-sft-158019) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/deepspeed_finetune_demo` | {"models": ["Local tiny OPT causal LM (2 layers, hidden 32, 2 heads; dropout disabled for numerical parity)"], "parameters": {"dtype": "bf16", "input": "40 local Alpaca-format training records for execution; 40 repeats of the same record for fixed-input two-step numerical comparison and checkpoint resume; batch 1, max length 32."}} | Published runtime and native PyTorch ran two BF16 ZeRO-0 updates, saved and independently reloaded step_2, then reached step_3. Loss differences never exceeded 0.0004 at displayed precision. At steps 2 and 3 all 37 model tensors, 36 FP32 masters, 36 Adam first and second moments and step counts met the declared tolerances. The maximum saved model difference was 0.000122071 at both checkpoints. Jittor CUDA fallback was zero.; loss atol=0.015625 rtol=0.01; 37 model tensors and 36 FP32 masters atol=0.0005 rtol=0.01; 36 Adam first moments atol=0.001 rtol=0.01, second moments atol=0.0001 rtol=0.01; optimizer step exact. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: Published runtime and native PyTorch ran two BF16 ZeRO-0 updates, saved and independently reloaded step_2, then reached step_3. Loss differences never exceeded 0.0004 at displayed precision. At steps 2 and 3 all 37 model tensors, 36 FP32 masters, 36 Adam first and second moments and step counts met the declared tolerances. The maximum saved model difference was 0.000122071 at both checkpoints. Jittor CUDA fallback was zero. Previous configuration and comparison: cuda_sft_parity_jittor_155568. One RTX 4090, a tiny local model and locally prepared data; other model sizes, datasets, ZeRO stages and multi-GPU are outside this run. The Jittor checkpoint omits PyTorch's decoupled_weight_decay metadata field, although tested continuation is numerically valid. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/deepspeed_finetune_demo` / cuda | reason: Run the pinned unchanged supervised fine-tuning script on one RTX 4090 using a local tiny OPT and 40 Alpaca-format records; compare BF16 ZeRO-0 training and checkpoint continuation with native PyTorch on fixed identical samples.; target_level: L3; command: Original finetune_llama.py; Jittor Slurm 158019 then 158034, native PyTorch 158035 then 158037. Each restores its own step_2 checkpoint.; reference_command: python tools/run_official_example.py --backend torch --device cuda --script &lt;pinned-examples>/training/deepspeed_finetune_demo/finetune_llama.py --examples-root &lt;pinned-examples> --evidence &lt;server-state> --model_name &lt;tiny-opt-no-dropout> --dataset_name &lt;identical-alpaca-samples> --batch_size 1 --max_steps 2 --max_length 32 --save_final_checkpoint --deepspeed_config &lt;bf16-zero0-config>; resume with --resume_tag step_2 --max_steps 3 | Verified; Published Jittor 0a23c2410cf3 on CUDA: Published runtime and native PyTorch ran two BF16 ZeRO-0 updates, saved and independently reloaded step_2, then reached step_3. Loss differences never exceeded 0.0004 at displayed precision. At steps 2 and 3 all 37 model tensors, 36 FP32 masters, 36 Adam first and second moments and step counts met the declared tolerances. The maximum saved model difference was 0.000122071 at both checkpoints. Jittor CUDA fallback was zero. Previous configuration and comparison: cuda_sft_parity_jittor_155568. One RTX 4090, a tiny local model and locally prepared data; other model sizes, datasets, ZeRO stages and multi-GPU are outside this run. The Jittor checkpoint omits PyTorch's decoupled_weight_decay metadata field, although tested continuation is numerically valid.; Published runtime and native PyTorch ran two BF16 ZeRO-0 updates, saved and independently reloaded step_2, then reached step_3. Loss differences never exceeded 0.0004 at displayed precision. At steps 2 and 3 all 37 model tensors, 36 FP32 masters, 36 Adam first and second moments and step counts met the declared tolerances. The maximum saved model difference was 0.000122071 at both checkpoints. Jittor CUDA fallback was zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-text-generation"></a>

## Text-generation inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/text-generation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned textgen jittor 157987](#execution-cuda-pinned-textgen-jittor-157987) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/text-generation` | {"models": ["Locally initialized GPT-2 causal LM (28,672 parameters)"], "parameters": {"dtype": "float32", "input": "Batch 1: DeepSpeed is a machine learning framework; greedy; max_new_tokens=2; max_tokens=64. Fixed token IDs [2,3,4,5] for logits and parameter comparison."}} | Both official scripts returned identical generated text on CUDA. All 32 model tensors and generated token IDs matched exactly; the maximum FP32 logit difference was 5.96e-8. Lossless safetensors serialization of the same local GPT-2 weights was used.; Generated text and token IDs exact; FP32 logits and all 32 model parameter/buffer tensors atol=1e-4, rtol=1e-4; backward not applicable to inference. | f5af15c / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: Both official scripts returned identical generated text on CUDA. All 32 model tensors and generated token IDs matched exactly; the maximum FP32 logit difference was 5.96e-8. Lossless safetensors serialization of the same local GPT-2 weights was used. Previous configuration and comparison: cuda_textgen_original_jittor_155678. One tiny local FP32 model on one RTX 4090. Larger models, other precisions, sampling and tensor-parallel inference are outside this run. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/text-generation` / cuda | reason: Run the unchanged pinned text-generation script on one RTX 4090 with a local tiny GPT-2, then compare fixed-token logits, model tensors and generated tokens against native PyTorch.; target_level: L2; command: Original inference-test.py and fixed-input comparison, Slurm 157987 (Transformers 4.56.1).; reference_command: python tools/run_official_example.py --backend torch --device cuda --script &lt;pinned-examples>/inference/huggingface/text-generation/inference-test.py --examples-root &lt;pinned-examples> --evidence &lt;server-state> --model &lt;tiny-gpt2> --dtype float32 --max_tokens 64 --max_new_tokens 2 --greedy --batch_size 1 | Verified; Published Jittor 0a23c2410cf3 on CUDA: Both official scripts returned identical generated text on CUDA. All 32 model tensors and generated token IDs matched exactly; the maximum FP32 logit difference was 5.96e-8. Lossless safetensors serialization of the same local GPT-2 weights was used. Previous configuration and comparison: cuda_textgen_original_jittor_155678. One tiny local FP32 model on one RTX 4090. Larger models, other precisions, sampling and tensor-parallel inference are outside this run.; Both official scripts returned identical generated text on CUDA. All 32 model tensors and generated token IDs matched exactly; the maximum FP32 logit difference was 5.96e-8. Lossless safetensors serialization of the same local GPT-2 weights was used. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step1-supervised-finetuning"></a>

## Chat supervised fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step1_supervised_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned chat 158025](#execution-cuda-pinned-chat-158025) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step1_supervised_finetuning` | {"models": ["Local tiny OPT causal LM (2 layers, hidden 32, 2 heads; fixed 40-token embedding)"], "parameters": {"dtype": "bf16", "input": "64 local train and 16 local eval prompt/chosen/rejected records; phase-1 split yields 12 train and 4 eval samples; batch 1, max length 32, dropout 0, ZeRO-0."}} | On the current package pin: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Earlier configuration only: Independent native PyTorch DeepSpeed with the same unchanged official script, pinned input files and identical initial 40-token model weights.; All 37 saved model tensors finite with global max absolute error &lt;=0.02; final evaluation loss absolute difference &lt;=0.02; both runs lower evaluation loss after training. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_sft_jittor_155737. One RTX 4090, a tiny local model and generated data. Other model sizes, datasets, ZeRO stages, multi-GPU and checkpoint resume are outside this run. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step1_supervised_finetuning` / cuda | reason: Run the unchanged pinned DeepSpeed-Chat step-1 supervised fine-tuning script on one RTX 4090 with local tiny OPT and prompt/chosen/rejected data, then compare BF16 ZeRO-0 training and saved weights against native PyTorch.; target_level: L2; command: Original selected script with recorded arguments on the published framework, Slurm 158025.; reference_command: Native PyTorch original script with recorded inputs; Slurm 158035, exit 0. | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_sft_jittor_155737. One RTX 4090, a tiny local model and generated data. Other model sizes, datasets, ZeRO stages, multi-GPU and checkpoint resume are outside this run.; The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Independent native PyTorch completed the same selected task with the matching native checkpoint. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step2-dpo-finetuning"></a>

## Chat DPO preference optimization

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step2_dpo_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned dpo 158026](#execution-cuda-pinned-dpo-158026) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_dpo_finetuning` | {"models": ["Local tiny OPT causal LM (2 layers, hidden 32, 2 heads; fixed 40-token embedding)"], "parameters": {"dtype": "bf16", "input": "64 repeated train and 16 repeated eval prompt/chosen/rejected records; phase-2 split yields 26 train and 6 eval samples; batch 1, max length 32, dropout 0, ZeRO-0."}} | On the current package pin: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Earlier configuration only: Independent native PyTorch DeepSpeed with unchanged official script, identical initial model and fixed repeated chosen/rejected pairs.; All 37 saved model tensors finite with global max absolute error &lt;=0.02; final evaluation loss absolute difference &lt;=0.02. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_dpo_fixed_jittor_156345. Selected numerical claim uses repeated local pairs on one RTX 4090. A separate heterogeneous 64/16-record run completes on both backends but fails same-seed parity because DistributedSampler orders differ; its numerical result is not accepted. Other models, data, ZeRO stages and multi-GPU remain untested. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_dpo_finetuning` / cuda | reason: Run unchanged pinned DeepSpeed-Chat DPO script on one RTX 4090 with repeated local preference pairs to align sample order; compare BF16 ZeRO-0 updates and saved weights against independent native PyTorch.; target_level: L2; command: Original selected script with recorded arguments on the published framework, Slurm 158026.; reference_command: Native PyTorch original script with recorded inputs; Slurm 158036, exit 0. | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_dpo_fixed_jittor_156345. Selected numerical claim uses repeated local pairs on one RTX 4090. A separate heterogeneous 64/16-record run completes on both backends but fails same-seed parity because DistributedSampler orders differ; its numerical result is not accepted. Other models, data, ZeRO stages and multi-GPU remain untested.; The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Independent native PyTorch completed the same selected task with the matching native checkpoint. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step2-reward-model-finetuning"></a>

## Chat reward-model training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step2_reward_model_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned reward 158026](#execution-cuda-pinned-reward-158026) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_reward_model_finetuning` | {"models": ["Local tiny OPT reward model (2-layer backbone, hidden 32, 2 heads, fixed 40-token embedding; test-only deterministic value-head vector for numerical comparison)"], "parameters": {"dtype": "bf16", "input": "64 repeated train and 16 repeated eval prompt/chosen/rejected records; phase-2 split yields 26 train and 6 eval samples; batch 1, max length 32, dropout 0, ZeRO-0."}} | On the current package pin: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Earlier configuration only: Independent native PyTorch DeepSpeed with the unchanged official script and identical initial backbone; numerical run sets the new value-head weights to ((i*7)%11-5)*0.025 for i=0..31 in both runtimes via a test-only runner hook.; All 37 saved model tensors finite with global max absolute error &lt;=0.02; final chosen/rejected reward score absolute differences &lt;=0.02; final preference accuracy exactly equal. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_reward_fixed_jittor_156353. One RTX 4090, tiny local model and repeated generated preference pairs. Default randomly initialized value heads differ between runtimes, so the unmodified default runs establish script completion only; numerical parity uses an identical test-only head vector. Other models, datasets, ZeRO stages and multi-GPU remain untested. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step2_reward_model_finetuning` / cuda | reason: Run the unchanged pinned reward-model script on one RTX 4090, then compare BF16 ZeRO-0 training with identical test-only value-head initialization against native PyTorch.; target_level: L2; command: Original selected script with recorded arguments on the published framework, Slurm 158026.; reference_command: Native PyTorch original script with recorded inputs; Slurm 158036, exit 0. | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_reward_fixed_jittor_156353. One RTX 4090, tiny local model and repeated generated preference pairs. Default randomly initialized value heads differ between runtimes, so the unmodified default runs establish script completion only; numerical parity uses an identical test-only head vector. Other models, datasets, ZeRO stages and multi-GPU remain untested.; The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Independent native PyTorch completed the same selected task with the matching native checkpoint. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat-training-step3-rlhf-finetuning"></a>

## Chat RLHF training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/training/step3_rlhf_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned rlhf 158027](#execution-cuda-pinned-rlhf-158027) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step3_rlhf_finetuning` | {"models": ["Local tiny OPT actor (2-layer backbone, hidden 32, 2 heads, 40-token embedding) and prior verified tiny reward-model critic; test-only exact critic checkpoint alignment for numerical comparison"], "parameters": {"dtype": "bf16", "input": "64 repeated train and 16 repeated eval local prompt/chosen/rejected records; batch 1, generation_batches 1, PPO epochs 1, prompt 16, answer 8, actor/critic ZeRO-0, dropout 0, seed 1234."}} | On the current package pin: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Earlier configuration only: Independent native PyTorch DeepSpeed with unchanged pinned stage-3 main.py. A separate numerical run uses matching actor and critic initial tensors plus test-only greedy generation on both runtimes.; All 37 actor and 37 critic saved tensors finite; global max absolute error &lt;=0.02 for each; 26 paired batch reward-score absolute differences &lt;=0.02; both actor and critic must change from initial weights in both backends. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_rlhf_controlled_jittor_156375. One RTX 4090, tiny local model and repeated generated preference pairs. Default sampling and critic checkpoint conversion runs establish script completion; matched numerical results use an exactly aligned critic and deterministic generation via server-side test hook. Other models, datasets, ZeRO stages and multi-GPU remain untested. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/training/step3_rlhf_finetuning` / cuda | reason: Run the unchanged pinned Chat RLHF stage-3 script on one RTX 4090 and compare BF16 ZeRO-0 PPO updates against native PyTorch; align critic checkpoint and disable sampling only in a test runner for numerical comparison.; target_level: L2; command: Original selected script with recorded arguments on the published framework, Slurm 158027.; reference_command: Native PyTorch original script with recorded inputs; Slurm 158043, exit 0. | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_chat_rlhf_controlled_jittor_156375. One RTX 4090, tiny local model and repeated generated preference pairs. Default sampling and critic checkpoint conversion runs establish script completion; matched numerical results use an exactly aligned critic and deterministic generation via server-side test hook. Other models, datasets, ZeRO stages and multi-GPU remain untested.; The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Independent native PyTorch completed the same selected task with the matching native checkpoint. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-offload-states"></a>

## Training-state offload

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/offload_states)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned offload 157984](#execution-cuda-pinned-offload-157984) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/offload_states` | {"models": ["Official SimpleModel, one linear layer, hidden_dim=128 for the base run and 1024 for ten option variants"], "parameters": {"dtype": "bfloat16 base; float16 and float32 variants", "input": "Original random TensorDataset for training; fixed zero input and target for before/after offload loss probe; 3 base iterations and 2 per variant, 1 warmup."}} | On the current package pin: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Earlier configuration only: Independent native PyTorch DeepSpeed 0.19.7 executes the same unchanged pinned DeepSpeedExamples script on RTX 4090. Numerical acceptance checks preservation within each backend because independently initialized random models do not share parameter values.; Each fixed-input loss before and after offload/reload must differ by &lt;=1e-5; all original memory decrease/recovery assertions and training iterations must pass; Jittor CUDA fallback count must remain zero. | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_offload_roundtrip_jittor_156592. Selected single-GPU ZeRO-3 SimpleModel configurations and all ten available state/dtype/transfer switches. Cross-framework matched-initialization gradient and optimizer trajectories, larger models and multi-GPU offload are not claimed. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/offload_states` / cuda | reason: Run the unchanged pinned ZeRO-3 state-offload script on one RTX 4090 and verify offload/reload numerical preservation against independent native PyTorch.; target_level: L1; command: Original selected script with recorded arguments on the published framework, Slurm 157984.; reference_command: python &lt;server-test-hook-runner> --backend torch --device cuda --script training/offload_states/offload_states.py --local_rank 0 --hidden_dim 128 --nlayers 1 --iteration 3 --warmup 1 | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) Previous configuration and comparison: cuda_offload_roundtrip_jittor_156592. Selected single-GPU ZeRO-3 SimpleModel configurations and all ten available state/dtype/transfer switches. Cross-framework matched-initialization gradient and optimizer trajectories, larger models and multi-GPU offload are not claimed.; The official script stopped: ImportError: cannot import name 'verify_ninja_availability' from 'torch.utils.cpp_extension' (unknown location) |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-tensor-parallel-basic-example"></a>

## Basic tensor-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/tensor_parallel/basic_example)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned tp basic 158016 r0](#execution-cuda-pinned-tp-basic-158016-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/tensor_parallel/basic_example` | {"models": ["Locally initialized OPT (20,416 parameters)"], "parameters": {"dtype": "float32", "input": "Two ranks, TP=2, DP=1, ZeRO-2; synthetic token batch=1, sequence=8, 2 updates; config and traditional memory modes"}} | On the current package pin: Two GPU ranks did not complete within the 360 s initial limit or the 620 s warmed retry; no completed training assertion or final fallback counter was produced. Earlier configuration only: Independent native PyTorch ranks 0 and 1 completed both pinned scripts with identical small OPT weights and ZeRO-2 settings. The earlier ZeRO-0 fixed-input probe compared two losses and all 36 updated parameters; the present ZeRO-2 acceptance is L1 execution.; Not recorded | Not rec / Not rec / Not rec | Two GPU ranks did not complete within the 360 s initial limit or the 620 s warmed retry; no completed training assertion or final fallback counter was produced. A third run captured both rank stacks in the object collective of DeepSpeedEngine.broadcast_and_check. Historical progress on a different framework revision is recorded separately. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/tensor_parallel/basic_example` / cuda | reason: Both pinned AutoTP scripts with a locally initialized small OPT checkpoint; two CUDA ranks, TP=2, DP=1, ZeRO-2, FP32, two optimizer updates; memory script config and traditional modes; target_level: L1; command: Original two-rank scripts on the published pin, warmed retry in Slurm 158016.; reference_command: Identical native PyTorch commands for all three runs | Failed run; Two GPU ranks did not complete within the 360 s initial limit or the 620 s warmed retry; no completed training assertion or final fallback counter was produced. A third run captured both rank stacks in the object collective of DeepSpeedEngine.broadcast_and_check. Historical progress on a different framework revision is recorded separately.; Two GPU ranks did not complete within the 360 s initial limit or the 620 s warmed retry; no completed training assertion or final fallback counter was produced. A third run captured both rank stacks in the object collective of DeepSpeedEngine.broadcast_and_check. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-pipeline-parallelism"></a>

## Pipeline-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/pipeline_parallelism)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda cifar pipeline jittor 157498 r0](#execution-cuda-cifar-pipeline-jittor-157498-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/pipeline_parallelism` | {"models": ["Official AlexNet pipeline, real CIFAR-10 training data"], "parameters": {"pipeline_stages": 2, "ranks": 2, "stage_layer_counts": [19, 3], "steps": 2}} | Native PyTorch and a Jittor development checkout both partitioned AlexNet into 19 and 3 layers and finished two training steps on both GPUs. Final rank-reported loss agrees within each backend (5.242496 in PyTorch and 6.228235 in Jittor).; Not recorded | Not rec / Not rec / Not rec | The pinned frontend cannot import AlexNet. Development runs additionally require torchvision compatibility, optimizer support, typed constructor handling, blocking peer-to-peer communication and a grad-mode query. Initial parameters were not matched between frameworks. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/pipeline_parallelism` / cuda | reason: Compare both ranks of the two-stage AlexNet pipeline on one dual-GPU node.; target_level: L1; command: train.py -s 2 -p 2 --deepspeed --deepspeed_config ds_config.json (two CUDA ranks); reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; The pinned frontend cannot import AlexNet. Development runs additionally require torchvision compatibility, optimizer support, typed constructor handling, blocking peer-to-peer communication and a grad-mode query. Initial parameters were not matched between frameworks.; The pinned frontend cannot import AlexNet. Development runs additionally require torchvision compatibility, optimizer support, typed constructor handling, blocking peer-to-peer communication and a grad-mode query. Initial parameters were not matched between frameworks. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-cifar"></a>

## CIFAR image classification and MoE

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/cifar)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda cifar moe jittor 159490](#execution-cuda-cifar-moe-jittor-159490) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/cifar` | {"models": ["Official CIFAR classifier and two-expert top-1 MoE"], "parameters": {"data": "CIFAR-10 Python archive SHA-256 6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce", "dtype": "FP32", "epochs": 1, "input": "CIFAR-10: 50000 training and 10000 test RGB images at 32x32 across ten labels", "mode": "single GPU, ZeRO-0, ordinary or --moe --num-experts 2 --top-k 1 --ep-world-size 1"}} | Each complete run trained 3125 batches (50000 images) and evaluated 10000 images across all ten labels. Correct test predictions, Jittor candidate / PyTorch: ordinary 5023 / 4925; MoE 2707 / 2739. Separately matching all initial tensors and minibatches for four ordinary updates gave identical losses; largest absolute differences were 2.98e-8 for gradients and 7.45e-9 for updated weights.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 in FP32 with ZeRO-0. The full-epoch runs used independent initialization and data order; the separate four-step ordinary trace provides matched-input numerical comparison. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/cifar` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: training/cifar/cifar10_deepspeed.py --epochs 1 --dtype fp32 --stage 0 --deepspeed; repeat with --moe --num-experts 2 --top-k 1 --ep-world-size 1.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 in FP32 with ZeRO-0. The full-epoch runs used independent initialization and data order; the separate four-step ordinary trace provides matched-input numerical comparison.; The unchanged official script completed a full epoch and evaluation in both the ordinary classifier and two-expert top-1 MoE configurations. Jittor stayed on CUDA with zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-zero-inference"></a>

## ZeRO offloaded inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/zero_inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda zero inference jittor 157384](#execution-cuda-zero-inference-jittor-157384) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/zero_inference` | {"models": ["Local tiny OPT, two decoder layers, hidden size 32, two attention heads, vocabulary 36; safetensors checkpoint SHA-256 549580174782aa87b965130788c8aaa5e640456a442aaf788176bb22a15b97a9"], "parameters": {"dtype": "float32", "input": "One RTX 4090; ZeRO-3 CPU parameter offload, batch size 1, original Paris prompt padded to 8 tokens, three greedy generation steps. One local tokenizer supplied all prompt words; special-token IDs 0/1/2 suppressed in that configuration."}} | Independent native PyTorch on CUDA loaded the same checkpoint and tokenizer. Matched 36 CPU-resident parameter partitions exactly, prefill and two decode logit arrays (360 values, maximum absolute difference 1.1921e-7), and the three generated token IDs. FP32 atol=1e-6, rtol=1e-5. This inference-only example runs without gradients.; Not recorded | Not rec / Not rec / Not rec | Single-GPU FP32 CPU parameter offload and a tiny OPT checkpoint. NVMe, quantization, KV cache offload, mixed precision, multiple devices and larger checkpoints are outside this result. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/zero_inference` / cuda | reason: Verify the unchanged ZeRO-3 CPU parameter offload inference example with a local checkpoint on the package-pinned Jittor revision 0a23c241.; target_level: L2; command: Jittor worker of Slurm job 157384: weights.sbatch, --cpu-offload --local_rank 0 --batch-size 1 --loops 1 --prompt-len 8 --gen-len 3.; reference_command: Same pinned official script, observation probe, inputs and GPU using independent native PyTorch, job 157384. | Verified; Single-GPU FP32 CPU parameter offload and a tiny OPT checkpoint. NVMe, quantization, KV cache offload, mixed precision, multiple devices and larger checkpoints are outside this result.; Both backends completed the original program; observed logits on CUDA and all 36 parameter partitions on CPU. Jittor fallback count stayed zero. Job 157374 also exercised the original small-vocabulary tokenizer. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-applications-deepspeed-chat"></a>

## End-to-end Chat RLHF

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-applications-deepspeed-chat-inference"></a>

## Chat inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-Chat/inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda chat inference jittor 157365](#execution-cuda-chat-inference-jittor-157365) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/inference` | {"models": ["Two-layer local OPT causal LM, width 32, two attention heads, 36-token vocabulary; checkpoint SHA-256 4dee0a84281c53d81903e62cd63ee62a00a7eb2bf8e2ce70054fdeb560dbd16e"], "parameters": {"dtype": "float16", "input": "One RTX 4090; three prompts across two conversations, history cleared after the second response, two greedy tokens per response; special-token IDs 0, 1 and 2 suppressed."}} | The unchanged official interactive script and a separate probe using its get_generator() ran in independent processes on both backends. All 36 named parameter tensors and all three token sequences matched exactly. Against native CUDA PyTorch the six FP16 logit arrays (all prompt positions and vocabulary entries) had maximum absolute error 0.00024176389 with atol=1e-3 and rtol=1e-3. No registered buffers. Backward is inapplicable to this inference-only case.; Not recorded | Not rec / Not rec / Not rec | One small local checkpoint with greedy decoding. Larger trained actors, sampling, response quality and timing were outside the selected scope. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:applications/DeepSpeed-Chat/inference` / cuda | reason: Exercise multi-turn generation, clear and quit through the unchanged official chatbot with the package-pinned Jittor revision.; target_level: L2; command: Slurm job 157365, pinned.sbatch: Jittor official chatbot plus parity.py, fixed tiny OPT checkpoint; reference_command: Same inputs and official script plus parity.py using native CUDA PyTorch 2.11.0, job 157365. | Verified; One small local checkpoint with greedy decoding. Larger trained actors, sampling, response quality and timing were outside the selected scope.; Both backends returned identical transcripts. Rounds 1, 2 and 1 show the conversation history was retained, then cleared. All model parameters and measured logits were on CUDA; Jittor fallback count stayed at zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-tensor-parallel-hf-integration"></a>

## Hugging Face tensor-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/tensor_parallel/hf_integration)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned hf autotp jittor 157979 r0](#execution-cuda-pinned-hf-autotp-jittor-157979-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/tensor_parallel/hf_integration` | {"models": ["Locally initialized tiny OPT checkpoint, two layers, hidden size 32, two attention heads, vocabulary 36; model.safetensors SHA-256 549580174782aa87b965130788c8aaa5e640456a442aaf788176bb22a15b97a9"], "parameters": {"dtype": "float32", "input": "Two RTX 4090 ranks, TP=2, DP=1, ZeRO-0; one local Alpaca record, maximum length 32, per-device batch 1, two training steps, constant learning rate 1e-4, seed 42"}} | Both ranks of the unchanged Hugging Face AutoTP script completed two steps and saved the model. All 37 saved tensors matched the independent native PyTorch reference in names, shapes and dtypes; maximum absolute difference 9.984e-7. Both Jittor ranks recorded zero fallback.; Not recorded | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: Both ranks of the unchanged Hugging Face AutoTP script completed two steps and saved the model. All 37 saved tensors matched the independent native PyTorch reference in names, shapes and dtypes; maximum absolute difference 9.984e-7. Both Jittor ranks recorded zero fallback. Previous configuration and comparison: cuda_hf_autotp_jittor_157256_r0. L1 acceptance covers this tiny OPT FP32 TP=2, DP=1, ZeRO-0 two-step configuration. Per-step logits, gradients and optimizer states, checkpoint restart, larger checkpoints, mixed precision and other ZeRO or TP configurations remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/tensor_parallel/hf_integration` / cuda | reason: Unchanged pinned Hugging Face Trainer and AutoTP script, locally generated tiny OPT safetensors checkpoint and one local Alpaca sample; TP=2, DP=1, ZeRO-0, FP32, two optimizer updates; target_level: L1; command: tp_hf: Slurm 157979, ranks 0 and 1; native PyTorch reference 157256.; reference_command: Same sbatch script with independent native PyTorch worker (job 157256, ranks 0 and 1) | Verified; Published Jittor 0a23c2410cf3 on CUDA: Both ranks of the unchanged Hugging Face AutoTP script completed two steps and saved the model. All 37 saved tensors matched the independent native PyTorch reference in names, shapes and dtypes; maximum absolute difference 9.984e-7. Both Jittor ranks recorded zero fallback. Previous configuration and comparison: cuda_hf_autotp_jittor_157256_r0. L1 acceptance covers this tiny OPT FP32 TP=2, DP=1, ZeRO-0 two-step configuration. Per-step logits, gradients and optimizer states, checkpoint restart, larger checkpoints, mixed precision and other ZeRO or TP configurations remain unverified.; Both ranks of the unchanged Hugging Face AutoTP script completed two steps and saved the model. All 37 saved tensors matched the independent native PyTorch reference in names, shapes and dtypes; maximum absolute difference 9.984e-7. Both Jittor ranks recorded zero fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-expert-parallel"></a>

## MoE expert-parallel training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/expert_parallel)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-bingbertglue"></a>

## BERT GLUE fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/BingBertGlue)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda sst2 jittor 159476](#execution-cuda-sst2-jittor-159476) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/BingBertGlue` | {"models": ["Official randomly initialized BERT-base classifier; BERT cased vocabulary"], "parameters": {"batch_size": 4, "dataset_revision": "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c", "dev_sha256": "e9844b39bf1c9b9d1f0ce99a2d7bfd99041c51859e4a4cafe8a0f367c62b2b5d", "dtype": "FP32", "input": "16 SST-2 training sentences and 8 development sentences tokenized to sequence length 32", "max_sequence_length": 32, "split": "SST-2: 16 train and 8 development examples", "train_sha256": "5d7764b73e88842fa6df90c5ef5635795c768a10863a03bf03334959d605e48e", "zero_stage": 2}} | Native PyTorch and the FusedAdam integration candidate each completed all four training updates and evaluated eight real SST-2 examples. Both report accuracy 0.5; evaluation loss was 0.816431 (PyTorch) and 0.742311 (Jittor).; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with a randomly initialized BERT-base classifier and the selected small SST-2 subset. Independent initialization means the accuracy values are functional evidence, not a quality comparison. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/BingBertGlue` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: run_glue_classifier_bert_base.py --task_name sst-2 --do_train --do_eval --max_seq_length 32 --num_train_epochs 1 --train_batch_size 4 --eval_batch_size 4 --deepspeed; full per-run arguments and config in the records.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with a randomly initialized BERT-base classifier and the selected small SST-2 subset. Independent initialization means the accuracy values are functional evidence, not a quality comparison.; The unchanged official script completed all four ZeRO-2 training updates and evaluated all eight SST-2 development examples on CUDA with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bingbertsquad"></a>

## BERT question-answering fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/BingBertSquad)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda squad jittor 159487](#execution-cuda-squad-jittor-159487) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/BingBertSquad` | {"models": ["Randomly initialized two-layer BERT (hidden 64, four attention heads); official cased vocabulary"], "parameters": {"dataset": "SQuAD v1.1", "distribution": "https://rajpurkar.github.io/SQuAD-explorer/", "dtype": "FP32", "eval_questions": 8, "eval_sha256": "af323b5196f2e4464ce5f9c3503f18f61873f01232b4b8032bd1223857974e42", "input": "16 SQuAD v1.1 training questions and 8 evaluation questions at sequence length 128", "max_query_length": 32, "micro_batch": 4, "sequence_length": 128, "source_dev_sha256": "95aa6a52d5d6a735563366753ca50492a658031da74f301ac5238b03966972c9", "source_train_sha256": "3527663986b8295af4f7fcdff1ba1ff3f72d07d61a20f487cb238a6ef92fd955", "stride": 32, "train_questions": 16, "train_sha256": "ca96c7f2cb7c4f0a977b210f7e970d73496efb17cec6111a57e7495fe987a721", "zero_stage": 2}} | Both native PyTorch and the development checkout completed five mini-batches then produced predictions and finite ranked answer probabilities for all eight question IDs. Official exact match is zero for both; F1 is 4.837 and 0.0, respectively.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with a compact randomly initialized two-layer BERT. Independent initialization means task-quality and cross-framework numerical equivalence are not claimed. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/BingBertSquad` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: nvidia_run_squad_deepspeed.py --do_train --do_predict --num_train_epochs 1 --max_seq_length 128 --doc_stride 32 --train_batch_size 4 --predict_batch_size 4 --deepspeed; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with a compact randomly initialized two-layer BERT. Independent initialization means task-quality and cross-framework numerical equivalence are not claimed.; The unchanged official script completed five ZeRO-2 mini-batches and emitted finite ranked predictions for all eight evaluation question IDs on CUDA with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bing-bert"></a>

## BERT pretraining

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/bing_bert)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-imagenet"></a>

## ImageNet image classification

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/imagenet)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda imagenet jittor 157944](#execution-cuda-imagenet-jittor-157944) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/imagenet` | {"models": ["ResNet-18, random initialization"], "parameters": {"batch": 4, "dataset": "Imagenette2-160 (10 ImageNet classes), four training and two validation images per class", "epochs": 1, "seed": 817, "selected_image_manifest_sha256": "7e2dbd6f832dbfc722b588e5723399373efaa0be78e8c57beb2dae15280b00af", "source": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz", "source_sha256": "64d0c4859f35a461889e0147755a999a48b49bf38a7e0f9bd27003f10db02fe5", "train": 40, "validation": 20}} | Native PyTorch completed ten training batches and evaluated five batches, saved the checkpoint and emitted the metrics workbook. Top-1 accuracy is 10% on the 20 selected validation images.; Not recorded | Not rec / Not rec / Not rec | The pinned frontend exposes no architecture names to the official parser. A development registry and folder-dataset implementation reached engine initialization, which cannot weak-reference the native parameter type. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/imagenet` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: main.py &lt;imagenette-subset> --local_rank 0 --arch resnet18 --epochs 1 --workers 0 --batch-size 4 --seed 817 --deepspeed; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; The pinned frontend exposes no architecture names to the official parser. A development registry and folder-dataset implementation reached engine initialization, which cannot weak-reference the native parameter type.; The pinned frontend exposes no architecture names to the official parser. A development registry and folder-dataset implementation reached engine initialization, which cannot weak-reference the native parameter type. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-text2text-generation"></a>

## Text-to-text generation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/text2text-generation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda test t5 jittor 157426](#execution-cuda-test-t5-jittor-157426) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/text2text-generation` | {"models": ["google/t5-v1_1-small official pretrained checkpoint at 8a88af75516269158a3aa488d1abdfd3d5e4ee49; pytorch_model.bin SHA-256 7c9a3e998a8c74b52484f3a1ccfdcc9767972ee6b34ae7a527cdf6f972a34163"], "parameters": {"dtype": "float32", "input": "Unmodified prompt, tokenizer and generation defaults from the official test-t5.py script, world size 1, single RTX 4090, full published model weights."}} | Independent native CUDA PyTorch on the same checkpoint. All 190 named parameter tensors and 0 buffers matched exactly. All 19 generation steps matched across 610432 FP32 logits (maximum absolute difference 4.0054321e-05, atol=1e-4 and rtol=1e-3); token IDs and decoded output matched exactly. Inference-only case without backward.; Not recorded | Not rec / Not rec / Not rec | Single-GPU FP32 inference, official prompt and generation settings. Other prompts, beam configurations, precisions, tensor-parallel devices and performance remain outside scope. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/text2text-generation` / cuda | reason: Use the complete official pretrained weights, stock example and package-pinned Jittor, with per-step CUDA logits compared to independent PyTorch.; target_level: L2; command: CUDA Jittor, Slurm job 157426, official.sbatch text2text-generation/test-t5.py with the pinned model available offline; reference_command: Native PyTorch, same job 157426, script, weights and tokenizer. | Verified; Single-GPU FP32 inference, official prompt and generation settings. Other prompts, beam configurations, precisions, tensor-parallel devices and performance remain outside scope.; Official test-t5.py ran on one RTX 4090 under both backends. The measured generation logits were on CUDA and Jittor fallback was zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-translation"></a>

## Translation inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/translation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned 456 test t5 base jittor 157844](#execution-cuda-pinned-456-test-t5-base-jittor-157844) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/translation` | {"models": ["google-t5/t5-base at a9723ea7f1b39c1eae772870f3b547bf6ef7e6c1"], "parameters": {"dtype": "FP32", "input": "Unchanged original English sentence, full T5-base weights and tokenizer. Select num_beams=1 for translation_en_to_fr in the model configuration."}} | test-t5-base: 258 weight tensors, 610432 FP32 logits, max abs 1.5258789e-05. All named weights match exactly; every generated token and the final translation agree. Inference only. Logit tolerances: atol=1e-4, rtol=1e-3.; Not recorded | Not rec / Not rec / Not rec | Greedy generation on a single RTX 4090 is verified. Both PyTorch and Jittor reject the checkpoint default of four beams in the upstream DeepSpeed engine. Earlier Transformers 4.28 evidence remains recorded separately. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/translation` / cuda | target_level: L2; reason: Compare the package-pinned runtime and native PyTorch using full local checkpoints on Transformers 4.56.1.; command: CUDA jobs 157844; run test-t5-base.py with translation_en_to_fr.num_beams=1.; reference_command: Native PyTorch, same GPU allocation, Transformers version, local model, input and entry points. | Verified; Greedy generation on a single RTX 4090 is verified. Both PyTorch and Jittor reject the checkpoint default of four beams in the upstream DeepSpeed engine. Earlier Transformers 4.28 evidence remains recorded separately.; Greedy generation on a single RTX 4090 is verified. Both PyTorch and Jittor reject the checkpoint default of four beams in the upstream DeepSpeed engine. Earlier Transformers 4.28 evidence remains recorded separately. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-fill-mask"></a>

## Masked-token inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/fill-mask)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — cuda pinned 456 test bert jittor 157834](#execution-cuda-pinned-456-test-bert-jittor-157834) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/fill-mask` | {"models": ["google-bert/bert-large-cased at 06fa25dc1b6e034e91607fd67c247051ccaeff65", "FacebookAI/roberta-large at 722cf37b1afa9454edce342e7895e588b6ff1d59", "google/electra-base-generator at 36c33929c404cff6c462ab0709e2d746cd690a74"], "parameters": {"dtype": "FP32", "input": "Original BERT, RoBERTa and ELECTRA fill-mask prompts with Transformers 4.56.1 on a single RTX 4090."}} | test-bert: 394 weight tensors, 318956 FP32 logits, max abs 2.6702881e-05; test-roberta: 394 weight tensors, 854505 FP32 logits, max abs 6.8664551e-05; test-electra: 204 weight tensors, 549396 FP32 logits, max abs 4.196167e-05. All named parameters, top-five token IDs, strings and filled sequences agree. Logit tolerances: atol=1e-3, rtol=1e-3. The position_ids buffer discrepancy is recorded per model.; Not recorded | Not rec / Not rec / Not rec | All three original scripts pass on the package pin. One position_ids buffer per model has int32 in Jittor versus int64 in PyTorch. The separately recorded arange candidate fixes this dtype gap; full tensor-state equivalence is still open on the pin. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/fill-mask` / cuda | target_level: L2; reason: Compare the package-pinned runtime and native PyTorch using full local checkpoints on Transformers 4.56.1.; command: CUDA jobs 157834, 157835; run test-bert.py, test-roberta.py, test-electra.py with original arguments.; reference_command: Native PyTorch, same GPU allocation, Transformers version, local model, input and entry points. | Partially verified; All three original scripts pass on the package pin. One position_ids buffer per model has int32 in Jittor versus int64 in PyTorch. The separately recorded arange candidate fixes this dtype gap; full tensor-state equivalence is still open on the pin.; All three original scripts pass on the package pin. One position_ids buffer per model has int32 in Jittor versus int64 in PyTorch. The separately recorded arange candidate fixes this dtype gap; full tensor-state equivalence is still open on the pin. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-automatic-speech-recognition"></a>

## Speech recognition inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/automatic-speech-recognition)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda asr 456 jittor smoke 157837](#execution-cuda-asr-456-jittor-smoke-157837) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/automatic-speech-recognition` | {"models": ["facebook/wav2vec2-base-960h, full public pretrained checkpoint and tokenizer."], "parameters": {"dtype": "FP32", "input": "Complete LibriSpeech test-clean split: all 2,620 unique IDs, original transcripts and losslessly extracted 16 kHz FLAC files."}} | Transformers 4.56.1, full LibriSpeech test-clean / native PyTorch: 2620 utterances, WER 3.383673%. The CUDA storage-only candidate returned 2619 empty transcripts (WER 100%). After preserving the modern parametrization weight names on load, 2619/2620 transcripts matched PyTorch exactly; WER 3.385575%. One utterance differed by one word (CONSUMER / CONSUMEN). A separate run on that utterance isolated one differing argmax in 707 frames: R versus N at frame 465. Against native CUDA PyTorch, the experimental Jittor runtime transcribed all 2,620 utterances identically, with word error rate 3.383673% in both runs and zero fallback. First four utterances also gave the same frame-level argmax; their maximum logit difference was 0.207907. 212 of 213 parameter hashes matched; masked_spec_embed is absent from the checkpoint and is initialized by the model.; Not recorded | Not rec / Not rec / Not rec | The distributed package pin fails during construction of the legacy FloatTensor. The successful full-split comparison used a separate, unreleased Jittor source candidate at fbf990864 with two fixes. Only the first four utterances had full floating-point logits retained. One RTX 4090, FP32, inference only. The 4.56.1 test uses four consecutive 655-utterance shards on the candidates. Complete transcripts are compared; detailed logits were captured for selected utterances. These candidate fixes are not included in the downstream dependency pin. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/automatic-speech-recognition` / cuda | reason: Check the real checkpoint and full LibriSpeech test-clean data, retaining separate results for the pinned runtime and the experimental fix.; target_level: L1; command: Official test-wav2vec2.py; fixed runtime 157837; separate source candidates 157933–157936 and 157954–157957; replay 158047.; reference_command: Native PyTorch on the full split 157836; single-utterance replay 158046. | Failed run; The distributed package pin fails during construction of the legacy FloatTensor. The successful full-split comparison used a separate, unreleased Jittor source candidate at fbf990864 with two fixes. Only the first four utterances had full floating-point logits retained. One RTX 4090, FP32, inference only. The 4.56.1 test uses four consecutive 655-utterance shards on the candidates. Complete transcripts are compared; detailed logits were captured for selected utterances. These candidate fixes are not included in the downstream dependency pin.; The package pin stops in the CPU/CUDA setitem during model placement on Transformers 4.56.1. Two separately fingerprinted Jittor candidates and an independent native run were compared on all 2620 real utterances. See the per-shard evidence and the single-utterance replay. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-inference-huggingface-stable-diffusion"></a>

## Stable Diffusion image generation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/huggingface/stable-diffusion)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda sd jittor 157548](#execution-cuda-sd-jittor-157548) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:inference/huggingface/stable-diffusion` | {"models": ["prompthero/openjourney at f4572661b028c732b2b97c8fbdc32fa5db3afe03"], "parameters": {"dtype": "FP16", "guidance_scale": 7.5, "prompt": "A dog on a rocket", "seed": "0xABEDABE7", "steps": 50}} | Native PyTorch produced baseline.png and deepspeed.png (512 x 512 RGB); all measured diffusion components held CUDA parameters. The triangular-mask candidate completed the original baseline image on CUDA.; Not recorded | Not rec / Not rec / Not rec | Pinned Jittor fails in the triangular mask before baseline inference. The separate candidate reaches DeepSpeed kernel injection and fails at the C++ extension interface. End-to-end numerical equivalence has not been established. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:inference/huggingface/stable-diffusion` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: test-stable-diffusion.py --name &lt;local full OpenJourney checkpoint> --prompt "A dog on a rocket"; jobs 157548, 157565 and 157736.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; Pinned Jittor fails in the triangular mask before baseline inference. The separate candidate reaches DeepSpeed kernel injection and fails at the C++ extension interface. End-to-end numerical equivalence has not been established.; Pinned Jittor fails in the triangular mask before baseline inference. The separate candidate reaches DeepSpeed kernel injection and fails at the C++ extension interface. End-to-end numerical equivalence has not been established. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-stable-diffusion"></a>

## Stable Diffusion distillation and LoRA

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/stable_diffusion)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-applications-deepspeed-visualchat-training"></a>

## VisualChat multimodal training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-VisualChat/training)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-applications-deepspeed-visualchat-chat"></a>

## VisualChat multimodal chat

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-VisualChat/chat)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-applications-deepspeed-visualchat-eval"></a>

## VisualChat multimodal evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/applications/DeepSpeed-VisualChat/eval)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-opsd"></a>

## On-policy self-distillation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/opsd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-data-efficiency-gpt-finetuning"></a>

## Data-efficient GPT fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/data_efficiency/gpt_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda wiki gpt jittor 159488](#execution-cuda-wiki-gpt-jittor-159488) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/data_efficiency/gpt_finetuning` | {"models": ["GPT-2, two layers and hidden size 32; shared initial checkpoint (1,635,744 parameters) and full GPT-2 tokenizer"], "parameters": {"batch_size": 2, "corpus": "WikiText-2; nonoverlapping selections from train", "dtype": "FP32", "evaluation_passages": 4, "evaluation_sha256": "806f3f925c08576c681ad3d20a08756bfa6edd76abed00c59c7b622b0452b2e6", "input": "16 WikiText-2 training passages and 4 evaluation passages, tokenized into length-32 blocks", "model_sha256": "eba7618e5285e4c798ef03e089dd7116c78d178351271f585f48bad3845f43b5", "seed": 928, "sequence_length": 32, "steps": 4, "train_passages": 16, "train_sha256": "7191ad3c82bd127683731c5226a469d60cc95b87bf51c60ab379ff6f05aefae8"}} | Both backends completed four training updates (256 tokens), evaluation and saving. All 33 saved tensors have matching shapes and finite values. Maximum absolute difference after training is 0.00076051. Final best perplexity was 50143.8104 (PyTorch) and 50164.9654 (development Jittor).; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with the selected tiny GPT-2 checkpoint and WikiText subset. Checkpoint formats differ and cross-runtime resume is not claimed. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/data_efficiency/gpt_finetuning` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: run_clm_no_trainer.py --max_train_steps 4 --block_size 32 --per_device_train_batch_size 2 --learning_rate 0.0001 --deepspeed; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with the selected tiny GPT-2 checkpoint and WikiText subset. Checkpoint formats differ and cross-runtime resume is not claimed.; The unchanged official script completed four updates, evaluation and model saving on CUDA. All 33 saved tensors were finite and shape-compatible; Jittor fallback remained zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-data-efficiency-vit-finetuning"></a>

## Data-efficient ViT fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/data_efficiency/vit_finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda vit random ltd jittor 158066](#execution-cuda-vit-random-ltd-jittor-158066) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/data_efficiency/vit_finetuning` | {"models": ["Pretrained timm ViT-B/16 AugReg, 224 pixel inputs; original vits16r224 entry point."], "parameters": {"batch_size": 2, "dataset": "ImageNette, ten classes", "epochs": 1, "precision": "fp32", "pretrained": true, "random_ltd": true, "seed": 817, "train": 40, "training_batches": 20, "val": 20}} | Native PyTorch ran the unchanged main_imagenet.py on an RTX 4090 with RandomLTD active for all 20 training batches, ran validation and saved 152 model tensors and 152 optimizer entries. The checkpoint records epoch 1 and validation top-1 of 10% on this small real-image subset.; Not recorded | Not rec / Not rec / Not rec | The locked Jittor source stops at timm import before training because torch.jit._overload_method is missing. Separate development runs trace further image-loading, augmentation and CUDA extension issues. The reference uses a small ImageNette subset; full ImageNet accuracy is outside this measurement. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/data_efficiency/vit_finetuning` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original main_imagenet.py --arch vits16r224 --random_ltd --epochs 1 --batch-size 2 --workers 0 --seed 817 --deepspeed; native 158065 and locked Jittor 158066.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; The locked Jittor source stops at timm import before training because torch.jit._overload_method is missing. Separate development runs trace further image-loading, augmentation and CUDA extension issues. The reference uses a small ImageNette subset; full ImageNet accuracy is outside this measurement.; The locked Jittor source stops at timm import before training because torch.jit._overload_method is missing. Separate development runs trace further image-loading, augmentation and CUDA extension issues. The reference uses a small ImageNette subset; full ImageNet accuracy is outside this measurement. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-data-efficiency-variable-batch-size-and-lr"></a>

## Variable batch-size and learning-rate training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/data_efficiency/variable_batch_size_and_lr)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda dynamic batch jittor 159513](#execution-cuda-dynamic-batch-jittor-159513) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/data_efficiency/variable_batch_size_and_lr` | {"models": ["Official variable-batch-size example model"], "parameters": {"batches_per_epoch": 13, "dtype": "FP32", "epochs": 2, "filtered": 499, "input": "1000 generated variable-length sequence samples; 499 retained by the official filter", "pipeline_stages": 0, "samples": 1000}} | Native PyTorch and the development checkout each completed 26 updates on CUDA. Both selected 499 sequences from 1000 inputs and returned a four-element CUDA float32 tensor. Final losses were 5.02844 and 5.04668.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with pipeline stages disabled. Model initialization and final weights were not matched across frameworks. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/data_efficiency/variable_batch_size_and_lr` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: variable_batch_size_and_lr_example.py --pipeline-num-stages 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with pipeline stages disabled. Model initialization and final weights were not matched across frameworks.; The unchanged official script completed two epochs and 26 CUDA updates, returning the expected four-element CUDA float32 tensor with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-bf16-master-weight"></a>

## BF16 master-weight training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/bf16_master_weight)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda bf16 master exact baseline jittor 158058](#execution-cuda-bf16-master-exact-baseline-jittor-158058) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/bf16_master_weight` | {"models": ["Official small Transformer, one block, width 32, four attention heads, vocabulary 128."], "parameters": {"controlled_microbatch": 1, "official_config_microbatch": 4, "precisions": ["FP32 master and moments", "BF16 master and moments"], "seed": 42, "sequence_length": 8, "steps": 3}} | Native PyTorch completed both original configurations with their original optimizer. In separate three-step Torch AdamW comparisons, an experimental Jittor source also completed both modes on CUDA with zero fallback. The controlled tests used 16 identical initial tensors and 6 identical input/label arrays. Maximum loss gaps were 0.010076 (FP32 masters) and 0.015625 (BF16 masters); all 16 gathered final weights had maximum absolute difference at most 0.000244141. Both backends saved FP32 masters and moments in baseline mode and BF16 masters and moments with both BF16 switches enabled; their optimizer step was exactly 3. Per-tensor moment differences are retained in the evidence.; Not recorded | Not rec / Not rec / Not rec | The original published ZeRO-3 configurations select a fused Adam extension which the locked Jittor frontend cannot load. Selecting Torch AdamW on the same pin exposes an empty external attention weight. The candidate fixes described here run with Torch AdamW and are separate from the published Jittor dependency. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/bf16_master_weight` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original train.py, configs/baseline.json and configs/bf16_full.json on RTX 4090, Slurm 158058; controlled comparisons 158084–158085 and 158091/158093.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; The original published ZeRO-3 configurations select a fused Adam extension which the locked Jittor frontend cannot load. Selecting Torch AdamW on the same pin exposes an empty external attention weight. The candidate fixes described here run with Torch AdamW and are separate from the published Jittor dependency.; The original published ZeRO-3 configurations select a fused Adam extension which the locked Jittor frontend cannot load. Selecting Torch AdamW on the same pin exposes an empty external attention weight. The candidate fixes described here run with Torch AdamW and are separate from the published Jittor dependency. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-autotp-equivalence"></a>

## Automatic tensor-parallel training comparison

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/autotp_equivalence)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda pinned tp equiv 158016 r0](#execution-cuda-pinned-tp-equiv-158016-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/autotp_equivalence` | {"models": ["Locally initialized tiny OPT checkpoint: two layers, hidden size 32, two attention heads, vocabulary 36; model.safetensors SHA-256 549580174782aa87b965130788c8aaa5e640456a442aaf788176bb22a15b97a9"], "parameters": {"dtype": "float32", "input": "One/two RTX 4090 ranks, TP=1/2, DP=1, ZeRO-0, batch=1, sequence length=8, seed=42, two optimizer updates"}} | On the published pin, the official two-step FP32 TP=1 and TP=2 scripts and compare_loss.py passed. The first Jittor loss matched exactly, and the maximum TP=1 versus TP=2 absolute difference was 2.38e-7 (relative 6.78e-8). The original PyTorch reference curves matched exactly. All three Jittor processes reported CUDA with zero fallback. This measures equivalence within each framework; cross-framework gradients were not measured.; Not recorded | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: On the published pin, the official two-step FP32 TP=1 and TP=2 scripts and compare_loss.py passed. The first Jittor loss matched exactly, and the maximum TP=1 versus TP=2 absolute difference was 2.38e-7 (relative 6.78e-8). The original PyTorch reference curves matched exactly. All three Jittor processes reported CUDA with zero fallback. This measures equivalence within each framework; cross-framework gradients were not measured. Previous configuration and comparison: cuda_autotp_equivalence_jittor_tp2_157216_r0. L1 acceptance covers the selected tiny OPT FP32 ZeRO-0 configuration at TP=1 and TP=2. Same-input cross-backend logits, gradients, parameters and optimizer trajectories, larger checkpoints, mixed precision, ZeRO stages and checkpoint restart remain unverified. Legacy pickle checkpoint loading through meta storage is not covered. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/autotp_equivalence` / cuda | reason: Unchanged pinned AutoTP equivalence script; locally generated tiny OPT safetensors checkpoint; FP32, ZeRO-0, seed 42, two training steps; compare TP=1 with TP=2; target_level: L1; command: Original train.py using TP=1 in Slurm 158038 and TP=2 in Slurm 158016; official compare_loss.py on both frameworks.; reference_command: Same two sbatch scripts with independent native PyTorch (jobs 157202 and 157216) | Verified; Published Jittor 0a23c2410cf3 on CUDA: On the published pin, the official two-step FP32 TP=1 and TP=2 scripts and compare_loss.py passed. The first Jittor loss matched exactly, and the maximum TP=1 versus TP=2 absolute difference was 2.38e-7 (relative 6.78e-8). The original PyTorch reference curves matched exactly. All three Jittor processes reported CUDA with zero fallback. This measures equivalence within each framework; cross-framework gradients were not measured. Previous configuration and comparison: cuda_autotp_equivalence_jittor_tp2_157216_r0. L1 acceptance covers the selected tiny OPT FP32 ZeRO-0 configuration at TP=1 and TP=2. Same-input cross-backend logits, gradients, parameters and optimizer trajectories, larger checkpoints, mixed precision, ZeRO stages and checkpoint restart remain unverified. Legacy pickle checkpoint loading through meta storage is not covered.; On the published pin, the official two-step FP32 TP=1 and TP=2 scripts and compare_loss.py passed. The first Jittor loss matched exactly, and the maximum TP=1 versus TP=2 absolute difference was 2.38e-7 (relative 6.78e-8). The original PyTorch reference curves matched exactly. All three Jittor processes reported CUDA with zero fallback. This measures equivalence within each framework; cross-framework gradients were not measured. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-tensor-parallel-custom-patterns"></a>

## Custom tensor-parallel patterns

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/tensor_parallel/custom_patterns)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda pinned tp custom 157978 r0](#execution-cuda-pinned-tp-custom-157978-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/tensor_parallel/custom_patterns` | {"models": ["Locally initialized tiny GPT-NeoX (one layer, hidden size 32, four heads, vocabulary 64)"], "parameters": {"dtype": "float32", "input": "Two ranks, TP=2, DP=1, ZeRO-2; local text dataset, batch=1, sequence length=16, seed=42, two optimizer updates"}} | On the current package pin: The official script stopped: TypeError: type '_Sampler' is not subscriptable Earlier configuration only: Independent native PyTorch ranks ran the same pinned original script and checkpoint with the same distributed configuration. A separate fixed-input single-GPU GPT-NeoX backward compared the same checkpoint and 16 parameter-gradient tensors: both losses were 4.2481169701 and the maximum elementwise gradient difference was 2.38e-7. The distributed L1 runs use separate random-sampler implementations, so their printed first-step losses are not a same-input numerical comparison.; Not recorded | Not rec / Not rec / Not rec | Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: TypeError: type '_Sampler' is not subscriptable Previous configuration and comparison: cuda_autotp_custom_patterns_jittor_157095_r0. L1 acceptance covers this tiny GPT-NeoX FP32 TP=2, DP=1, ZeRO-2 configuration. The fixed-input single-GPU model matched PyTorch loss and 16 parameter gradients; direct same-input distributed gradient/parameter parity, larger checkpoints, BF16/FP16, DP>1 and restart remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/tensor_parallel/custom_patterns` / cuda | reason: Pinned custom-pattern AutoTP script with a locally initialized tiny GPT-NeoX checkpoint; two CUDA ranks, TP=2, DP=1, ZeRO-2, FP32, two optimizer updates; target_level: L1; command: Original selected script with recorded arguments on the published framework, Slurm 157978.; reference_command: sbatch autotp-custom-patterns-20261105/run.sbatch with BACKEND=torch (native PyTorch, job 156992) | Failed run; Published Jittor 0a23c2410cf3 on CUDA: The official script stopped: TypeError: type '_Sampler' is not subscriptable Previous configuration and comparison: cuda_autotp_custom_patterns_jittor_157095_r0. L1 acceptance covers this tiny GPT-NeoX FP32 TP=2, DP=1, ZeRO-2 configuration. The fixed-input single-GPU model matched PyTorch loss and 16 parameter gradients; direct same-input distributed gradient/parameter parity, larger checkpoints, BF16/FP16, DP>1 and restart remain unverified.; The official script stopped: TypeError: type '_Sampler' is not subscriptable |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-superoffload"></a>

## SuperOffload model fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-SuperOffload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-deepspeed-zenflow-finetuning"></a>

## ZenFlow model fine-tuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-ZenFlow/finetuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda zenflow finetuning finetune jittor 158078](#execution-cuda-zenflow-finetuning-finetune-jittor-158078) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/finetuning` | {"models": ["Locally initialized tiny OPT (512 position slots), official ZenFlow ZeRO-2 configuration, first 64 authentic Alpaca records."], "parameters": {"batch_size": 8, "data": "tatsu-lab/alpaca at dce01c9b08f8; rows 0–63 inclusive", "epochs": 1, "max_sequence_length": 512}} | Native PyTorch completed one epoch, printed eight finite batch losses and saved ZeRO model and optimizer files under global_step2. The original configuration requests BF16 and CPU optimizer offload with ZenFlow enabled.; Not recorded | Not rec / Not rec / Not rec | The locked Jittor Torch compatibility API reports 2.0.2. DeepSpeed 0.19.7 rejects ZenFlow during initialization because it requires PyTorch 2.1 or newer. The feature remained enabled throughout. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/finetuning` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: finetune_llama.py --model_name &lt;tiny-opt-512> --batch_size 8 --lr 0.00002 --num_train_epochs 1 --deepspeed --deepspeed_config zf_config.json; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; The locked Jittor Torch compatibility API reports 2.0.2. DeepSpeed 0.19.7 rejects ZenFlow during initialization because it requires PyTorch 2.1 or newer. The feature remained enabled throughout.; The locked Jittor Torch compatibility API reports 2.0.2. DeepSpeed 0.19.7 rejects ZenFlow during initialization because it requires PyTorch 2.1 or newer. The feature remained enabled throughout. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-domino"></a>

## Domino overlapped training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-Domino)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-inference-mii-non-persistent"></a>

## MII non-persistent inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/mii/non-persistent)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-inference-mii-persistent"></a>

## MII persistent inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/mii/persistent)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-inference-sglang"></a>

## SGLang offloaded inference

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/inference/sglang)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-deepnvme-model-checkpoint"></a>

## DeepNVMe model checkpoints

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/deepnvme/model_checkpoint)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda gpt2 roundtrip jittor 157785](#execution-cuda-gpt2-roundtrip-jittor-157785) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:deepnvme/model_checkpoint` | {"models": ["openai-community/gpt2-large at 32b71b12589c2f8d625668d2335a01cac3249519"], "parameters": {"dtype": "FP32", "input": "I am good", "seed": 42, "serialization": "regular GPU torch.save with the ZIP format", "transformers": "4.56.1"}} | All 437 checkpoint entries have identical names, shapes, dtypes and per-tensor SHA-256 digests versus native PyTorch. Both runtimes reproduced every pre-save logit exactly after reloading more than 3 GB from disk. Across runtimes all 150771 logits agree (atol=1e-4, rtol=1e-3, maximum absolute difference 1.33515e-5); argmax agrees for all three positions. The inference example uses no gradients.; Not recorded | Not rec / Not rec / Not rec | Verified ordinary ZIP checkpointing with Transformers 4.56.1. Native fast/GDS writers and other model tags are outside this configuration. On Transformers 4.28 the package pin fails and the separate checkpoint-loader candidate passes; those runs are recorded separately. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:deepnvme/model_checkpoint` / cuda | target_level: L2; reason: Verify CUDA serialization and reload of a complete causal LM against native PyTorch on the identical published weights and input.; command: torch_save_load_model.py --model gpt2-large --gpu --zipfile --regular_torch_save --folder &lt;scratch>; Transformers 4.56.1, one RTX 4090, job 157785.; reference_command: Native CUDA PyTorch with identical options and Transformers 4.56.1, job 157784. | Verified; Verified ordinary ZIP checkpointing with Transformers 4.56.1. Native fast/GDS writers and other model tags are outside this configuration. On Transformers 4.28 the package pin fails and the separate checkpoint-loader candidate passes; those runs are recorded separately.; Official torch_save_load_model.py, ordinary ZIP checkpoint save and reload on one RTX 4090, package-pinned Jittor, zero CPU fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-deepnvme-file-access"></a>

## DeepNVMe tensor file access

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/deepnvme/file_access)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — cuda file load jittor 157465](#execution-cuda-file-load-jittor-157465) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:deepnvme/file_access` | {"models": ["No model. Stock Python CUDA file readers and writers."], "parameters": {"dtype": "uint8", "input": "Read a 1 MiB file containing all 256 byte values repeated 4096 times. Store the stock 1 MiB CUDA allocation to a job-local temporary file. Three iterations per original script."}} | On each of three reads, compare every byte of the resulting CUDA tensor with the deterministic file. PyTorch also wrote three files matching its live GPU tensor byte for byte. Jittor completed all reads with zero fallback.; Not recorded | Not rec / Not rec / Not rec | The package-pinned writer fails on Tensor.numpy(force=True). Node-local temporary filesystem only. Direct NVMe, asynchronous I/O, GPUDirect Storage and disk bandwidth are outside this selection. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:deepnvme/file_access` / cuda | reason: Test both ordinary Python file paths using the pinned runtime and a real GPU.; target_level: L1; command: Slurm 157465, py_load_gpu_tensor.py --input_file &lt;1 MiB fixture> --loop 3; writer reproduced without instrumentation in 157478, py_store_gpu_tensor.py --nvme_folder &lt;job-local> --mb_size 1 --loop 3.; reference_command: Native PyTorch, same scripts and options on a single RTX 4090 in 157465. | Partially verified; The package-pinned writer fails on Tensor.numpy(force=True). Node-local temporary filesystem only. Direct NVMe, asynchronous I/O, GPUDirect Storage and disk bandwidth are outside this selection.; Ordinary CUDA file read passed three byte comparisons. The original writer failed on its NumPy export. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-autotuning"></a>

## Training autotuning

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/autotuning)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-deepspeed-zenflow-benchmark"></a>

## ZenFlow training benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/DeepSpeed-ZenFlow/benchmark)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda zenflow benchmark arm1 jittor 161610](#execution-cuda-zenflow-benchmark-arm1-jittor-161610) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/benchmark` | {"models": ["Original synthetic two-layer MLP, width 128"], "parameters": {"dtype": "bfloat16", "input": "48 synthetic BF16 feature vectors of width 128 with integer labels in [0, 128), micro-batch size 1", "iteration": 12, "pin_memory_and_overlap": [[0, 0], [1, 1]], "topk_ratio": 0.1, "update_interval": 4}} | The same locked official benchmark completed under native PyTorch and Jittor for both selected configurations. Every run executed 48 steps and reported finite positive accumulation/update timings; all four processes exited successfully.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with the synthetic two-layer BF16 MLP, top-k ratio 0.1 and update interval 4. Other models, precisions, ratios, intervals and multi-GPU ZenFlow configurations remain unverified. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/DeepSpeed-ZenFlow/benchmark` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: zf_benchmark.py --hidden_dim 128 --nlayers 2 --iteration 12 --pin_memory_opts {0,1} --overlap_steps {0,1} --topk_ratios 0.1 --update_intervals 4; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with the synthetic two-layer BF16 MLP, top-k ratio 0.1 and update interval 4. Other models, precisions, ratios, intervals and multi-GPU ZenFlow configurations remain unverified.; The unchanged official benchmark completed all 48 training steps in both selected configurations: ordinary optimizer execution and pinned-memory overlapped optimizer execution. Jittor remained on CUDA with zero fallback in both runs. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-deepnvme-ds-io"></a>

## DeepNVMe storage-bandwidth benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/deepnvme/ds_io)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-evaluation-inference-human-eval"></a>

## HumanEval code-generation evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/evaluation/inference/human_eval)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-compression-reasoning-aware-compression"></a>

## Reasoning-aware model compression

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/compression/reasoning_aware_compression)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-gan"></a>

## GAN image-generation training

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/gan)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda gan jittor 159511](#execution-cuda-gan-jittor-159511) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:training/gan` | {"models": ["DCGAN with CIFAR-10"], "parameters": {"batch_size": 64, "dataset_sha256": "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce", "discriminator_channels": 8, "dtype": "FP32", "epochs": 1, "generator_channels": 8, "input": "The complete CIFAR-10 training split: 50000 RGB images at 32x32, batch size 64", "latent_size": 16}} | Native CUDA PyTorch and the frontend dataset candidate each completed the entire 50,000-image training epoch. Both generator and discriminator performed 782 updates and wrote TensorBoard events plus real and generated image grids.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with the selected compact DCGAN. Independent initialization and sample order preclude a numerical trajectory comparison. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:training/gan` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: training/gan/gan_deepspeed_train.py --dataset cifar10 --cuda --ngf 8 --ndf 8 --nz 16 --batchSize 64 --epochs 1 --deepspeed; exact arguments in the runtime records.; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with the selected compact DCGAN. Independent initialization and sample order preclude a numerical trajectory comparison.; The unchanged official GAN script completed the entire CIFAR-10 epoch: generator and discriminator each performed 782 CUDA updates and wrote event/image artifacts with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-training-deepspeed-finetune-demo-evaluate-gsm8k"></a>

## GSM8K mathematical reasoning evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/deepspeed_finetune_demo/evaluate/gsm8k)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-training-deepspeed-finetune-demo-evaluate-mmlu"></a>

## MMLU knowledge evaluation

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/training/deepspeed_finetune_demo/evaluate/mmlu)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-benchmarks-communication"></a>

## Distributed communication benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/communication)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — cuda comm jittor all reduce 157393 r0](#execution-cuda-comm-jittor-all-reduce-157393-r0) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/communication` | {"models": ["Two real CUDA ranks with rank-dependent FP32 tensors"], "parameters": {"dtype": "float32", "input": "Single-node dual RTX 4090; unchanged run_all.py; 4/8/16 elements per rank, one warmup and two timed calls per size, synchronous APIs."}} | Independent native PyTorch completed AllReduce, AllGather, Broadcast, All-to-All and point-to-point. A separate two-rank comparison gave exact agreement at all three sizes for sums, rank-ordered gathers and rank-1 broadcasts. No gradient is part of this benchmark.; Not recorded | Not rec / Not rec / Not rec | On the package-pinned Jittor revision 0a23c241, both ranks fail All-to-All (missing all_to_all_single) and point-to-point (send/recv unavailable). Those operations, asynchronous calls and throughput parity are outside accepted coverage. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/communication` / cuda | reason: Run all five official communication modes and isolate unsupported operations.; target_level: L1; command: Jittor ranks 0 and 1 of job 157393; run_all.py with --all-reduce --all-gather --broadcast together, then --all-to-all and --pt2pt separately.; reference_command: Independent native PyTorch ranks 0 and 1 of the same job and separate rank-dependent value checks. | Partially verified; On the package-pinned Jittor revision 0a23c241, both ranks fail All-to-All (missing all_to_all_single) and point-to-point (send/recv unavailable). Those operations, asynchronous calls and throughput parity are outside accepted coverage.; Three of five synchronous communication operations completed on both Jittor ranks with zero CUDA fallback. All-to-All and point-to-point failed independently. Both ranks and all outcomes are recorded. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-inference"></a>

## Transformer inference benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/inference)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda gpt bench jittor 157479](#execution-cuda-gpt-bench-jittor-157479) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/inference` | {"models": ["Locally generated tiny OPT safetensors checkpoint and tokenizer, FP32; all six asset digests are in the evidence."], "parameters": {"dtype": "FP32", "input": "Official gpt-bench.py, five trials, six new tokens per trial, single RTX 4090, DeepSpeed enabled."}} | All 36 parameter hashes agree. For the separate Jittor candidate, all five generated sequences and decoded texts matched CUDA PyTorch; maximum absolute difference 5.9604645e-08 over 1260 FP32 logits in 30 steps. Zero CUDA fallback.; Not recorded | Not rec / Not rec / Not rec | The package pin reports a missing tied lm_head.weight. The measured candidate uses a local checkpoint-loading fix. Only this small single-GPU generation configuration is covered; timing was instrumented for correctness. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/inference` / cuda | reason: Run real DeepSpeed generation and distinguish checkpoint compatibility from output parity.; target_level: L2; command: gpt-bench.py --model &lt;local OPT> --deepspeed --trials 5 --max-tokens 6 --dtype fp32; Slurm 157479 (pin), 157484 (candidate).; reference_command: Native CUDA PyTorch in Slurm 157479, identical stock benchmark and model files. | Failed run; The package pin reports a missing tied lm_head.weight. The measured candidate uses a local checkpoint-loading fix. Only this small single-GPU generation configuration is covered; timing was instrumented for correctness.; Pinned checkpoint loading fails before decoding. With the candidate framework fix the stock GPT benchmark completes five trials and tokens match PyTorch. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-inference-deepspeedometer"></a>

## Inference-service throughput and latency

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/inference/deepspeedometer)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-benchmarks-pin-memory"></a>

## ZeRO-3 pinned-memory offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda root pin0 jittor 158054](#execution-cuda-root-pin0-jittor-158054) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory` | {"models": ["Official synthetic training model, hidden size 32, 2 layers"], "parameters": {"batch": 1, "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1}} | The original wrapper and its delegated ZeRO-3 model-tensor benchmark ran in separate processes. Native PyTorch completed 3 measured CUDA steps for both pin settings, first in a device-probed run and then by invoking the wrapper directly.; Not recorded | Not rec / Not rec / Not rec | The pinned Jittor runtime reaches the DeepSpeed CPU optimizer builder but lacks torch.utils.cpp_extension.verify_ninja_availability for both pin settings. No Jittor throughput value was accepted. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original benchmarks/pin_memory/zero3_offload_bench.py --pin {0,1} --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --register 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; The pinned Jittor runtime reaches the DeepSpeed CPU optimizer builder but lacks torch.utils.cpp_extension.verify_ninja_availability for both pin settings. No Jittor throughput value was accepted.; The pinned Jittor runtime reaches the DeepSpeed CPU optimizer builder but lacks torch.utils.cpp_extension.verify_ninja_availability for both pin settings. No Jittor throughput value was accepted. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-activation-offload"></a>

## Activation offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/activation_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda activation pin1 jittor 161192](#execution-cuda-activation-pin1-jittor-161192) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/activation_offload` | {"models": ["Synthetic training model provided by the original benchmark"], "parameters": {"batch": 1, "dtype": "FP32", "hidden": 32, "input": "Synthetic activation tensor shaped [1, 8, 32] through two checkpointed feed-forward blocks", "layers": 2, "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1}} | Native PyTorch completed three measured CUDA training steps for each pin setting and emitted an independently checked benchmark record.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with the selected synthetic model. Throughput is not used as an acceptance threshold. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/activation_offload` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: bench.py --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --pin {0,1}; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with the selected synthetic model. Throughput is not used as an acceptance threshold.; The unchanged official activation-offload benchmark completed one warmup plus three measured CUDA steps for pin=0 and pin=1 using non-reentrant checkpointing, with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-grad-offload"></a>

## Gradient offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/grad_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda grad pin1 jittor 161123](#execution-cuda-grad-pin1-jittor-161123) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/grad_offload` | {"models": ["Official synthetic training model, hidden size 32, 2 layers"], "parameters": {"batch": 1, "dtype": "BF16", "input": "Synthetic token IDs shaped [1, 8] for a two-layer hidden-size-32 model", "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1}} | The original wrapper and its delegated ZeRO-3 model-tensor benchmark ran in separate processes. Native PyTorch completed 3 measured CUDA steps for both pin settings, first in a device-probed run and then by invoking the wrapper directly.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with the selected synthetic ZeRO-3 workload. Throughput is not used as an acceptance threshold. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/grad_offload` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original benchmarks/pin_memory/grad_offload/bench.py --pin {0,1} --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --register 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with the selected synthetic ZeRO-3 workload. Throughput is not used as an acceptance threshold.; The unchanged official gradient-offload wrapper completed one warmup plus three measured CUDA steps for both pageable and pinned-memory settings. Jittor fallback remained zero. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-model-tensor-offload"></a>

## Model tensor offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/model_tensor_offload)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Verified | [Jittor — cuda model pin1 jittor 161195](#execution-cuda-model-pin1-jittor-161195) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/model_tensor_offload` | {"models": ["Synthetic training model provided by the original benchmark"], "parameters": {"batch": 1, "dtype": "BF16", "hidden": 32, "input": "Synthetic token IDs shaped [1, 8] for a two-layer hidden-size-32 model", "layers": 2, "pin": [0, 1], "register": 0, "sequence_length": 8, "steps": 3, "warmup": 1, "zero_stage": 3}} | Native PyTorch completed three measured CUDA training steps for each pin setting and emitted an independently checked benchmark record.; Not recorded | Not rec / Not rec / Not rec | Validated on one NVIDIA GeForce RTX 4090 with the selected synthetic BF16 model. Throughput is not used as an acceptance threshold. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/model_tensor_offload` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: bench.py --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1 --pin {0,1} --zero-stage 3 --register 0; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Verified; Validated on one NVIDIA GeForce RTX 4090 with the selected synthetic BF16 model. Throughput is not used as an acceptance threshold.; The unchanged official ZeRO-3 model-tensor offload benchmark completed one warmup plus three measured CUDA steps for pin=0 and pin=1 with zero Jittor fallback. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-h2d-d2h"></a>

## Host-device transfer benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/h2d_d2h)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Partially verified | [Jittor — h2d torch jittor 157473](#execution-h2d-torch-jittor-157473) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/h2d_d2h` | {"models": ["No model. The original DeepSpeedExamples host-device transfer benchmark drives one GPU."], "parameters": {"arms": ["pageable", "torch", "native-unregistered", "native-registered"], "dtype": "float32", "input": "Flat 1 MiB and 4 MiB tensors, each copied in both directions.", "iterations": 3, "sizes_mib": [1, 4], "warmup": 1}} | Single RTX 4090. Native PyTorch completed all four arms with both transfer directions at 1 and 4 MiB. The PyTorch-managed pinned arm reported pinned host storage and the pageable arm reported unpinned storage on both backends.; Not recorded | Not rec / Not rec / Not rec | The Jittor native registration arms could not build/load the pin-memory operator because verify_ninja_availability is missing. The benchmark reports copy rates and pinning flags. It does not assert a per-byte round trip or establish a performance threshold. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/h2d_d2h` / cuda | target_level: L1; reason: Run all four official transfer modes on the same RTX 4090.; command: Job 157473, bench.py --arm ARM --sizes-mib 1 4 --warmup 1 --iters 3, separately for each arm.; reference_command: Same job, native PyTorch, same four arm configurations. | Partially verified; The Jittor native registration arms could not build/load the pin-memory operator because verify_ninja_availability is missing. The benchmark reports copy rates and pinning flags. It does not assert a per-byte round trip or establish a performance threshold.; Pageable and torch-managed pinned H2D/D2H arms completed at 1 and 4 MiB with zero Jittor fallback. Native registered and unregistered arms failed on the pinned framework. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-cpu-pin"></a>

## CPU memory pinning benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/cpu_pin)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations;  | Blocked | [Jittor — cuda cpu pin jittor failed 20261103](#execution-cuda-cpu-pin-jittor-failed-20261103) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/cpu_pin` | Not recorded | Not recorded; Not recorded | Not rec / Not rec / Not rec | Not recorded |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/cpu_pin` / cuda | reason: Run pinned CPU pin-memory benchmark with 1024 float32 elements on RTX 4090 host; target_level: L1; command: python tools/run_official_example.py --backend jittor --device cuda --script /home/zjx/jittor-eval-20261020/ecosystem/DeepSpeedExamples-0c6dd5ed/benchmarks/pin_memory/cpu_pin/bench.py --examples-root /home/zjx/jittor-eval-20261020/ecosystem/DeepSpeedExamples-0c6dd5ed --evidence &lt;outside-checkout> --numel 1024; reference_command: python tools/run_official_example.py --backend torch --device cuda --script /home/zjx/jittor-eval-20261020/ecosystem/DeepSpeedExamples-0c6dd5ed/benchmarks/pin_memory/cpu_pin/bench.py --examples-root /home/zjx/jittor-eval-20261020/ecosystem/DeepSpeedExamples-0c6dd5ed --evidence &lt;outside-checkout> --numel 1024 | Failed run; PyTorch native pinning completed; Jittor stopped when DeepSpeed PinMemoryBuilder requested torch.utils.cpp_extension.verify_ninja_availability. CPU pinning is a host operation within the CUDA accelerator path. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-pin-memory-deepcompile-activation"></a>

## DeepCompile activation offload benchmark

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/pin_memory/deepcompile_activation)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | 1 configurations; NVIDIA GeForce RTX 4090 | Blocked | [Jittor — cuda deepcompile pin0 jittor 158055](#execution-cuda-deepcompile-pin0-jittor-158055) | Other nodes, models and devices |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

Selected configurations:

| Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits |
|---|---|---|---|---|
| `official-examples:benchmarks/pin_memory/deepcompile_activation` | {"models": ["Official synthetic training model, hidden size 32, 2 layers"], "parameters": {"batch": 1, "pin": [0, 1], "sequence_length": 8, "steps": 3, "warmup": 1}} | Independent Jittor and PyTorch CUDA runs failed on the same CompileConfig validation before the benchmark started.; Not recorded | Not rec / Not rec / Not rec | DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch. |

| Configuration / device | Selection and commands | State / limitation |
|---|---|---|
| `official-examples:benchmarks/pin_memory/deepcompile_activation` / cuda | reason: Compare the unchanged official script on a single CUDA GPU, tracking pinned and development sources separately.; target_level: L1; command: Original benchmarks/pin_memory/deepcompile_activation/bench.py --pin {0,1} --hidden 32 --layers 2 --batch 1 --seq 8 --steps 3 --warmup 1; reference_command: Native PyTorch CUDA running the same pinned example, data and selected configuration. | Failed run; DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch.; DeepSpeedExamples supplies compile.enabled=True. Locked DeepSpeed 0.19.7 rejects this field for both pin settings, including on native PyTorch. |

Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).

<a id="official-examples-benchmarks-autosp"></a>

## Automatic sequence-parallel benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/autosp)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-benchmarks-deepcompile"></a>

## DeepCompile training benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/deepcompile)

With `deepcompile=True`, the adapter `_guard_engine` raises `NotImplementedError`; baseline configurations without DeepCompile remain unverified. [Code](../jittor_deepspeed/bootstrap.py)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-benchmarks-opsd"></a>

## Hybrid-engine rollout benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/opsd)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

<a id="official-examples-benchmarks-inference-mii"></a>

## MII inference benchmarks

[Official example](https://github.com/deepspeedai/DeepSpeedExamples/tree/0c6dd5ed1ec0f0967ae0564534ecfa6f157c6746/benchmarks/inference/mii)

| Device | Selected scope | Result | Evidence | Not covered |
|---|---|---|---|---|
| NVIDIA / CUDA | No configuration recorded | Unverified | — | Unverified |
| AMD / ROCm | No configuration recorded | Unverified | — | Unverified |
| Ascend | No configuration recorded | Unverified | — | Unverified |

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

Reproduction and acceptance: [testing](testing.en.md). Source hashes and raw-log references: [maintenance record format](../support/README.en.md).
