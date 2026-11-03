"""Discover task directories from the complete pinned DeepSpeedExamples Git tree.

Script candidates are .py/.sh/.ipynb files, not a claim that each file is a
standalone command. Helpers stay attached to their task; infrastructure and
vendored libraries are excluded. New unclassified directories fail closed.
"""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / 'upstream/examples-lock.json'
REPOSITORY = 'https://github.com/deepspeedai/DeepSpeedExamples'
# Task granularity: shared training goal, not one row per model or launch script.
TASKS = {
    'training/BingBertGlue': ('BERT GLUE 微调', 'BERT GLUE fine-tuning'),
    'training/BingBertSquad': ('BERT 问答微调', 'BERT question-answering fine-tuning'),
    'training/bing_bert': ('BERT 预训练', 'BERT pretraining'),
    'training/DeepSpeed-Domino': ('Domino 通信计算重叠训练', 'Domino overlapped training'),
    'training/DeepSpeed-SuperOffload': ('SuperOffload 大模型微调', 'SuperOffload model fine-tuning'),
    'training/DeepSpeed-ZenFlow/benchmark': ('ZenFlow 训练测速', 'ZenFlow training benchmarks'),
    'training/DeepSpeed-ZenFlow/finetuning': ('ZenFlow 大模型微调', 'ZenFlow model fine-tuning'),
    'training/HelloDeepSpeed': ('BERT 训练入门', 'Getting started with BERT training'),
    'training/autotp_equivalence': ('自动张量并行训练对比', 'Automatic tensor-parallel training comparison'),
    'training/autotuning': ('训练参数自动调优', 'Training autotuning'),
    'training/bf16_master_weight': ('BF16 主权重训练', 'BF16 master-weight training'),
    'training/cifar': ('CIFAR 图像分类与 MoE', 'CIFAR image classification and MoE'),
    'training/data_efficiency/gpt_finetuning': ('GPT 数据高效微调', 'Data-efficient GPT fine-tuning'),
    'training/data_efficiency/variable_batch_size_and_lr': ('可变批量与学习率训练', 'Variable batch-size and learning-rate training'),
    'training/data_efficiency/vit_finetuning': ('ViT 数据高效微调', 'Data-efficient ViT fine-tuning'),
    'training/deepspeed_finetune_demo': ('语言模型微调与评估', 'Language-model fine-tuning and evaluation'),
    'training/expert_parallel': ('MoE 专家并行训练', 'MoE expert-parallel training'),
    'training/gan': ('GAN 图像生成训练', 'GAN image-generation training'),
    'training/imagenet': ('ImageNet 图像分类', 'ImageNet image classification'),
    'training/offload_states': ('训练状态卸载', 'Training-state offload'),
    'training/opsd': ('在线策略自蒸馏', 'On-policy self-distillation'),
    'training/pipeline_parallelism': ('流水线并行训练', 'Pipeline-parallel training'),
    'training/stable_diffusion': ('Stable Diffusion 蒸馏与 LoRA', 'Stable Diffusion distillation and LoRA'),
    'training/tensor_parallel/basic_example': ('张量并行训练入门', 'Basic tensor-parallel training'),
    'training/tensor_parallel/custom_patterns': ('自定义张量并行模式', 'Custom tensor-parallel patterns'),
    'training/tensor_parallel/hf_integration': ('Hugging Face 张量并行训练', 'Hugging Face tensor-parallel training'),
    'inference/huggingface/automatic-speech-recognition': ('语音识别推理', 'Speech recognition inference'),
    'inference/huggingface/fill-mask': ('掩码填充推理', 'Masked-token inference'),
    'inference/huggingface/stable-diffusion': ('Stable Diffusion 图像生成', 'Stable Diffusion image generation'),
    'inference/huggingface/text-generation': ('文本生成推理', 'Text-generation inference'),
    'inference/huggingface/text2text-generation': ('文本到文本生成', 'Text-to-text generation'),
    'inference/huggingface/translation': ('机器翻译推理', 'Translation inference'),
    'inference/huggingface/zero_inference': ('ZeRO 卸载推理', 'ZeRO offloaded inference'),
    'inference/mii/non-persistent': ('MII 本地推理', 'MII non-persistent inference'),
    'inference/mii/persistent': ('MII 推理服务', 'MII persistent inference'),
    'inference/sglang': ('SGLang 卸载推理', 'SGLang offloaded inference'),
    'applications/DeepSpeed-Chat': ('Chat 端到端 RLHF', 'End-to-end Chat RLHF'),
    'applications/DeepSpeed-Chat/inference': ('Chat 对话推理', 'Chat inference'),
    'applications/DeepSpeed-Chat/training/step1_supervised_finetuning': ('Chat 监督微调', 'Chat supervised fine-tuning'),
    'applications/DeepSpeed-Chat/training/step2_dpo_finetuning': ('Chat DPO 偏好优化', 'Chat DPO preference optimization'),
    'applications/DeepSpeed-Chat/training/step2_reward_model_finetuning': ('Chat 奖励模型训练', 'Chat reward-model training'),
    'applications/DeepSpeed-Chat/training/step3_rlhf_finetuning': ('Chat RLHF 强化学习', 'Chat RLHF training'),
    'applications/DeepSpeed-VisualChat/training': ('VisualChat 多模态训练', 'VisualChat multimodal training'),
    'applications/DeepSpeed-VisualChat/chat': ('VisualChat 多模态对话', 'VisualChat multimodal chat'),
    'applications/DeepSpeed-VisualChat/eval': ('VisualChat 多模态评估', 'VisualChat multimodal evaluation'),
    'compression/reasoning_aware_compression': ('推理能力感知模型压缩', 'Reasoning-aware model compression'),
    'benchmarks/autosp': ('自动序列并行测速', 'Automatic sequence-parallel benchmarks'),
    'benchmarks/communication': ('分布式通信测速', 'Distributed communication benchmarks'),
    'benchmarks/deepcompile': ('DeepCompile 编译训练测速', 'DeepCompile training benchmarks'),
    'benchmarks/inference': ('Transformer 推理测速', 'Transformer inference benchmarks'),
    'benchmarks/inference/deepspeedometer': ('推理服务吞吐与延迟测速', 'Inference-service throughput and latency'),
    'benchmarks/inference/mii': ('MII 推理测速', 'MII inference benchmarks'),
    'benchmarks/opsd': ('混合引擎 Rollout 测速', 'Hybrid-engine rollout benchmarks'),
    'benchmarks/pin_memory': ('固定内存与卸载测速', 'Pinned-memory and offload benchmarks'),
    'deepnvme/ds_io': ('DeepNVMe 存储带宽测速', 'DeepNVMe storage-bandwidth benchmarks'),
    'deepnvme/file_access': ('DeepNVMe 张量文件读写', 'DeepNVMe tensor file access'),
    'deepnvme/model_checkpoint': ('DeepNVMe 模型保存与恢复', 'DeepNVMe model checkpoints'),
    'evaluation/inference/human_eval': ('HumanEval 代码生成评估', 'HumanEval code-generation evaluation'),
}


def git_hash(kind, data):
    return hashlib.sha1(kind.encode() + b' ' + str(len(data)).encode() + b'\0' + data).hexdigest()


def tree_hash(entries):
    tree = {}
    for entry in entries:
        path = PurePosixPath(entry['path'])
        if path.is_absolute() or '..' in path.parts or str(path) != entry['path']:
            raise ValueError('Invalid Git path')
        node = tree
        for part in path.parts[:-1]:
            node = node.setdefault(part, {})
        if path.name in node:
            raise ValueError('Duplicate Git path')
        node[path.name] = entry
    def encode(node):
        rows = []
        for name, value in node.items():
            directory = 'path' not in value
            mode = '40000' if directory else value['mode']
            oid = encode(value) if directory else value['object']
            rows.append((name.encode() + (b'/' if directory else b''), mode.encode() + b' ' + name.encode() + b'\0' + bytes.fromhex(oid)))
        return git_hash('tree', b''.join(row for _, row in sorted(rows)))
    return encode(tree)


def load_lock():
    lock = json.loads(LOCK.read_text())
    if lock['repository'] != REPOSITORY:
        raise ValueError('Unexpected examples repository')
    commit = lock['commit_object'].encode()
    if git_hash('commit', commit) != lock['commit']:
        raise ValueError('Examples commit identity changed')
    tree = tree_hash(lock['entries'])
    if not commit.startswith(('tree ' + tree + '\n').encode()):
        raise ValueError('Examples tree is incomplete or changed')
    return lock


def exclusion(path):
    p = PurePosixPath(path)
    if p.suffix not in ('.py', '.sh', '.ipynb'):
        return 'not-script'
    if p.parts[0] in ('.github', 'scripts'):
        return 'repository-infrastructure'
    if {'tests', 'test', 'dschat', 'utils', 'helper', 'pytorch_pretrained_bert', 'turing', 'nvidia', 'domino', 'rac'} & set(p.parts[:-1]):
        return 'test-or-helper-library'
    if p.name.startswith(('__', 'setup', 'install', 'download', 'extract_', 'prepare_', 'plot', 'collect_results', 'generate_conf')) or p.name in ('conftest.py', 'utils.py'):
        return 'test-setup-data-or-report-helper'
    return None


def grouped(lock):
    groups = {}
    for entry in lock['entries']:
        path = entry['path']
        if exclusion(path):
            continue
        roots = [root for root in TASKS if path.startswith(root + '/')]
        if not roots:
            raise ValueError('Unclassified official example script: ' + path)
        root = max(roots, key=len)
        groups.setdefault(root, []).append(path)
    if set(TASKS) != set(groups):
        raise ValueError('Task without script candidates: ' + str(set(TASKS) - set(groups)))
    return groups


def catalog_entries():
    lock = load_lock()
    return [dict(id='example_directory:' + path, kind='example_directory', category=path.split('/')[0],
                 source=path, url=REPOSITORY + '/tree/' + lock['commit'] + '/' + path,
                 title=TASKS[path][0], title_en=TASKS[path][1],
                 detail='DeepSpeedExamples task directory: ' + path,
                 scripts=scripts)
            for path, scripts in sorted(grouped(lock).items())]


def discover():
    return [dict(id='official-examples:' + entry['source'], title=entry['title'], title_en=entry['title_en'],
                 catalog_refs=[entry['id']], section='official', group='examples', detail=entry['detail'])
            for entry in catalog_entries()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkout', type=Path, help='Verify the full tree against an official Git checkout')
    parser.add_argument('--update', action='store_true', help='Replace the pin from checkout HEAD; review task mapping before regeneration')
    args = parser.parse_args()
    if args.update and not args.checkout:
        parser.error('--update requires --checkout')
    if args.checkout:
        def git(*parts):
            return subprocess.check_output(['git', '-C', str(args.checkout), *parts])
        remote = git('remote', 'get-url', 'origin').decode().strip()
        if remote.removesuffix('.git') not in (REPOSITORY, 'git@github.com:deepspeedai/DeepSpeedExamples'):
            raise ValueError('Checkout is not official DeepSpeedExamples')
        revision = 'HEAD' if args.update else load_lock()['commit']
        entries = []
        for line in git('ls-tree', '-rz', revision).split(b'\0'):
            if not line:
                continue
            metadata, path = line.split(b'\t', 1)
            mode, kind, oid = metadata.decode().split()
            entries.append(dict(path=path.decode(), mode=mode, type=kind, object=oid))
        actual = dict(schema_version=1, repository=REPOSITORY,
                      commit=git('rev-parse', revision).decode().strip(),
                      commit_object=git('cat-file', 'commit', revision).decode(), entries=entries)
        if args.update:
            grouped(actual)
            LOCK.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + '\n')
        elif actual != load_lock():
            raise ValueError('Checkout and locked official Git tree differ')
    entries = catalog_entries()
    print('Official example task directories:', len(entries), '; script candidates:', sum(len(e['scripts']) for e in entries))


if __name__ == '__main__':
    main()
