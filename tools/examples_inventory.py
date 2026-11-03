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
TASKS = (
    'training/BingBertGlue',
    'training/BingBertSquad',
    'training/bing_bert',
    'training/DeepSpeed-Domino',
    'training/DeepSpeed-SuperOffload',
    'training/DeepSpeed-ZenFlow/benchmark',
    'training/DeepSpeed-ZenFlow/finetuning',
    'training/HelloDeepSpeed',
    'training/autotp_equivalence',
    'training/autotuning',
    'training/bf16_master_weight',
    'training/cifar',
    'training/data_efficiency/gpt_finetuning',
    'training/data_efficiency/variable_batch_size_and_lr',
    'training/data_efficiency/vit_finetuning',
    'training/deepspeed_finetune_demo',
    'training/deepspeed_finetune_demo/evaluate/gsm8k',
    'training/deepspeed_finetune_demo/evaluate/mmlu',
    'training/expert_parallel',
    'training/gan',
    'training/imagenet',
    'training/offload_states',
    'training/opsd',
    'training/pipeline_parallelism',
    'training/stable_diffusion',
    'training/tensor_parallel/basic_example',
    'training/tensor_parallel/custom_patterns',
    'training/tensor_parallel/hf_integration',
    'inference/huggingface/automatic-speech-recognition',
    'inference/huggingface/fill-mask',
    'inference/huggingface/stable-diffusion',
    'inference/huggingface/text-generation',
    'inference/huggingface/text2text-generation',
    'inference/huggingface/translation',
    'inference/huggingface/zero_inference',
    'inference/mii/non-persistent',
    'inference/mii/persistent',
    'inference/sglang',
    'applications/DeepSpeed-Chat',
    'applications/DeepSpeed-Chat/inference',
    'applications/DeepSpeed-Chat/training/step1_supervised_finetuning',
    'applications/DeepSpeed-Chat/training/step2_dpo_finetuning',
    'applications/DeepSpeed-Chat/training/step2_reward_model_finetuning',
    'applications/DeepSpeed-Chat/training/step3_rlhf_finetuning',
    'applications/DeepSpeed-VisualChat/training',
    'applications/DeepSpeed-VisualChat/chat',
    'applications/DeepSpeed-VisualChat/eval',
    'compression/reasoning_aware_compression',
    'benchmarks/autosp',
    'benchmarks/communication',
    'benchmarks/deepcompile',
    'benchmarks/inference',
    'benchmarks/inference/deepspeedometer',
    'benchmarks/inference/mii',
    'benchmarks/opsd',
    'benchmarks/pin_memory',
    'benchmarks/pin_memory/activation_offload',
    'benchmarks/pin_memory/cpu_pin',
    'benchmarks/pin_memory/deepcompile_activation',
    'benchmarks/pin_memory/grad_offload',
    'benchmarks/pin_memory/h2d_d2h',
    'benchmarks/pin_memory/model_tensor_offload',
    'deepnvme/ds_io',
    'deepnvme/file_access',
    'deepnvme/model_checkpoint',
    'evaluation/inference/human_eval',
)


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
    if path == 'benchmarks/pin_memory/common.py':
        return 'shared-benchmark-helper'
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
    from task_sources import TASK_SOURCES
    reviewed = {source: task for task, sources in TASK_SOURCES.items() for source in sources}
    groups = {}
    for entry in lock['entries']:
        path = entry['path']
        if exclusion(path):
            continue
        roots = [root for root in TASKS if path.startswith(root + '/')]
        if not roots:
            raise ValueError('Unclassified official example script: ' + path)
        root = max(roots, key=len)
        if path == 'applications/DeepSpeed-Chat/chat.py':
            root = 'applications/DeepSpeed-Chat/inference'
        if root == 'benchmarks/pin_memory' and path != root + '/zero3_offload_bench.py':
            raise ValueError('Unclassified pinned-memory scenario: ' + path)
        if reviewed.get(path) != root:
            raise ValueError('Unclassified official example script: ' + path)
        groups.setdefault(root, []).append(path)
    if set(TASKS) != set(groups):
        raise ValueError('Task without script candidates: ' + str(set(TASKS) - set(groups)))
    return groups


def task_names():
    names = json.loads((ROOT / 'support/tasks.json').read_text())
    if set(names) != {'official-examples:' + path for path in TASKS}:
        raise ValueError('Task names must match all official example directories')
    for title in names.values():
        if not isinstance(title, dict) or set(title) != {'zh', 'en'} or any(not isinstance(v, str) or not v.strip() or len(v) > 80 or any(c in v for c in '\n|[]<>') for v in title.values()):
            raise ValueError('Task names require concise bilingual titles')
    return names


def catalog_entries():
    lock = load_lock()
    names = task_names()
    return [dict(id='example_directory:' + path, kind='example_directory', category=path.split('/')[0],
                 source=path, url=REPOSITORY + '/tree/' + lock['commit'] + '/' + path,
                 title=names['official-examples:' + path]['zh'], title_en=names['official-examples:' + path]['en'],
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
