"""Discover pinned official user capabilities without importing DeepSpeed or Jittor."""
import argparse
import ast
import copy
import json
from pathlib import Path
from upstream_inventory import ROOT, SNAPSHOT


def discover(catalog):
    entries = {e['source']: e for e in catalog['entries']}
    records = {}
    def add(identifier, zh, en, paths, detail=''):
        refs = sorted(entries[p]['id'] for p in paths if p in entries)
        if not refs:
            return
        if identifier in records:
            raise ValueError('Duplicate discovered capability: ' + identifier)
        records[identifier] = dict(id=identifier, title=zh, title_en=en, catalog_refs=refs,
                                   section='official', detail=detail)
    workflows = [
        ('accelerators','CPU / CUDA / 其它官方 accelerator 选择','CPU / CUDA / other official accelerator selection',['accelerator/real_accelerator.py','accelerator/abstract_accelerator.py']),
        ('training-engine','训练 Engine：初始化、反向、更新','Training Engine: initialize/backward/step',['deepspeed/__init__.py','deepspeed/runtime/engine.py']),
        ('zero12','ZeRO 1 / 2：优化器与梯度分片','ZeRO 1 / 2 optimizer/gradient partitioning',['deepspeed/runtime/zero/stage_1_and_2.py']),
        ('zero3','ZeRO 3：参数分片','ZeRO 3 parameter partitioning',['deepspeed/runtime/zero/stage3.py']),
        ('zero-init','ZeRO 参数初始化与收集','ZeRO parameter initialization and gathering',['deepspeed/runtime/zero/partition_parameters.py']),
        ('offload-optimizer','优化器 CPU / NVMe offload','Optimizer CPU / NVMe offload',['deepspeed/runtime/zero/offload_config.py','deepspeed/runtime/zero/stage_1_and_2.py']),
        ('offload-parameters','参数 CPU / NVMe offload','Parameter CPU / NVMe offload',['deepspeed/runtime/zero/parameter_offload.py','deepspeed/runtime/swap_tensor/partitioned_param_swapper.py']),
        ('pipeline','流水线并行训练','Pipeline parallel training',['deepspeed/runtime/pipe/engine.py','deepspeed/pipe/__init__.py']),
        ('tensor-parallel','张量并行 / 自动张量并行','Tensor parallelism / automatic tensor parallelism',['deepspeed/runtime/tensor_parallel/tp_manager.py','deepspeed/module_inject/auto_tp.py']),
        ('sequence-parallel','序列并行','Sequence parallelism',['deepspeed/sequence/layer.py','deepspeed/runtime/sequence_parallel/ulysses_sp.py']),
        ('moe','MoE 路由与专家并行','MoE routing and expert parallelism',['deepspeed/moe/layer.py','deepspeed/moe/sharded_moe.py']),
        ('collectives','分布式初始化与 collectives','Distributed initialization and collectives',['deepspeed/comm/comm.py']),
        ('inference-engine','推理 Engine 与 kernel injection','Inference Engine and kernel injection',['deepspeed/inference/engine.py','deepspeed/module_inject/replace_module.py']),
        ('inference-v2','推理 V2 与动态批处理','Inference V2 and dynamic batching',['deepspeed/inference/v2/engine_v2.py','deepspeed/inference/v2/ragged/ragged_batch_wrapper.py']),
        ('quantization','推理权重量化','Inference weight quantization',['deepspeed/inference/quantization/quantization.py']),
        ('training-quantization','训练量化与权重量化','Training and weight quantization',['deepspeed/runtime/quantize.py','deepspeed/runtime/weight_quantizer.py']),
        ('compression','压缩、剪枝与量化调度','Compression, pruning and quantization scheduling',['deepspeed/compression/compress.py','deepspeed/compression/helper.py','deepspeed/runtime/compression/cupy.py']),
        ('activation-checkpoint','激活重计算与分区','Activation checkpointing and partitioning',['deepspeed/runtime/activation_checkpointing/checkpointing.py']),
        ('checkpoint','分布式 checkpoint 与转换','Distributed checkpoints and conversion',['deepspeed/checkpoint/deepspeed_checkpoint.py','deepspeed/utils/zero_to_fp32.py']),
        ('fp16','FP16 与动态 loss scaling','FP16 and dynamic loss scaling',['deepspeed/runtime/fp16/fused_optimizer.py','deepspeed/runtime/fp16/loss_scaler.py']),
        ('bf16','BF16 优化器','BF16 optimizer',['deepspeed/runtime/bf16_optimizer.py']),
        ('autocast','Torch autocast 混合精度','Torch autocast mixed precision',['deepspeed/runtime/torch_autocast.py']),
        ('data-efficiency','数据效率、课程学习与采样','Data efficiency, curriculum and sampling',['deepspeed/runtime/data_pipeline/data_sampling/data_sampler.py']),
        ('autotuning','自动调优','Autotuning',['deepspeed/autotuning/autotuner.py']),
        ('profiling','FLOPs 与吞吐分析','FLOPs and throughput profiling',['deepspeed/profiling/flops_profiler/profiler.py']),
        ('compile','DeepCompile（adapter 明确拒绝）','DeepCompile (explicitly rejected by adapter)',['deepspeed/compile/__init__.py']),
        ('elastic','Elastic 启动（adapter 明确拒绝）','Elastic launch (explicitly rejected by adapter)',['deepspeed/elasticity/elastic_agent.py']),
        ('hybrid','训练/推理 Hybrid Engine','Training/inference Hybrid Engine',['deepspeed/runtime/hybrid_engine.py']),
    ]
    for slug, zh, en, paths in workflows:
        add('official-'+slug,zh,en,paths)
    # Actual classes/configuration fields are parsed rather than guessed from directory names.
    for path, entry in sorted(entries.items()):
        if not path.startswith('deepspeed/') or not path.endswith('.py'):
            continue
        tree = ast.parse((SNAPSHOT / path).read_text())
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith('_'):
                continue
            fields = [n.target.id for n in node.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and not n.target.id.startswith('_')]
            if path.endswith('config.py') and fields:
                add('config-'+path.replace('/','-')+'-'+node.name, node.name+' 配置', node.name+' configuration', [path], ', '.join(fields))
            if path.startswith('deepspeed/ops/') and any(x in node.name.lower() for x in ('adam','lamb','lion','adagrad')):
                add('optimizer-'+node.name,node.name+' 优化器',node.name+' optimizer',[path])
            if path == 'deepspeed/runtime/lr_schedules.py':
                add('schedule-'+node.name,node.name+' 学习率调度',node.name+' learning-rate schedule',[path])
            if node.name == 'ZeroStageEnum':
                for field in node.body:
                    if isinstance(field, ast.Assign) and isinstance(field.value, ast.Constant) and isinstance(field.value.value,int):
                        name = field.targets[0].id
                        if name == 'max_stage': continue
                        add('zero-stage-'+str(field.value.value),f'ZeRO stage {field.value.value}：{name}',f'ZeRO stage {field.value.value}: {name}',[path])
    for path, entry in sorted(entries.items()):
        if entry['kind'] == 'tutorial':
            title = next((line.lstrip('# ').strip() for line in (SNAPSHOT/path).read_text().splitlines() if line.startswith('title:')),Path(path).stem).removeprefix('title:').strip().strip('"\'')
            add('guide-'+Path(path).stem, '官方教程：'+title, 'Official tutorial: '+title,[path])
    # Track every remaining runtime file as discovery coverage, including native kernels.
    covered = {ref for record in records.values() for ref in record['catalog_refs']}
    groups = {}
    for path, entry in entries.items():
        if entry['kind'] == 'runtime_source' and entry['id'] not in covered:
            parts = path.split('/')
            group = ('/'.join(parts[1:3]) if len(parts)>3 else parts[1]) if parts[0]=='deepspeed' else '/'.join(parts[:2])
            groups.setdefault(group,[]).append(path)
    for group, paths in sorted(groups.items()):
        add('source-'+group.replace('/','-'), '源码覆盖待细化：'+group, 'Source coverage awaiting refinement: '+group,paths,
            'Discovery coverage only; not a user workflow or acceptance claim.')
    return list(records.values())


def reconcile(scope, discovered, reason=None):
    """Preserve evidence, add unverified entries, refuse silent removals/source narrowing."""
    result = copy.deepcopy(scope)
    existing = {case['id']:case for case in result['cases'] if case.get('section') == 'official'}
    desired = {case['id']:case for case in discovered}
    removed = sorted(set(existing)-set(desired))
    narrowed = sorted(key for key in set(existing)&set(desired) if set(existing[key]['catalog_refs'])-set(desired[key]['catalog_refs']))
    if (removed or narrowed) and not reason:
        raise ValueError('Official capabilities removed/narrowed; explicit --review-removals reason required')
    if removed or narrowed:
        result.setdefault('reviewed_removals',[]).append({'reason':reason,'removed': [existing[k] for k in removed], 'narrowed': [existing[k] for k in narrowed]})
    updated=[]
    for spec in discovered:
        previous=existing.get(spec['id'])
        if previous:
            row=copy.deepcopy(previous)
            # Expanded source scope cannot inherit accepted support silently.
            changed=set(previous['catalog_refs']) != set(spec['catalog_refs']) or previous.get('detail') != spec.get('detail')
            if changed and any(c['status'] in ('supported','partial') for c in previous['backends'].values()):
                raise ValueError('Accepted capability source scope changed; split/review evidence before updating')
            row.update(spec)
        else:
            row={**copy.deepcopy(spec),'test_nodes':[], 'backends':{b:{'status':'unverified'} for b in ('cpu','cuda','rocm','ascend')}}
        updated.append(row)
    result['cases']=updated+[c for c in result['cases'] if c.get('section') != 'official']
    return result


def check_scope(scope,catalog):
    expected=discover(catalog)
    actual=[{k:c.get(k) for k in spec} for spec in expected for c in scope['cases'] if c['id']==spec['id'] and c.get('section')=='official']
    if actual != expected or len([c for c in scope['cases'] if c.get('section')=='official']) != len(expected):
        raise ValueError('Official capability coverage stale/missing; run feature_inventory.py --update and review')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--update',action='store_true')
    p.add_argument('--review-removals',help='Explicit review rationale for source removals; stored with prior rows')
    args=p.parse_args()
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    path=ROOT/'support/scope.json';scope=json.loads(path.read_text())
    if args.update:
        scope=reconcile(scope,discover(catalog),args.review_removals)
        path.write_text(json.dumps(scope,ensure_ascii=False,indent=2)+'\n')
    check_scope(scope,catalog)
    print('Official capability entries:',len(discover(catalog)), '; discovery does not establish support')

if __name__=='__main__': main()
