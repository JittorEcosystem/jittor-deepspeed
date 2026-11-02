"""Validate support evidence and render the sole human-readable support matrix."""
import argparse
import json
from pathlib import Path
from upstream_inventory import ROOT
from runtime_support import runtime_inventory

BACKENDS = ('cpu', 'cuda', 'rocm', 'ascend')
STATUSES = ('unverified', 'supported', 'partial', 'unsupported', 'not_applicable')


def validate(scope, results, catalog):
    metadata = json.loads((ROOT / 'compatibility.json').read_text())
    expected_versions = {**metadata['framework_versions'], 'integration': metadata['integration_version'], 'deepspeed': metadata['upstream']['version']}
    expected_runtime = runtime_inventory(ROOT / 'jittor_deepspeed')
    entries = {entry['id'] for entry in catalog['entries']}
    if scope['upstream_commit'] != catalog['upstream_commit']:
        raise ValueError('Support scope has a stale upstream commit')
    seen = set()
    for case in scope['cases']:
        if case['id'] in seen or not case['catalog_refs'] or not set(case['catalog_refs']) <= entries:
            raise ValueError('Duplicate scenario or unknown official source')
        seen.add(case['id'])
        if set(case['backends']) != set(BACKENDS):
            raise ValueError('Each scenario must declare all hardware backends')
        for device, claim in case['backends'].items():
            if claim['status'] not in STATUSES:
                raise ValueError('Invalid support status')
            if claim['status'] in ('supported', 'partial'):
                run = results['runtime_runs'].get(claim.get('run_id'))
                if not run or run.get('kind') != 'official_tests' or run.get('backend') != 'jittor' or run.get('requested_device') != device:
                    raise ValueError('Runtime claim lacks matching real Jittor device evidence')
                if run.get('probe_device', '').split(':')[0] != device or run.get('fallback_before') is None or run.get('fallback_after') != run.get('fallback_before'):
                    raise ValueError('Missing device probe or nonzero fallback delta')
                if any(run.get('versions', {}).get(key) != value for key, value in expected_versions.items()):
                    raise ValueError('Installed versions differ from current compatibility constraints')
                if run.get('adapter_runtime_sha256') != expected_runtime:
                    raise ValueError('Adapter runtime inventory differs from current source')
                if run.get('exit_code') != 0 or run.get('collection_errors') or not claim.get('hardware'):
                    raise ValueError('Runtime evidence is incomplete or failed')
                if not isinstance(claim['hardware'], list) or set(claim['hardware']) != {run.get('hardware')} or run.get('upstream_commit') != scope['upstream_commit']:
                    raise ValueError('Hardware or source identity mismatch')
                if not case['test_nodes'] or not set(case['test_nodes']) <= set(run['collected']):
                    raise ValueError('Claim exceeds executed test nodes')
                for node in case['test_nodes']:
                    phases = {report['when'] for report in run['reports'] if report['nodeid'] == node and report['outcome'] == 'passed'}
                    if phases != {'setup', 'call', 'teardown'}:
                        raise ValueError('Missing complete test lifecycle')
                passed = {report['nodeid'] for report in run['reports'] if report['when'] == 'call' and report['outcome'] == 'passed' and not report.get('wasxfail')}
                failed = {report['nodeid'] for report in run['reports'] if report['outcome'] != 'passed'}
                if not set(case['test_nodes']) <= passed or set(case['test_nodes']) & failed:
                    raise ValueError('Claim includes skipped, failed or unexecuted assertions')


def acceptance(english):
    if english:
        return """## Acceptance criteria and status meanings

Unverified means matching evidence or the required validation depth is missing; it does not mean unsupported. Unsupported means a known restriction or explicit rejection. Not applicable requires a reason. Supported/partial means only the listed assertions and tested boundary passed (partial covers a subset); existing rows do not automatically establish L2 or L3.

| Level | Required evidence |
|---|---|
| Host | Tooling, fixtures and packaging only; no numerical/device acceptance. |
| L1 — executes | The real official API completes without errors for the declared case; this does not establish numerical agreement. |
| L2 — numerical agreement | Independent native PyTorch oracle, fixed library versions, identical checkpoint, all parameters/buffers, inputs, seed, dtype and device. Compare outputs/logits/loss and every meaningful input/parameter gradient; distinguish None, zero, NaN and Inf semantics. Declare per-dtype atol/rtol before comparison; agreement is tolerance-based, not bitwise equality. For inference or non-differentiable inputs, justify why backward is not applicable. |
| L3 — trains | L2 plus multi-step loss, parameter and optimizer-state trajectories; verify checkpoint save/resume if claimed. A single forward/backward pass is insufficient. |
| L4 — performance | Validated correctness plus real workload dimensions, synchronized speed and peak memory against the independent baseline, using a declared measurement protocol and acceptance threshold. Mere execution or tiny-input timing is insufficient. |

All real-runtime levels require actual workload placement on the declared hardware and zero backend fallback. Compare CPU with CPU and each accelerator with an independent oracle on that same backend; CUDA, ROCm and Ascend are separate claims. A parent probe does not prove each test node or worker used that device. Current generic official-runner records alone cannot establish this placement or L2/L3/L4.
"""
    return """## 验收标准与状态含义

未验证表示缺少匹配证据或未达到要求的验证深度，不等于不支持。不支持表示已有明确限制或主动拒绝；不适用必须说明理由。通过/部分仅指列出的断言与实测边界通过（部分仅覆盖子集），已有行不会自动获得 L2 或 L3。

| 层级 | 所需证据 |
|---|---|
| Host | 仅工具、fixtures 与打包契约，不代表数值或设备验收。 |
| L1 — 能运行 | 声明场景中真实官方 API 无错误完成；不代表数值一致。 |
| L2 — 数值一致 | 独立原生 PyTorch oracle，固定库版本、相同 checkpoint、全部参数/buffers、输入、seed、dtype 和 device；比较输出/logits/loss 及全部有意义的输入梯度、参数梯度，区分 None、零、NaN、Inf 语义。提前声明各 dtype 的 atol/rtol，按容差比较，不要求逐位相同。推理或不可微输入的 backward 不适用必须解释原因。 |
| L3 — 能训练 | 在 L2 上核对多步 loss、参数和 optimizer state 轨迹；声称支持 checkpoint 时还要验证保存/恢复。单次前向反向不够。 |
| L4 — 性能验收 | 正确性成立后，用真实尺寸、同步计时和峰值显存对比独立基线，声明测量协议与验收阈值；仅能执行或 tiny 输入计时不够。 |

所有真实运行层级都要证明实际工作负载在声明硬件上执行且零后端 fallback。CPU 对 CPU；加速卡与同后端独立 oracle 对比，CUDA、ROCm、Ascend 分别验收。父进程探针不能证明各测试节点或 worker 的设备放置。当前通用官方 runner 记录本身不足以证明这些放置条件或 L2/L3/L4。
"""


def render(scope, catalog, english):
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    test_count = sum(p.startswith('tests/') for p in lock['files'])
    source_count = sum(p.startswith(('deepspeed/', 'accelerator/', 'op_builder/', 'csrc/')) for p in lock['files'])
    entries = {e['id']:e for e in catalog['entries']}
    labels = {'unverified':'未验证','supported':'通过','partial':'部分','unsupported':'未支持','not_applicable':'不适用'}
    lines=['# '+('Official feature and hardware scope' if english else '官方功能与芯片支持范围'),'',
           '[中文](support.md) · [English](support.en.md)','',
           (f'Discovery scans {source_count} pinned runtime source files and official tutorials; {test_count} test/support files are retained separately. Rows are discovery, not accepted APIs or tested hardware.' if english else f'发现扫描固定版本的 {source_count} 个运行时源码文件与官方教程；另保留 {test_count} 个测试及配套文件。收录不代表 API 或硬件验收。'),'',
           ('Limitations: DeepCompile and elastic launch are explicitly rejected by this adapter. Complete training, multi-rank placement, numerical parity and performance remain unverified. ROCm and Ascend runners are not provided.' if english else '限制：adapter 明确拒绝 DeepCompile 与 elastic 启动。完整训练、多进程设备放置、数值对拍和性能仍未验收；尚无 ROCm 与 Ascend runner。'),'',
           ('Main rows cover user workflows, actual configuration classes/fields, optimizers, schedules and tutorials. Source-coverage rows below are implementation inventory awaiting refinement; they are not additional user capabilities. This scan does not prove exhaustive semantic coverage of every API.' if english else '主表覆盖用户流程、实际配置类及字段、优化器、调度与教程。源码覆盖附表仅用于追踪待细化实现，不计作额外用户功能；扫描不保证所有 API 语义均已完整枚举。'),'']
    results = json.loads((ROOT / 'support/results.json').read_text())
    host = results['host_contracts']
    candidate_runs = sum(run.get('backend') == 'jittor' for run in results['runtime_runs'].values())
    first = lines[:4]
    first += ['## '+('Unit tests and current acceptance' if english else '单测与当前验收'), '',
              (f"Host: {host['passed']} passed; controlled fixtures/tooling only, no tensor or device execution. Official candidate evidence records: {candidate_runs}. No numerical, training or performance acceptance is claimed." if english else f"Host：{host['passed']} 项通过，仅受控 fixtures 与工具检查，没有张量或设备执行。官方候选端证据记录：{candidate_runs} 份；当前不声明数值、训练或性能已验收。"), '',
              ('Run from an environment with the pinned compat mechanisms installed:' if english else '在安装了配套 compat 机制的环境中运行：'), '',
              '```bash', 'python -m pip install -r requirements-host.txt', 'python -m pytest -q', '```', '',
              ('See [testing](testing.en.md) for host, runtime norm and official subset commands. Records are in [results.json](../support/results.json); fixture success does not grant hardware support.' if english else 'host、runtime norm 与官方子集命令见[测试说明](testing.md)；记录见 [results.json](../support/results.json)。fixture 通过不能授予硬件支持。'), '', acceptance(english), '']
    lines = first + lines[4:]
    lines += ['## '+('Adapter host contract appendix' if english else 'Adapter host 契约附表'),'',
              ('These controlled fixtures are host contracts only. They never promote a main-table device cell.' if english else '以下受控 fixtures 只验证 host 契约，不能将主表任何设备状态提升为通过。'),'',
              '| '+('Contract' if english else '契约')+' | '+('Local test source' if english else '本仓测试来源')+' |','|---|---|',
              '| version / source / ownership / rollback | [test_contract.py](../tests/test_contract.py) |',
              '| norm forwarding / finite checks | [tests](../tests) |',
              '| official coverage / stale evidence rejection | [test_tools.py](../tests/test_tools.py) |','',
              ]
    groups=[('官方用户功能主表','Official user capability matrix',[c for c in scope['cases'] if c.get('section')=='official' and not c['id'].startswith('source-')]),
            ('源码覆盖附表（待细化）','Source coverage appendix (awaiting refinement)',[c for c in scope['cases'] if c.get('section')=='official' and c['id'].startswith('source-')]),
            ('原测试验证场景（保留证据）','Existing validation scenarios (evidence preserved)',[c for c in scope['cases'] if c.get('section')!='official'])]
    groups = [groups[2], groups[0], groups[1]]
    for zh,en,cases in groups:
        lines += ['## '+(en if english else zh),'',
                  '| '+('Capability / official source' if english else '能力 / 官方来源')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend | '+('Boundary / fields' if english else '范围 / 字段')+' |',
                  '|---|---|---|---|---|---|']
        for case in cases:
            cells=[]
            for backend in BACKENDS:
                claim=case['backends'][backend]
                value=claim['status'] if english else labels[claim['status']]
                if claim['status'] in ('supported','partial'): value += '<br>'+', '.join(claim['hardware'])
                cells.append(value)
            title=case['title_en'] if english else case['title']
            detail=case.get('detail','').replace('|',r'\|')
            lines.append('| ['+title+']('+entries[case['catalog_refs'][0]]['url']+') | '+' | '.join(cells)+' | '+detail+' |')
        lines.append('')
    lines += [('Run `python tools/feature_inventory.py --update` to add newly discovered entries as unverified, then `python tools/support_matrix.py --update`. Removal/narrowing needs an explicit review reason; existing evidence is preserved. [Record schema](../support/README.en.md) · [Testing](testing.en.md).' if english else '运行 `python tools/feature_inventory.py --update` 将新增入口登记为未验证，再运行 `python tools/support_matrix.py --update`。删除或缩小来源必须提供显式审核原因；保留既有证据。[字段说明](../support/README.md) · [测试](testing.md)。'),'']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true')
    args = parser.parse_args()
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    from feature_inventory import check_scope
    check_scope(scope, catalog)
    validate(scope, results, catalog)
    for english in (False, True):
        path = ROOT / 'docs' / ('support.en.md' if english else 'support.md')
        text = render(scope, catalog, english)
        if args.update:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError('Support document is stale; regenerate from scope and results')
    print('Support matrix:', len(scope['cases']), 'capability groups; no new device claims')


if __name__ == '__main__':
    main()
