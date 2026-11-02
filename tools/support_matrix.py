"""Validate support evidence and render the sole human-readable support matrix."""
import argparse
import json
import validation_report
from pathlib import Path
from upstream_inventory import ROOT
from runtime_support import runtime_inventory

BACKENDS = ('cpu', 'cuda', 'rocm', 'ascend')
STATUSES = ('unverified', 'supported', 'partial', 'unsupported', 'not_applicable', 'blocked')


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

### Representative configuration acceptance

Before running, choose a representative script and model/checkpoint that fit the current hardware; record the script entry, checkpoint, input shape, seed, dtype, device, tolerances and target acceptance level. Compare against independent native PyTorch with that same configuration. Acceptance covers the selected configuration: it does not require running every script or model in the task directory. A large DeepSpeed model that exceeds available memory does not block acceptance of another runnable representative configuration.

Unselected configurations and unavailable hardware remain unverified, not failed. Do not extrapolate to other models, checkpoints, dtypes or devices. A table cell marked partial describes the breadth of coverage, not a failure of the accepted representative configuration. Failures observed in the chosen configuration must still be reported and resolved; representative selection must not hide them.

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

### 代表配置验收

运行前选择当前硬件能够承载的代表脚本和模型/checkpoint，记录脚本入口、checkpoint、输入形状、seed、dtype、device、容差与目标验收等级，并与同配置的独立原生 PyTorch 对照。验收范围是选定配置，不要求把任务目录下全部脚本或模型跑完。DeepSpeed 大模型超过现有显存，不阻塞另一个可运行代表配置的验收。

未选择的配置和缺少硬件的配置保持未验证，不算失败；不得外推其他模型、checkpoint、dtype 或设备。表中的“部分”描述覆盖范围，不表示已验收代表配置失败。选定配置实际出现的失败仍须记录并解决，不能借代表配置选择隐藏失败。

所有真实运行层级都要证明实际工作负载在声明硬件上执行且零后端 fallback。CPU 对 CPU；加速卡与同后端独立 oracle 对比，CUDA、ROCm、Ascend 分别验收。父进程探针不能证明各测试节点或 worker 的设备放置。当前通用官方 runner 记录本身不足以证明这些放置条件或 L2/L3/L4。
"""


def aggregate_tests(cases, backend):
    """Node-scoped passes cannot establish complete suite/parametrization coverage."""
    statuses = [case['backends'][backend]['status'] for case in cases]
    if any(status in ('supported', 'partial') for status in statuses):
        return 'partial'
    if statuses and all(status == 'unsupported' for status in statuses):
        return 'unsupported'
    if statuses and all(status == 'not_applicable' for status in statuses):
        return 'not_applicable'
    return 'unverified'


def cli_tasks(cases):
    groups = {}
    for case in cases:
        # The two exporters share one implementation and one official tutorial task.
        key = 'zero-export' if case['title'] in ('deepspeed/utils/zero_to_fp32.py', 'deepspeed/utils/zero_to_torch.py') else case['title']
        groups.setdefault(key, []).append(case)
    titles = {'zero-export': ('ZeRO 权重导出', 'ZeRO weight export'),
              'deepspeed/launcher/runner.py': ('训练启动', 'Training launch'),
              'deepspeed/checkpoint/ds_to_universal.py': ('Universal checkpoint 转换', 'Universal checkpoint conversion')}
    return [(titles.get(key, (key, key)), members) for key, members in groups.items()]


def task_status(cases, backend):
    claims = [case['backends'][backend] for case in cases]
    statuses = {claim['status'] for claim in claims}
    if len(statuses) == 1:
        if statuses == {'supported'} and any(set(c.get('hardware', [])) != set(claims[0].get('hardware', [])) for c in claims):
            return 'partial'
        return claims[0]['status']
    if statuses & {'supported', 'partial'}:
        return 'partial'
    return 'unverified'


def tasks(scope, catalog):
    names=json.loads((ROOT/'support/tasks.json').read_text())
    return validation_report.make_tasks(scope,catalog,names,cli_tasks)


def render(scope, catalog, english):
    suffix='.en' if english else ''
    lines=['# '+('Support overview' if english else '支持情况'), '',
           '[中文](support.md) · [English](support.en.md)', '',
           ('Unverified means matching evidence is absent; partially verified covers selected configurations only. Click a device status for selection, results and limits.' if english else '未验证表示缺少匹配证据；部分验证只覆盖选定配置。点击芯片状态查看选择依据、结果和限制。'), '',
           f"[{'Validation records' if english else '验证记录'}](validation{suffix}.md) · [{'Testing and acceptance' if english else '测试与验收标准'}](testing{suffix}.md)", '',
           '| '+('Task' if english else '任务')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|']
    for task in tasks(scope,catalog):
        title=task['title']['en' if english else 'zh']
        url=task['url'] or 'testing'+suffix+'.md'
        cells=[validation_report.cell(task,device,english) for device in BACKENDS]
        lines.append('| ['+title+']('+url+') | '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'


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
    task_list=tasks(scope,catalog)
    for english in (False,True):
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md')
        content=validation_report.render(task_list,results,english)
        if args.update:path.write_text(content)
        elif not path.exists() or path.read_text()!=content:raise ValueError('Validation document is stale')
    print('Support matrix:', len(scope['cases']), 'capability groups; no new device claims')


if __name__ == '__main__':
    main()
