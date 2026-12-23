"""Validate support evidence and render the sole human-readable support matrix."""
import argparse
import hashlib
import json
import validation_report
from pathlib import Path
from upstream_inventory import ROOT
from runtime_support import runtime_inventory

BACKENDS = ('cpu', 'cuda', 'rocm', 'ascend')  # Evidence and validation records.
DISPLAY_BACKENDS = ('cuda', 'rocm', 'ascend')
STATUSES = ('unverified', 'supported', 'partial', 'unsupported', 'not_applicable', 'blocked')


def _runtime_matches_claim(recorded, current):
    if recorded == current:
        return True
    # AutoTP, CUDA FusedAdam, ZenFlow and rollback support added disjoint
    # guarded paths. Earlier accepted tasks call at most one of them. Pin every
    # complete bootstrap and optional-module hash in that audited chain; every
    # other runtime file must match, so unrelated adapter edits still
    # invalidate inherited evidence.
    previous_mesh_bootstrap = "1a646b05d344f7fb83c69082ea1a7fd31792337fc2149769247c4afe47f916b3"
    mesh_bootstrap = "42185365e6381582cfc97f0eb7b46ce0b6931fad95499224347e0b41f65d60a4"
    fused_bootstrap = "fe504302f816bea8c6814ae0b21ddc0312b3141bcfa467f97c46bc0f85dc8de3"
    zenflow_bootstrap = "4682618874e12496ff6b1137ff3159202071ef26ecfc5c339696d7f80140e07a"
    combined_bootstrap = "aed5a9b7694951a8a03d93594f11e54d59abc0b0e90f4495630cba83471ae0c4"
    flops_bootstrap = "5ebe8646dadaa46b6705490d573d2ee6c865365d3d763a64b4f13eea7a57d146"
    previous_cpu_adam_bootstrap = "df2b6d40e71ad6b508342f7fef6059c2868aba3f310a23b6ed396e0fa1272583"
    cpu_adam_bootstrap = "dbdc3bacced513762b73fc86f7e74724bf81882804eca2004ee763af35082792"
    rollback_bootstrap = "4fc742ffdeed62e2e7c9c9f881e344169f3b87839ae6dc15e84dcb009b69e617"
    fused_module = "7ca34f78566cb5c7b962e2b5da1742a0b18e293821595e473f91470365fd9082"
    previous_cpu_adam_module = "a256941d8015a5ae29cc7e36d6b0f71bb81ddfc90e85979c5856159a7e331d10"
    previous_cpu_adam_module_2 = "f1238f3453689b034d88a6e386261a0ee64590938e7309653ca52cca6fed36ec"
    cpu_adam_module = "4b5dba129ceb56dd6d912913d4653a1bb04dfb02e592e964fb891802ef7cc630"
    if not isinstance(recorded, dict) or not isinstance(current, dict):
        return False
    # Keep the original DeepCompile inventory separate from older runs.
    integrated = "125ad49968552d72db006158cdd98f076b02f6a677550729ffa8322fa8bebd00"
    compile_bootstrap = "bdef9acd5917dda431d1be7e8a41540b723dc781588bfc58ff317edafb741903"
    compile_module = "1e62b622e54a6d3b5101356ad40ea0aed3bcd9e372774b550a39aef403103262"
    if (current.get("bootstrap.py") != integrated
            or current.get("_deepcompile.py") != compile_module):
        return False
    if current.get("_fused_adam.py") != cpu_adam_module:
        return False
    if "_deepcompile.py" in recorded:
        expected = current.copy()
        expected["bootstrap.py"] = compile_bootstrap
        del expected["_fused_adam.py"]
        return recorded == expected
    if recorded.get("bootstrap.py") not in {
            previous_mesh_bootstrap, mesh_bootstrap, fused_bootstrap,
            zenflow_bootstrap, combined_bootstrap, flops_bootstrap,
            previous_cpu_adam_bootstrap, cpu_adam_bootstrap,
            rollback_bootstrap}:
        return False
    expected_keys = set(current) - {"_deepcompile.py"}
    if "_fused_adam.py" not in recorded:
        expected_keys.remove("_fused_adam.py")
    elif recorded.get("_fused_adam.py") not in {
            fused_module, previous_cpu_adam_module,
            previous_cpu_adam_module_2, cpu_adam_module}:
        return False
    if set(recorded) != expected_keys:
        return False
    ignored = {"bootstrap.py", "_fused_adam.py"}
    return all(recorded[key] == current[key] for key in expected_keys - ignored)


# The baseline report and its adapter hashes are frozen together. This
# digest excludes the candidate inventory, which has no historical claims.
_HISTORY = "136de2183abf4c23988a691333140b76c7a972ae1c26d3d2414e2802a6395689"


def _published_snapshot():
    info = json.loads((ROOT / "support/source-qualification.json").read_bytes())
    history = [info["base_commit"], info["base_runtime_sha256"], info["published_source_sha256"]]
    if (info.get("schema_version") != 1 or info.get("status") != "pending"
            or type(info.get("new_device_claims")) is not int or info["new_device_claims"] != 0
            or hashlib.sha256(json.dumps(history, sort_keys=True).encode()).hexdigest() != _HISTORY):
        raise ValueError("Published adapter identity or pending status changed")
    if runtime_inventory(ROOT / "jittor_deepspeed") != info["current_runtime_sha256"]:
        raise ValueError("Unreviewed change to the pending adapter")
    files = {}
    for name, digest in info["published_source_sha256"].items():
        path = ROOT / name
        payload = path.read_bytes()
        if path.is_symlink() or hashlib.sha256(payload).hexdigest() != digest:
            raise ValueError("Published support input changed: " + name)
        files[name] = json.loads(payload)
    scope, results = files["support/scope.json"], files["support/results.json"]
    catalog = files["upstream/catalog.json"]
    _validate(scope, results, catalog, info["base_runtime_sha256"])
    return scope, results, catalog, info


def validate(scope, results, catalog):
    """A new claim must match the actual current adapter."""
    return _validate(scope, results, catalog, runtime_inventory(ROOT / 'jittor_deepspeed'))


def _validate(scope, results, catalog, expected_runtime):
    metadata = json.loads((ROOT / 'compatibility.json').read_text())
    expected_versions = {**metadata['framework_versions'], 'integration': metadata['integration_version'], 'deepspeed': metadata['upstream']['version']}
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
                if case.get('group') == 'examples':
                    example_pin = json.loads((ROOT / 'upstream/examples-lock.json').read_text())['commit']
                    if not run or run.get('examples_commit') != example_pin:
                        raise ValueError('Example claim lacks matching DeepSpeedExamples source identity')
                if not run or run.get('kind') != 'official_tests' or run.get('backend') != 'jittor' or run.get('requested_device') != device:
                    raise ValueError('Runtime claim lacks matching real Jittor device evidence')
                if run.get('probe_device', '').split(':')[0] != device or run.get('fallback_before') is None or run.get('fallback_after') != run.get('fallback_before'):
                    raise ValueError('Missing device probe or nonzero fallback delta')
                if any(run.get('versions', {}).get(key) != value for key, value in expected_versions.items()):
                    raise ValueError('Installed versions differ from current compatibility constraints')
                if not _runtime_matches_claim(run.get('adapter_runtime_sha256'), expected_runtime):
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
"""
    return """## 验收标准与状态含义

未验证表示匹配证据缺失或不完整；不支持表示已知限制；阻塞表示前置条件阻止执行；失败记录违反断言的结果。不适用须说明场景理由。“部分”描述选定配置的实测覆盖范围。

| 层级 | 所需证据 |
|---|---|
| Host | 工具、fixture、元数据与打包契约。 |
| L1：可执行 | 官方 API 在声明设备上成功完成执行。 |
| L2：数值一致 | 独立原生 PyTorch 使用相同上游版本、checkpoint、全部参数/buffers、输入、seed、dtype 和设备。比较相关输出/logits/loss 及所有有意义的输入梯度和参数梯度，包括 None/零/NaN/Inf 语义。逐 dtype 声明 atol/rtol。推理或不可微输入须说明 backward 不适用的理由。 |
| L3：可训练 | 在 L2 基础上核对多步 loss、参数与优化器状态轨迹；声明 checkpoint 能力时验证保存、恢复及继续训练。 |
| L4：性能验收 | 达到所需正确性深度后，以真实任务规模、同步预热测量、峰值内存、独立基线和预先声明的阈值验收。 |

### 代表配置验收

执行前选择当前硬件可运行的脚本与模型/checkpoint，记录脚本、checkpoint、输入形状、seed、dtype、设备、容差、目标等级及候选端/参考端命令，与同配置的独立原生 PyTorch 对照。

验收覆盖选定配置；其他模型、精度、设备和脚本保持未验证。超出显存的大模型可暂不选择，先验收可运行的小模型。“部分”覆盖保留代表配置已验收的结果。选定配置实际出现的失败须记录并解决。

各运行等级均要求工作负载逐节点及 worker 位于声明硬件，并且零 fallback。CPU、CUDA、ROCm、Ascend 分别使用相同物理硬件上的独立参考。通用 runner 记录父进程放置；设备验收还需逐节点和 worker 证据。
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
           ('Click a device status for tested configurations and results. Ordered by recommended implementation priority; complete the tasks above first.' if english else '点击芯片状态查看已测配置与结果。按建议实施优先级排序，优先完成上方任务。'), '',
           f"[{'Validation records' if english else '验证记录'}](validation{suffix}.md) · [{'Testing and acceptance' if english else '测试与验收标准'}](testing{suffix}.md)", '',
           '| '+('Task' if english else '任务')+' | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|']
    for task in tasks(scope,catalog):
        title=task['title']['en' if english else 'zh']
        url=task['url'] or 'testing'+suffix+'.md'
        cells=[validation_report.cell(task,device,english) for device in DISPLAY_BACKENDS]
        lines.append('| ['+title+']('+url+') | '+' | '.join(cells)+' |')
    return '\n'.join(lines)+'\n'


def _historical_note(page, info, english):
    revision = info["base_commit"][:12]
    note = (f"Published results at `{revision}`. The current integration awaits device verification."
            if english else f"下表保留 `{revision}` 的已发布结果。当前整合版本尚待设备验证。")
    title, rest = page.split("\n", 1)
    return title + "\n\n" + note + "\n" + rest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true')
    args = parser.parse_args()
    scope, results, catalog, info = _published_snapshot()
    from feature_inventory import check_scope
    check_scope(scope, catalog)
    print('Published adapter', info['base_commit'], 'verified. Current integration is PENDING.')
    for english in (False, True):
        path = ROOT / 'docs' / ('support.en.md' if english else 'support.md')
        text = _historical_note(render(scope, catalog, english), info, english)
        if args.update:
            path.write_text(text)
        elif path.read_text() != text:
            raise ValueError('Support document is stale; regenerate from scope and results')
    task_list=tasks(scope,catalog)
    for english in (False,True):
        path=ROOT/'docs'/('validation.en.md' if english else 'validation.md')
        content = _historical_note(validation_report.render(task_list, results, english), info, english)
        if args.update:path.write_text(content)
        elif not path.exists() or path.read_text()!=content:raise ValueError('Validation document is stale')
    print('Support matrix:', len(scope['cases']), 'review scenarios')


if __name__ == '__main__':
    main()
