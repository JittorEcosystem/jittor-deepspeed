"""Fixed-format validation ledger; all statuses come from existing evidence."""
import json
from collections import Counter
import re

DEVICES = ('cpu', 'cuda', 'rocm', 'ascend')
DEVICE_LABELS = ('CPU', 'NVIDIA / CUDA', 'AMD / ROCm', 'Ascend')


def anchor(task_id):
    return re.sub(r'[^a-z0-9]+', '-', task_id.lower()).strip('-')


def make_tasks(scope, catalog, names, group_cli):
    entries={row['id']:row for row in catalog['entries']}
    tests=[c for c in scope['cases'] if c.get('group')=='tests']
    examples=[c for c in scope['cases'] if c.get('group')=='examples']
    expected={entry['id'] for entry in catalog['entries'] if entry['kind']=='example_directory'}
    refs=[ref for case in examples for ref in case['catalog_refs']]
    if len(refs) != len(set(refs)) or set(refs) != expected:
        raise ValueError('Support tasks must cover every official example directory exactly once')
    if set(names) != {case['id'] for case in examples}:
        raise ValueError('Task names must exactly match official example tasks')
    tasks=[dict(id='unit-tests',title={'zh':'单测','en':'Unit tests'},url=None,cases=tests)]
    examples_by_id={case['id']:case for case in examples}
    for task_id in names:
        case=examples_by_id[task_id]
        title=names[task_id]
        if not isinstance(title,dict) or set(title)!={'zh','en'} or any(not isinstance(v,str) or not v.strip() or len(v)>80 or any(c in v for c in '\n|[]<>') for v in title.values()):
            raise ValueError('Task names require concise bilingual titles')
        tasks.append(dict(id=case['id'],title=title,url=entries[case['catalog_refs'][0]]['url'],cases=[case]))
    anchors=[anchor(task['id']) for task in tasks]
    if len(set(anchors))!=len(anchors) or any(not value for value in anchors):
        raise ValueError('Validation anchors collide or are empty')
    return tasks


def status(cases, device):
    states = {c.get('backends', {}).get(device, {}).get('status', 'unverified') for c in cases}
    if cases and all(c.get('group') == 'examples' for c in cases) and states == {'supported'}:
        return 'supported'
    if states & {'supported', 'partial'}:
        return 'partial'
    if len(states) == 1 and next(iter(states)) in {'blocked', 'unsupported', 'not_applicable'}:
        return next(iter(states))
    return 'unverified'


def selected(cases, device):
    return [c for c in cases if c.get('backends', {}).get(device, {}).get('status')
            in ('supported', 'partial')]


def registered(cases, device):
    """A plan or failed run is a record too, but never a passing claim."""
    return [c for c in cases if c.get('backends', {}).get(device, {}).get('status', 'unverified') != 'unverified'
            or c.get('backends', {}).get(device, {}).get('selection')
            or c.get('backends', {}).get(device, {}).get('run_id')]


def validate_records(tasks, results):
    for task in tasks:
        for device in DEVICES:
            for case in registered(task['cases'], device):
                claim = case['backends'][device]
                plan = claim.get('selection')
                if plan is not None:
                    fields = {'reason', 'target_level', 'command', 'reference_command'}
                    if not isinstance(plan, dict) or set(plan) != fields:
                        raise ValueError('selection requires reason, target_level and both commands')
                    if any(not isinstance(v, str) or not v.strip() or len(v) > 1024 for v in plan.values()):
                        raise ValueError('selection fields must be concise nonempty strings')
                    if plan['target_level'] not in {'Host', 'L1', 'L2', 'L3', 'L4'}:
                        raise ValueError('unknown target acceptance level')
                if task['id'] != 'unit-tests' and claim['status'] in ('supported', 'partial'):
                    if not plan or not case.get('models') or not all(case.get('parameters', {}).get(k) for k in ('dtype', 'input')):
                        raise ValueError('Example pass requires representative selection, model, dtype and input')
                run_id = claim.get('run_id')
                if claim['status'] in ('supported', 'partial') and not run_id:
                    raise ValueError('passing validation claim requires execution evidence')
                if run_id:
                    run = results['runtime_runs'].get(run_id)
                    if not run or run.get('backend') != 'jittor' or run.get('requested_device') != device:
                        raise ValueError('validation record has missing or mismatched execution evidence')
                if run_id and claim['status'] in ('supported','partial') and (run.get('exit_code') != 0 or run.get('collection_errors')):
                    raise ValueError('Passing claim references failed execution')
                if claim['status'] == 'not_applicable' and not (case.get('limitations') or claim.get('scope')):
                    raise ValueError('not applicable requires an explanation')


def status_label(state, english):
    return ({'supported': 'Verified', 'partial': 'Partially verified', 'unverified': 'Unverified',
             'blocked': 'Blocked', 'unsupported': 'Unsupported', 'not_applicable': 'Not applicable'} if english else
            {'supported': '已验证', 'partial': '部分验证', 'unverified': '未验证', 'blocked': '阻塞', 'unsupported': '未支持', 'not_applicable': '不适用'})[state]


def cell(task, device, english):
    suffix = '.en' if english else ''
    text = '[' + status_label(status(task['cases'], device), english) + '](validation' + suffix + '.md#' + anchor(task['id']) + ')'
    chosen = selected(task['cases'], device)
    if chosen:
        nodes = {node for case in chosen for node in case['test_nodes']}
        if task['id'] == 'unit-tests':
            text += '<br>' + (f'{len(nodes)} selected nodes' if english else f'{len(nodes)} 个选定节点')
        else:
            text += '<br>' + (f'{len(chosen)} selected configurations' if english else f'{len(chosen)} 个选定配置')
    return text


def inline(value, empty):
    if not value:
        return empty
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value.replace('|', '/').replace('\n', ' ').replace('<', '&lt;')


def run_title(run_id, run, english):
    return ('Jittor' if run.get('backend')=='jittor' else 'PyTorch')+' — '+run_id.replace('_',' ')


def execution_sections(results, english):
    missing='Not recorded' if english else '未记录'
    runs=results['runtime_runs']
    if not runs:
        return []
    lines=['<a id="execution-results"></a>', '', '## '+('Execution results' if english else '执行结果'), '']
    anchors=['execution-'+anchor(key) for key in runs]
    if len(set(anchors))!=len(anchors):raise ValueError('Execution anchors collide')
    for key, run in runs.items():
        reports=run.get('reports',[])
        passed={p['nodeid'] for p in reports if p.get('when')=='call' and p.get('outcome')=='passed' and not p.get('wasxfail')}
        failed={p['nodeid'] for p in reports if p.get('outcome')=='failed'}
        skipped={p['nodeid'] for p in reports if p.get('outcome')=='skipped' or p.get('wasxfail')}
        passed-=failed|skipped
        lines += ['<a id="execution-'+anchor(key)+'"></a>', '', '### '+run_title(key,run,english), '',
                  '| '+('Passed calls | Failed nodes | Skipped/xfail | Collection errors | Exit code' if english else '通过调用 | 失败节点 | 跳过/xfail | 收集错误 | 退出码')+' |', '|---|---|---|---|---|',
                  '| '+' | '.join(map(str,(len(passed),len(failed),len(skipped),len(run.get('collection_errors',[])),run.get('exit_code',missing))))+' |', '',
                  ('Device: ' if english else '设备：')+inline(run.get('hardware'),missing)+'; '+inline(run.get('requested_device'),missing), '',
                  ('Versions: ' if english else '版本：')+inline(run.get('versions'),missing), '',
                  ('Upstream source: ' if english else '上游源码：')+inline(run.get('upstream_commit'),missing), '',
                  ]
        if failed or skipped:
            lines += [ ('Failed/skipped nodes: ' if english else '失败/跳过节点：')+inline(sorted(failed|skipped),missing), '']
    lines += [('Reproduction and acceptance: [testing](testing.en.md). Source hashes and raw-log references: [maintenance record format](../support/README.en.md).' if english else '复现与验收要求见[测试说明](testing.md)。源码摘要及原始日志引用供维护者核查，见[记录格式](../support/README.md)。'), '']
    return lines


def render(tasks, results, english):
    validate_records(tasks, results)
    suffix = '.en' if english else ''
    lines = ['# ' + ('Validation records' if english else '验证记录'), '',
             '[中文](validation.md) · [English](validation.en.md)', '',
             ('Representative configurations and validation results by task and device. Ordered by recommended implementation priority; complete the tasks above first.' if english else
              '按任务和芯片查看代表配置与验证结果。按建议实施优先级排序，优先完成上方任务。'), '',
             ('[Testing](testing.en.md) · [Maintenance contract](../support/README.en.md#validation-template)' if english else
              '[测试说明](testing.md) · [维护约定](../support/README.md#validation-template)'), '',
             ]
    for task in tasks:
        lines += ['<a id="' + anchor(task['id']) + '"></a>', '', '## ' + task['title']['en' if english else 'zh'], '']
        if task['url']:
            lines += ['[' + ('Official example' if english else '官方示例') + '](' + task['url'] + ')', '']
        for case in task['cases']:
            limit = case.get('configuration_limit')
            if limit:
                if not isinstance(limit, dict) or set(limit) != {'zh', 'en', 'source'} or any(not isinstance(value, str) or not value.strip() for value in limit.values()):
                    raise ValueError('Configuration limits require bilingual text and a source')
                lines += [limit['en' if english else 'zh'] + ' [' + ('Code' if english else '代码依据') + '](' + limit['source'] + ')', '']
        lines += ['| ' + ('Device | Selected scope | Result | Evidence | Not covered' if english else '设备 | 选定范围 | 结果 | 证据 | 未覆盖范围') + ' |', '|---|---|---|---|---|']
        for device, label in zip(DEVICES, DEVICE_LABELS):
            chosen = registered(task['cases'], device)
            if device == 'cpu' and not chosen:
                continue
            if not chosen:
                lines.append('| ' + label + ' | ' + ('No configuration recorded' if english else '尚未登记配置') + ' | ' + status_label(status(task['cases'], device), english) + ' | — | ' + ('Unverified' if english else '未验证') + ' |')
                continue
            nodes = {n for c in chosen for n in c['test_nodes']}
            hardware = sorted({h for c in chosen for h in c['backends'][device].get('hardware', [])})
            ids = sorted({c['backends'][device]['run_id'] for c in chosen if c['backends'][device].get('run_id')})
            if any(run_id not in results['runtime_runs'] for run_id in ids):
                raise ValueError('validation claim has no execution evidence')
            count = (f'{len(nodes)} nodes' if english else f'{len(nodes)} 个节点') if task['id'] == 'unit-tests' else (f'{len(chosen)} configurations' if english else f'{len(chosen)} 个配置')
            evidence = '<br>'.join('['+run_title(run_id, results['runtime_runs'][run_id], english)+'](#execution-'+anchor(run_id)+')' for run_id in ids) if ids else '—'
            lines.append('| ' + label + ' | ' + count + '; ' + ', '.join(hardware) + ' | ' + status_label(status(task['cases'], device), english) + ' | ' + evidence + ' | ' + ('Other nodes, models and devices' if english else '其他节点、模型及芯片') + ' |')
        chosen_ids = {c['id'] for d in DEVICES for c in registered(task['cases'], d)}
        chosen_cases = [c for c in task['cases'] if c['id'] in chosen_ids]
        if chosen_cases:
            if task['id'] == 'unit-tests':
                lines += ['', '| ' + ('Test scope | Selected nodes | Device record' if english else '测试场景 | 选定节点数 | 设备记录') + ' |', '|---|---|---|']
                for case in chosen_cases:
                    parts = case['title'].split(' / ')
                    title = case.get('title_en',parts[0]) if english else parts[-1]
                    devices = [label for d, label in zip(DEVICES, DEVICE_LABELS)
                               if case in registered([case], d)]
                    lines.append('| ' + title + ' | ' + str(len(set(case['test_nodes']))) + ' | ' + ', '.join(devices) + ' |')
            else:
                lines += ['', ('Selected configurations:' if english else '已选配置：'), '',
                          '| ' + ('Configuration | Model / input / dtype | Comparison / tolerance | Source baseline | Limits' if english else '配置 | 模型 / 输入 / 精度 | 对照 / 容差 | 源码基线 | 限制') + ' |', '|---|---|---|---|---|']
                for case in chosen_cases:
                    missing = 'Not recorded' if english else '未记录'
                    config = {k: case[k] for k in ('models', 'parameters') if case.get(k)}
                    baseline = ' / '.join(str(case.get(k) or missing)[:7] for k in ('upstream_commit', 'framework_commit', 'adapter_commit'))
                    lines.append('| `' + case['id'] + '` | ' + inline(config, missing) + ' | ' + inline(case.get('oracle'), missing) + '; ' + inline(case.get('tolerances'), missing) + ' | ' + baseline + ' | ' + inline(case.get('limitations'), missing) + ' |')
            detail_rows = [(case, device, case['backends'][device]) for case in chosen_cases for device in DEVICES
                           if case in registered([case], device) and (case['backends'][device].get('selection')
                           or case['backends'][device]['status'] not in ('supported', 'partial'))]
            if detail_rows:
                lines += ['', '| ' + ('Configuration / device | Selection and commands | State / limitation' if english else '配置 / 设备 | 选择依据与命令 | 状态 / 限制') + ' |', '|---|---|---|']
                for case, device, claim in detail_rows:
                    plan = claim.get('selection', {})
                    plan_text = '; '.join(key + ': ' + inline(value, '—') for key, value in plan.items()) or '—'
                    state = status_label(claim['status'], english)
                    run = results['runtime_runs'].get(claim.get('run_id'), {})
                    if run.get('exit_code', 0) != 0:
                        state = 'Failed run' if english else '运行失败'
                    reason = '; '.join(inline(value, '—') for value in (case.get('limitations'), claim.get('scope')) if value) or '—'
                    lines.append('| `' + case['id'] + '` / ' + device + ' | ' + plan_text + ' | ' + state + '; ' + reason + ' |')
            if results['runtime_runs']:
                lines += ['', ('Test selection, original source baselines and results: [execution summary](#execution-results). Reproduction: [testing](testing.en.md).' if english else '测试选择、原始源码基线与结果见[执行摘要](#execution-results)，复现方式见[测试说明](testing.md)。')]
            else:
                lines += ['', ('Reproduction: [testing](testing.en.md).' if english else '复现方式见[测试说明](testing.md)。')]
        lines.append('')
    lines.extend(execution_sections(results, english))
    return '\n'.join(lines).rstrip() + '\n'
