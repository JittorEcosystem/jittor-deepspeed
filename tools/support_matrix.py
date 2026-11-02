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


def render(scope, catalog, english):
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    test_file_count = sum(path.startswith('tests/') for path in lock['files'])
    entries = {entry['id']: entry for entry in catalog['entries']}
    labels = {'unverified':'未验证', 'supported':'通过', 'partial':'部分', 'unsupported':'未支持', 'not_applicable':'不适用'}
    lines = ['# ' + ('Feature and hardware support' if english else '功能与芯片支持'), '',
             '[中文](support.md) · [English](support.en.md)', '',
             ('Rows are candidate capabilities discovered from pinned official tests/tutorials. Discovery and host contracts do not establish device support.' if english else '下表从固定官方测试和教程发现候选能力。收录与 host 契约通过均不代表设备支持。'), '',
             (f'Official snapshots contain {test_file_count} test/support files, not {test_file_count} passing tests. Selected suites and execution boundaries: [testing](testing.en.md).' if english else f'官方快照包含 {test_file_count} 个测试及配套文件，不是 {test_file_count} 项测试通过。选择集与执行边界见[测试说明](testing.md)。'), '',
             '| '+('Capability' if english else '能力')+' | CPU | NVIDIA / CUDA | AMD / ROCm | Ascend |', '|---|---|---|---|---|']
    for case in scope['cases']:
        entry = entries[case['catalog_refs'][0]]
        title = case['title_en'] if english else case['title']
        cells = []
        for backend in BACKENDS:
            claim = case['backends'][backend]
            value = claim['status'] if english else labels[claim['status']]
            if claim['status'] in ('supported','partial'):
                value += '<br>' + ', '.join(claim['hardware'])
            cells.append(value)
        lines.append('| ['+title+']('+entry['url']+') | '+' | '.join(cells)+' |')
    lines += ['', ('Host evidence: controlled package fixtures exercise version/source rejection, ownership, rollback and norm argument forwarding. Complete training, numerical parity and performance remain unverified in this repository.' if english else 'host 证据使用受控包 fixtures，覆盖版本/源码拒绝、所有权、回滚和 norm 参数转发。本仓完整训练、数值对拍与性能仍需真实运行验收。'), '',
              ('DeepCompile and elastic launch explicitly fail in the current adapter. The table records acceptance, not whether an upstream feature exists.' if english else '当前适配会明确拒绝 DeepCompile 与 elastic 启动。表格记录验收状态，不是上游是否具有此功能。'), '',
              ('Update `support/scope.json` and actual `support/results.json` evidence, then run `python tools/support_matrix.py --update`. See [support records](../support/README.en.md) for field meanings.' if english else '更新 `support/scope.json` 和真实的 `support/results.json` 证据后，执行 `python tools/support_matrix.py --update`。字段含义见[support 说明](../support/README.md)。'), '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update', action='store_true')
    args = parser.parse_args()
    scope = json.loads((ROOT / 'support/scope.json').read_text())
    results = json.loads((ROOT / 'support/results.json').read_text())
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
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
