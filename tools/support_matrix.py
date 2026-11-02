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
    test_count = sum(p.startswith('tests/') for p in lock['files'])
    source_count = sum(p.startswith(('deepspeed/', 'accelerator/', 'op_builder/', 'csrc/')) for p in lock['files'])
    entries = {e['id']:e for e in catalog['entries']}
    labels = {'unverified':'未验证','supported':'通过','partial':'部分','unsupported':'未支持','not_applicable':'不适用'}
    lines=['# '+('Official feature and hardware scope' if english else '官方功能与芯片支持范围'),'',
           '[中文](support.md) · [English](support.en.md)','',
           (f'Discovery scans {source_count} pinned runtime source files and official tutorials; {test_count} test/support files are retained separately. Rows are discovery, not accepted APIs or tested hardware.' if english else f'发现扫描固定版本的 {source_count} 个运行时源码文件与官方教程；另保留 {test_count} 个测试及配套文件。收录不代表 API 或硬件验收。'),'',
           ('Limitations: DeepCompile and elastic launch are explicitly rejected by this adapter. Complete training, multi-rank placement, numerical parity and performance remain unverified. ROCm and Ascend runners are not provided.' if english else '限制：adapter 明确拒绝 DeepCompile 与 elastic 启动。完整训练、多进程设备放置、数值对拍和性能仍未验收；尚无 ROCm 与 Ascend runner。'),'',
           ('Main rows cover user workflows, actual configuration classes/fields, optimizers, schedules and tutorials. Source-coverage rows below are implementation inventory awaiting refinement; they are not additional user capabilities. This scan does not prove exhaustive semantic coverage of every API.' if english else '主表覆盖用户流程、实际配置类及字段、优化器、调度与教程。源码覆盖附表仅用于追踪待细化实现，不计作额外用户功能；扫描不保证所有 API 语义均已完整枚举。'),'']
    groups=[('官方用户功能主表','Official user capability matrix',[c for c in scope['cases'] if c.get('section')=='official' and not c['id'].startswith('source-')]),
            ('源码覆盖附表（待细化）','Source coverage appendix (awaiting refinement)',[c for c in scope['cases'] if c.get('section')=='official' and c['id'].startswith('source-')]),
            ('原测试验证场景（保留证据）','Existing validation scenarios (evidence preserved)',[c for c in scope['cases'] if c.get('section')!='official'])]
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
    lines += ['## '+('Adapter host contract appendix' if english else 'Adapter host 契约附表'),'',
              ('These controlled fixtures are host contracts only. They never promote a main-table device cell.' if english else '以下受控 fixtures 只验证 host 契约，不能将主表任何设备状态提升为通过。'),'',
              '| '+('Contract' if english else '契约')+' | '+('Local test source' if english else '本仓测试来源')+' |','|---|---|',
              '| version / source / ownership / rollback | [test_contract.py](../tests/test_contract.py) |',
              '| norm forwarding / finite checks | [tests](../tests) |',
              '| official coverage / stale evidence rejection | [test_tools.py](../tests/test_tools.py) |','',
              ('Run `python tools/feature_inventory.py --update` to add newly discovered entries as unverified, then `python tools/support_matrix.py --update`. Removal/narrowing needs an explicit review reason; existing evidence is preserved. [Record schema](../support/README.en.md) · [Testing](testing.en.md).' if english else '运行 `python tools/feature_inventory.py --update` 将新增入口登记为未验证，再运行 `python tools/support_matrix.py --update`。删除或缩小来源必须提供显式审核原因；保留既有证据。[字段说明](../support/README.md) · [测试](testing.md)。'),'']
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
