"""Host-only negative controls for source, evidence and benchmark tools."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import upstream_inventory as inventory
import support_matrix as matrix
import benchmark_training as benchmark
import runtime_support as runtime
from run_upstream_tests import real_pass


def test_inventory_and_metadata():
    inventory.check()


@pytest.mark.parametrize('mutation', ['change', 'delete', 'add'])
def test_snapshot_rejects_tamper(tmp_path, monkeypatch, mutation):
    path = tmp_path / 'snapshot'
    path.mkdir()
    (path / 'test_a.py').write_text('original')
    fake = tmp_path / 'upstream'
    fake.mkdir()
    (fake / 'lock.json').write_text(json.dumps({'files': {'test_a.py': inventory.digest(path / 'test_a.py')}}))
    monkeypatch.setattr(inventory, 'ROOT', tmp_path)
    monkeypatch.setattr(inventory, 'SNAPSHOT', path)
    monkeypatch.setattr(inventory, 'check_metadata', lambda _: None)
    if mutation == 'change':
        (path / 'test_a.py').write_text('tampered')
    elif mutation == 'delete':
        (path / 'test_a.py').unlink()
    else:
        (path / 'extra.py').write_text('extra')
    with pytest.raises(ValueError, match='snapshot'):
        inventory.check()


def evidence():
    metadata = json.loads((ROOT / 'compatibility.json').read_text())
    versions = {**metadata['framework_versions'],
                'integration': metadata['integration_version'],
                'deepspeed': metadata['upstream']['version']}
    catalog = {'upstream_commit': 'abc', 'entries': [{'id': 'test'}]}
    claim = {'status': 'supported', 'run_id': 'run', 'hardware': ['CPU']}
    case = {'id': 'case', 'catalog_refs': ['test'], 'test_nodes': ['test.py::test_x'],
            'backends': {b: {'status': 'unverified'} for b in matrix.BACKENDS}}
    case['backends']['cpu'] = claim
    scope = {'upstream_commit': 'abc', 'cases': [case]}
    run = {'kind': 'official_tests', 'backend': 'jittor', 'requested_device': 'cpu', 'hardware': 'CPU',
           'probe_device': 'cpu', 'fallback_before': 0, 'fallback_after': 0, 'versions': versions,
           'adapter_runtime_sha256': runtime.runtime_inventory(ROOT / 'jittor_deepspeed'),
           'exit_code': 0, 'upstream_commit': 'abc', 'collected': ['test.py::test_x'],
           'reports': [{'nodeid': 'test.py::test_x', 'when': p, 'outcome': 'passed'} for p in ['setup','call','teardown']]}
    return scope, {'runtime_runs': {'run': run}}, catalog


def test_evidence_accepts_exact_pass():
    matrix.validate(*evidence())


@pytest.mark.parametrize('recorded_bootstrap', [
    '1a646b05d344f7fb83c69082ea1a7fd31792337fc2149769247c4afe47f916b3',
    '42185365e6381582cfc97f0eb7b46ce0b6931fad95499224347e0b41f65d60a4',
    'dbdc3bacced513762b73fc86f7e74724bf81882804eca2004ee763af35082792',
])
def test_previous_runtime_evidence_requires_pinned_upgrade(monkeypatch, recorded_bootstrap):
    # Exercise the pinned historical upgrade with its actual inventory.
    _, _, _, info = matrix._published_snapshot()
    monkeypatch.setattr(matrix, "runtime_inventory", lambda root: dict(info["base_runtime_sha256"]))
    scope, results, catalog = evidence()
    results["runtime_runs"]["run"]["adapter_runtime_sha256"] = matrix.runtime_inventory(ROOT)
    recorded = results['runtime_runs']['run']['adapter_runtime_sha256']
    recorded.pop('_deepcompile.py')
    recorded['bootstrap.py'] = recorded_bootstrap
    matrix.validate(scope, results, catalog)
    original_inventory = matrix.runtime_inventory
    monkeypatch.setattr(matrix, 'runtime_inventory', lambda root: {
        **original_inventory(root), 'bootstrap.py': 'another source edit'})
    with pytest.raises(ValueError, match='Adapter runtime inventory'):
        matrix.validate(scope, results, catalog)
    monkeypatch.setattr(matrix, 'runtime_inventory', original_inventory)
    recorded['bootstrap.py'] = 'unreviewed historical runtime'
    with pytest.raises(ValueError, match='Adapter runtime inventory'):
        matrix.validate(scope, results, catalog)


def test_previous_runtime_evidence_requires_exact_deepcompile_upgrade(monkeypatch):
    # Exercise the pinned historical upgrade with its actual inventory.
    _, _, _, info = matrix._published_snapshot()
    monkeypatch.setattr(matrix, "runtime_inventory", lambda root: dict(info["base_runtime_sha256"]))
    scope, results, catalog = evidence()
    results["runtime_runs"]["run"]["adapter_runtime_sha256"] = matrix.runtime_inventory(ROOT)
    recorded = results['runtime_runs']['run']['adapter_runtime_sha256']
    recorded.pop('_deepcompile.py')
    recorded['bootstrap.py'] = '42185365e6381582cfc97f0eb7b46ce0b6931fad95499224347e0b41f65d60a4'
    matrix.validate(scope, results, catalog)
    original_inventory = matrix.runtime_inventory
    current = original_inventory(ROOT / 'jittor_deepspeed')
    monkeypatch.setattr(matrix, 'runtime_inventory', lambda root: {
        **current, '_deepcompile.py': 'another source edit'})
    with pytest.raises(ValueError, match='Adapter runtime inventory'):
        matrix.validate(scope, results, catalog)


@pytest.mark.parametrize('mutation', ['host', 'device', 'hardware', 'source', 'skip', 'xfail', 'teardown', 'missing', 'unknown', 'backend'])
def test_evidence_rejects_unproven_claim(mutation):
    scope, results, catalog = evidence()
    run = results['runtime_runs']['run']
    if mutation == 'host': run['kind'] = 'controlled_fixtures'
    if mutation == 'device': run['requested_device'] = 'cuda'
    if mutation == 'hardware': run['hardware'] = 'other'
    if mutation == 'source': run['upstream_commit'] = 'other'
    if mutation == 'skip': run['reports'][1]['outcome'] = 'skipped'
    if mutation == 'xfail': run['reports'][1]['wasxfail'] = 'known defect'
    if mutation == 'teardown': run['reports'][2]['outcome'] = 'failed'
    if mutation == 'missing': run['reports'].pop(1)
    if mutation == 'unknown': scope['cases'][0]['catalog_refs'] = ['unknown']
    if mutation == 'backend': del scope['cases'][0]['backends']['ascend']
    with pytest.raises(ValueError): matrix.validate(scope, results, catalog)


@pytest.mark.parametrize('reports', [[], [{'when':'call','outcome':'skipped'}], [{'when':'setup','outcome':'passed'}], [{'when':'call','outcome':'passed','wasxfail':'reason'}]])
def test_no_real_assertions_is_not_success(reports):
    assert not real_pass(reports)


@pytest.mark.parametrize('durations', [[], [0], [-1], [float('nan')], [float('inf')]])
def test_invalid_timings(durations):
    with pytest.raises(ValueError): benchmark.summarize(durations, 8)


def test_scenario_and_metrics():
    assert benchmark.config_for('zero2', 8)['zero_optimization']['stage'] == 2
    assert benchmark.config_for('basic', 8)['zero_optimization']['stage'] == 0
    assert benchmark.config_for('accumulation', 8)['train_batch_size'] == 32
    assert benchmark.summarize([1, 3], 8)['samples_per_second'] == 4


@pytest.mark.parametrize('key,value', [('steps',0), ('batch_size',-1), ('hidden_size',0), ('warmup',-1)])
def test_invalid_dimensions(key, value):
    args = SimpleNamespace(steps=1, batch_size=8, hidden_size=16, warmup=0)
    setattr(args, key, value)
    with pytest.raises(ValueError): benchmark.validate_args(args)


def test_oracle_rejects_shim():
    class Var: pass
    class Tensor(Var): pass
    with pytest.raises(RuntimeError): runtime.verify_backend(SimpleNamespace(Tensor=Tensor), 'torch', SimpleNamespace(Var=Var))
    with pytest.raises(RuntimeError): runtime.verify_backend(SimpleNamespace(Tensor=object), 'jittor', SimpleNamespace(Var=Var))


def test_output_boundaries(tmp_path):
    with pytest.raises(ValueError): runtime.prepare_output(ROOT / 'result.json')
    path = tmp_path / 'result.json'
    path.write_text('keep')
    with pytest.raises(FileExistsError): runtime.prepare_output(path)
    assert path.read_text() == 'keep'


@pytest.mark.parametrize('script', ['tools/upstream_inventory.py','tools/support_matrix.py','tools/run_upstream_tests.py','tools/benchmark_training.py','examples/train.py'])
def test_cli_help_without_runtime(script):
    result = subprocess.run([sys.executable, str(ROOT / script), '--help'], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert 'usage:' in result.stdout


@pytest.mark.parametrize('key,value', [('probe_device','cuda'),('fallback_after',1),('fallback_before',None),('versions',{})])
def test_evidence_requires_probe_and_fallback(key, value):
    scope, results, catalog = evidence()
    results['runtime_runs']['run'][key] = value
    with pytest.raises(ValueError): matrix.validate(scope, results, catalog)


@pytest.mark.parametrize('key,value', [('framework_commit','bad'),('integration_version','bad')])
def test_metadata_rejects_drift(tmp_path, monkeypatch, key, value):
    import shutil
    (tmp_path / 'jittor_deepspeed').mkdir()
    for name in ['compatibility.json', 'pyproject.toml', 'jittor_deepspeed/bootstrap.py']:
        shutil.copyfile(ROOT / name, tmp_path / name)
    metadata = json.loads((tmp_path / 'compatibility.json').read_text())
    metadata[key] = value
    (tmp_path / 'compatibility.json').write_text(json.dumps(metadata))
    monkeypatch.setattr(inventory, 'ROOT', tmp_path)
    with pytest.raises(ValueError): inventory.check_metadata(json.loads((ROOT / 'upstream/lock.json').read_text()))


def test_missing_teardown_is_not_evidence():
    scope, results, catalog = evidence()
    results['runtime_runs']['run']['reports'].pop()
    with pytest.raises(ValueError): matrix.validate(scope, results, catalog)


@pytest.mark.parametrize('key', ['integration','compat','jittor','deepspeed'])
@pytest.mark.parametrize('value', ['old', None])
def test_support_rejects_stale_or_missing_versions(key, value):
    scope, results, catalog = evidence()
    results['runtime_runs']['run']['versions'][key] = value
    with pytest.raises(ValueError): matrix.validate(scope, results, catalog)


def test_support_rejects_extra_hardware():
    scope, results, catalog = evidence()
    scope['cases'][0]['backends']['cpu']['hardware'].append('Untested CPU')
    with pytest.raises(ValueError): matrix.validate(scope, results, catalog)


@pytest.mark.parametrize('mutation', ['changed','missing','added'])
def test_support_binds_exact_adapter_runtime(mutation):
    scope, results, catalog = evidence()
    inventory = results['runtime_runs']['run']['adapter_runtime_sha256']
    if mutation == 'changed': inventory['_norm.py'] = 'old'
    elif mutation == 'missing': inventory.pop('_norm.py')
    else: inventory['unmeasured.py'] = 'new'
    with pytest.raises(ValueError): matrix.validate(scope, results, catalog)


def test_runtime_inventory_detects_nonbootstrap_change(tmp_path):
    (tmp_path / '__init__.py').write_text('')
    implementation = tmp_path / '_norm.py'
    implementation.write_text('before')
    first = runtime.runtime_inventory(tmp_path)
    implementation.write_text('after')
    assert runtime.runtime_inventory(tmp_path) != first
    (tmp_path / 'extra.py').write_text('')
    assert set(runtime.runtime_inventory(tmp_path)) == {'__init__.py', '_norm.py', 'extra.py'}
    implementation.unlink()
    assert '_norm.py' not in runtime.runtime_inventory(tmp_path)

import feature_inventory as features


def test_discovery_contains_official_tests_examples_and_runnable_cli():
    catalog = json.loads((ROOT / 'upstream/catalog.json').read_text())
    discovered = features.discover(catalog)
    covered = {ref for row in discovered for ref in row['catalog_refs']}
    assert {e['id'] for e in catalog['entries'] if e['kind']=='test_file'} <= covered
    assert all(row['group'] in ('tests','cli','examples') for row in discovered)
    assert any(row['title']=='deepspeed/launcher/runner.py' for row in discovered)
    assert not any('config.py' in row['title'] and row['group']=='cli' for row in discovered)
    features.check_scope(json.loads((ROOT / 'support/scope.json').read_text()), catalog)


def feature_case():
    return {'id':'official-example','title':'示例','title_en':'Example','catalog_refs':['source:x'], 'section':'official','detail':''}


def test_new_entry_is_unverified_and_existing_evidence_retained():
    spec = feature_case()
    scope = features.reconcile({'cases':[]}, [spec])
    assert all(c['status']=='unverified' for c in scope['cases'][0]['backends'].values())
    scope['cases'][0]['test_nodes']=['measured::node']
    scope['cases'][0]['backends']['cpu']={'status':'supported','run_id':'historical'}
    updated = features.reconcile(scope,[spec])
    assert updated == scope


@pytest.mark.parametrize('change', ['removed','narrowed'])
def test_source_removal_requires_explicit_review(change):
    spec = feature_case(); spec['catalog_refs'].append('source:y')
    scope = features.reconcile({'cases':[]},[spec])
    desired=[] if change=='removed' else [feature_case()]
    with pytest.raises(ValueError, match='review-removals'): features.reconcile(scope,desired)
    reviewed=features.reconcile(scope,desired,'Reviewed upstream removal')
    assert reviewed['reviewed_removals'][0]['reason']=='Reviewed upstream removal'


def test_accepted_scope_cannot_silently_expand():
    spec=feature_case();scope=features.reconcile({'cases':[]},[spec])
    scope['cases'][0]['backends']['cpu']={'status':'supported'}
    spec['catalog_refs'].append('source:new')
    with pytest.raises(ValueError,match='Accepted'):features.reconcile(scope,[spec])


@pytest.mark.parametrize('change',['missing','extra','stale'])
def test_ci_rejects_incomplete_capability_scope(change):
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    scope=json.loads((ROOT/'support/scope.json').read_text())
    if change=='missing':scope['cases'].pop(0)
    elif change=='extra':scope['cases'].append(feature_case())
    else:scope['cases'][0]['catalog_refs']=[]
    with pytest.raises(ValueError,match='coverage'): features.check_scope(scope,catalog)


def test_new_config_class_is_not_a_support_entry(tmp_path, monkeypatch):
    path='deepspeed/new/config.py'
    target=tmp_path/path;target.parent.mkdir(parents=True)
    target.write_text('raise RuntimeError("must never import")\nclass NewFeature:\n    enabled: bool = False\n')
    monkeypatch.setattr(features,'SNAPSHOT',tmp_path)
    assert features.discover({'entries':[{'source':path,'id':'runtime_source:'+path,'kind':'runtime_source'}]}) == []


def test_cli_discovery_rejects_missing_arguments_and_helpers(tmp_path, monkeypatch):
    path='deepspeed/utils/new_cli.py';target=tmp_path/path;target.parent.mkdir(parents=True)
    monkeypatch.setattr(features,'SNAPSHOT',tmp_path)
    for text, expected in [
        ('def main(required): pass\nif __name__ == "__main__":\n    main()\n', False),
        ('def main(required): pass\nif __name__ == "__main__":\n    main("input")\n', True),
        ('def helper(): pass\n', False)]:
        target.write_text(text)
        assert features.runnable_cli(path) is expected


def test_new_official_test_is_discovered_without_execution():
    path='tests/unit/new/test_new.py'
    rows=features.discover({'entries':[{'source':path,'id':'test_file:'+path,'kind':'test_file'}]})
    assert len(rows)==1 and rows[0]['group']=='tests'


def test_official_staging_never_shadows_installed_runtime(tmp_path):
    from run_upstream_tests import prepare_test_tree
    target=prepare_test_tree(tmp_path)
    assert not (target/'deepspeed').exists()
    expected={p.relative_to(inventory.SNAPSHOT/'tests'):inventory.digest(p) for p in (inventory.SNAPSHOT/'tests').rglob('*') if p.is_file() and '__pycache__' not in p.parts}
    actual={p.relative_to(target/'tests'):inventory.digest(p) for p in (target/'tests').rglob('*') if p.is_file()}
    assert actual == expected


@pytest.mark.parametrize('english', [False, True])
def test_support_is_concise_and_links_every_chip_to_validation(english):
    import re
    import validation_report as report
    scope=json.loads((ROOT/'support/scope.json').read_text())
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    rendered=matrix.render(scope,catalog,english)
    ledger=report.render(matrix.tasks(scope,catalog),results,english)
    anchors=re.findall(r'<a id="([^"]+)"></a>',ledger)
    links=re.findall(r'validation(?:\.en)?\.md#([^)]+)',rendered)
    assert len(links)==3 * len(matrix.tasks(scope,catalog)) and set(links)<=set(anchors)
    assert len(anchors)==len(set(anchors))
    assert 'L2' not in rendered and 'Host:' not in rendered
    assert ('| [Unit tests](testing.en.md)' if english else '| [单测](testing.md)') in rendered
    assert 'zero_to_fp32.py]' not in rendered
    assert '## Official tests' not in rendered
    assert ('execution-results' in ledger) == bool(results['runtime_runs'])
    assert 'Host contracts:' not in ledger and '主机契约' not in ledger
    assert 'No runtime executions recorded' not in ledger and '尚未登记实际运行验收记录' not in ledger
    rows=[line for line in rendered.splitlines() if line.startswith('| [')]
    assert ('Unit tests' if english else '单测') in rows[0]
    assert len(rows)==1+sum(e['kind']=='example_directory' for e in catalog['entries'])
    assert all('/DeepSpeedExamples/tree/' in row for row in rows[1:])


@pytest.mark.parametrize('english,label', [(False, '已验证'), (True, 'Verified')])
def test_supported_example_is_visible_without_promoting_unit_subset(english, label):
    import validation_report as report
    example = {'group': 'examples', 'test_nodes': ['node'],
               'backends': {'cuda': {'status': 'supported'}}}
    unit = {'group': 'tests', 'test_nodes': ['node'],
            'backends': {'cuda': {'status': 'supported'}}}
    task = {'id': 'official-examples:training/demo', 'cases': [example]}
    assert report.status(task['cases'], 'cuda') == 'supported'
    assert label in report.cell(task, 'cuda', english)
    assert report.status([unit], 'cuda') == 'partial'


def test_public_cli_rows_require_tutorial_usage_and_exclude_diagnostics():
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    rows=[row for row in features.discover(catalog) if row['group']=='cli']
    assert {row['title'] for row in rows} == set(features.CLI_GUIDES)
    assert all(len(row['catalog_refs'])==2 and row['catalog_refs'][1].startswith('tutorial:') for row in rows)
    assert not any('env_report' in row['title'] or 'nvme' in row['title'] or 'helper' in row['title'] for row in rows)


def test_unit_test_aggregate_never_promotes_subset_to_full_support():
    cases=[{'backends':{'cpu':{'status':status}}} for status in ('unverified','unverified')]
    assert matrix.aggregate_tests(cases,'cpu')=='unverified'
    cases[0]['backends']['cpu']['status']='supported'
    assert matrix.aggregate_tests(cases,'cpu')=='partial'
    cases[1]['backends']['cpu']['status']='supported'
    assert matrix.aggregate_tests(cases,'cpu')=='partial'
    assert matrix.aggregate_tests([],'cpu')=='unverified'


def test_cli_tasks_group_export_variants_without_losing_entries():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    cases=[c for c in scope['cases'] if c.get('group')=='cli']
    groups=matrix.cli_tasks(cases)
    assert len(groups)==3
    assert sorted(c['id'] for _, members in groups for c in members)==sorted(c['id'] for c in cases)
    export=next(members for titles,members in groups if titles[1]=='ZeRO weight export')
    assert len(export)==2
    export[0]['backends']['cpu']={'status':'supported','hardware':['cpu']}
    assert matrix.task_status(export,'cpu')=='partial'
    export[1]['backends']['cpu']={'status':'supported','hardware':['other-cpu']}
    assert matrix.task_status(export,'cpu')=='partial'
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    for english in (False,True):
        text=matrix.render(scope,catalog,english)
        assert ('[ZeRO weight export]' if english else '[ZeRO 权重导出]') not in text


def test_representative_configuration_acceptance_is_explicit():
    english=matrix.acceptance(True)
    chinese=matrix.acceptance(False)
    assert 'Acceptance covers the selected configuration' in english
    assert 'scripts remain unverified' in english
    assert 'Partial coverage preserves the accepted representative result' in english
    assert '验收覆盖选定配置' in chinese
    assert '其他模型、精度、设备和脚本保持未验证' in chinese
    assert '实际出现的失败须记录并解决' in chinese


def ledger_inputs():
    import validation_report as report
    scope=json.loads((ROOT/'support/scope.json').read_text())
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    results=json.loads((ROOT/'support/results.json').read_text())
    return report, matrix.tasks(scope,catalog), results


def test_validation_preserves_plan_failed_and_not_applicable_records():
    report,tasks,results=ledger_inputs()
    case=tasks[-1]['cases'][0]
    claim=case['backends']['cpu']
    claim.update(status='blocked',run_id='failed_run',selection=dict(reason='fits CPU',target_level='L1',command='candidate command',reference_command='reference command'))
    case['limitations']='selected checkpoint cannot load'
    results['runtime_runs']['failed_run']=dict(backend='jittor',requested_device='cpu',exit_code=1,hardware='CPU',reports=[],collected=[],collection_errors=['load failed'])
    text=report.render(tasks,results,True)
    assert 'Failed run' in text and 'fits CPU' in text and 'selected checkpoint cannot load' in text
    assert '| CPU |' in text
    assert '#execution-failed-run' in text
    assert report.status(tasks[-1]['cases'],'cpu')=='blocked'
    claim.clear();claim.update(status='not_applicable',scope='No differentiable operation')
    text=report.render(tasks,results,True)
    assert 'Not applicable' in text and 'No differentiable operation' in text


@pytest.mark.parametrize('fault',['missing_run','wrong_device','bad_selection','fake_pass'])
def test_validation_rejects_false_execution_claims(fault):
    report,tasks,results=ledger_inputs();case=tasks[-1]['cases'][0];claim=case['backends']['cpu']
    claim.update(run_id='record')
    if fault=='wrong_device':results['runtime_runs']['record']=dict(backend='jittor',requested_device='cuda')
    elif fault=='bad_selection':claim['selection']={'reason':'only one field'}
    elif fault=='fake_pass':claim['status']='supported'
    with pytest.raises(ValueError):report.render(tasks,results,True)


def test_names_and_anchors_require_complete_unique_mapping():
    report,tasks,results=ledger_inputs()
    scope=json.loads((ROOT/'support/scope.json').read_text());catalog=json.loads((ROOT/'upstream/catalog.json').read_text());names=json.loads((ROOT/'support/tasks.json').read_text())
    names.pop(next(iter(names)))
    with pytest.raises(ValueError):report.make_tasks(scope,catalog,names,matrix.cli_tasks)
    with pytest.raises(ValueError,match='anchors'):
        results['runtime_runs']={'same_a':{},'same-a':{}}
        report.execution_sections(results,True)


def test_hand_edited_validation_fails_existing_generator_check(tmp_path,monkeypatch):
    import shutil
    for folder in ('support','docs','jittor_deepspeed'):
        shutil.copytree(ROOT/folder,tmp_path/folder)
    (tmp_path/'upstream').mkdir()
    shutil.copy(ROOT/'upstream/catalog.json',tmp_path/'upstream/catalog.json')
    shutil.copy(ROOT/'upstream/examples-lock.json',tmp_path/'upstream/examples-lock.json')
    shutil.copy(ROOT/'compatibility.json',tmp_path/'compatibility.json')
    monkeypatch.setattr(matrix,'ROOT',tmp_path)
    monkeypatch.setattr(sys,'argv',['support_matrix.py'])
    matrix.main()
    p=tmp_path/'docs/validation.md';p.write_text(p.read_text()+'Edited status')
    with pytest.raises(ValueError,match='Validation document is stale'):matrix.main()


def test_example_claim_requires_its_own_source_pin():
    scope, results, catalog = evidence()
    scope['cases'][0]['group'] = 'examples'
    with pytest.raises(ValueError, match='DeepSpeedExamples'):
        matrix.validate(scope, results, catalog)


def test_support_rejects_missing_example_directory():
    scope=json.loads((ROOT/'support/scope.json').read_text())
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    example=next(case for case in scope['cases'] if case.get('group')=='examples')
    scope['cases'].remove(example)
    with pytest.raises(ValueError,match='every official example'):
        matrix.tasks(scope,catalog)


@pytest.mark.parametrize('english', [False, True])
def test_planned_configuration_does_not_link_to_absent_execution_summary(english):
    report,tasks,results=ledger_inputs()
    # Isolate the planned task from real runs recorded by other tasks.
    results['runtime_runs'].clear()
    task=next(t for t in tasks if t["id"]=="official-examples:training/cifar")
    for case in task["cases"]:
        case["backends"] = {device: {"status": "unverified"} for device in case["backends"]}
    task['cases'][0]['backends']['cpu']['selection']=dict(reason='fits CPU',target_level='L1',command='candidate',reference_command='reference')
    text=report.render([task],results,english)
    assert 'fits CPU' in text
    assert '(#execution-results)' not in text
    assert 'Partially verified' not in text and '部分验证' not in text


@pytest.mark.parametrize('english', [False, True])
def test_known_configuration_limit_preserves_backend_specific_status(english):
    report,tasks,results=ledger_inputs()
    task=next(t for t in tasks if t['id']=='official-examples:benchmarks/deepcompile')
    assert report.status(task['cases'],'cuda')=='supported'
    assert all(report.status(task['cases'],device)=='unverified' for device in ('cpu','rocm'))
    assert report.status(task['cases'],'ascend')=='unsupported'
    text=report.render([task],results,english)
    assert '2.217293e-4' in text and '2.568066e-3' in text
    assert 'NVIDIA GeForce RTX 4090' in text
    scope=json.loads((ROOT/'support/scope.json').read_text())
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    refreshed=features.reconcile(scope,features.discover(catalog))
    old=next(c for c in scope['cases'] if c['id']==task['id'])
    new=next(c for c in refreshed['cases'] if c['id']==task['id'])
    assert old['backends'] == new['backends']
    assert old['test_nodes'] == new['test_nodes']


def test_accelerator_evidence_does_not_require_cpu_acceptance():
    scope,results,catalog=evidence()
    claim=scope['cases'][0]['backends'].pop('cpu')
    claim['hardware']=['NVIDIA test device']
    scope['cases'][0]['backends'].update(cpu={'status':'unverified'},cuda=claim)
    results['runtime_runs']['run'].update(requested_device='cuda',probe_device='cuda:0',hardware='NVIDIA test device')
    matrix.validate(scope,results,catalog)


def test_official_node_selection_preserves_suite_boundary():
    from run_upstream_tests import suite_targets
    files = ['tests/unit/runtime/test_ds_initialize.py']
    node = files[0] + '::TestClientOptimizer::test[None]'
    assert suite_targets(files, []) == files
    assert suite_targets(files, [node]) == [node]
    for invalid in ([node, node], [files[0]], [files[0] + '::'],
                    [files[0] + '::Class::'], ['../elsewhere.py::test']):
        with pytest.raises(ValueError):
            suite_targets(files, invalid)


def test_selected_nodes_require_a_real_complete_pass():
    from run_upstream_tests import all_nodes_passed
    phases = [{'nodeid': 'test_x', 'when': phase, 'outcome': 'passed'}
              for phase in ('setup', 'call', 'teardown')]
    record = {'collected': ['test_x'], 'reports': phases}
    assert all_nodes_passed(['test_x'], record)
    assert not all_nodes_passed(['test_x', 'test_y'], record)
    for failure in ({'outcome': 'skipped'}, {'wasxfail': 'expected failure'}):
        assert not all_nodes_passed(['test_x'], dict(record, reports=[phases[0], dict(phases[1], **failure), phases[2]]))
    assert not all_nodes_passed(['test_x'], dict(record, reports=phases[:2]))


def test_example_pipeline_device_evidence():
    from run_official_example import pipeline_parameter_devices
    model = SimpleNamespace(parameters=lambda: [SimpleNamespace(device="cuda:0")])
    cpu = SimpleNamespace(parameters=lambda: [SimpleNamespace(device="cpu")])
    diffusion = SimpleNamespace(components={"unet": model, "tokenizer": object(), "vae": cpu})
    assert pipeline_parameter_devices(None) == []
    assert pipeline_parameter_devices(SimpleNamespace(model=model)) == ["cuda"]
    assert pipeline_parameter_devices(SimpleNamespace(module=diffusion)) == ["cpu", "cuda"]
    with pytest.raises(ValueError, match="No pipeline parameters"):
        pipeline_parameter_devices(SimpleNamespace(components={"tokenizer": object()}))


def test_example_outputs_distinguishes_training_and_generation():
    from types import SimpleNamespace
    from run_official_example import example_outputs

    torch = SimpleNamespace(is_tensor=lambda obj: isinstance(obj, SimpleNamespace))
    tensor = SimpleNamespace(device="cuda:0", dtype="torch.float32", shape=(4,))
    assert example_outputs(torch, tensor) == {
        "output_tensor": {"shape": [4], "dtype": "torch.float32", "device": "cuda:0"}
    }
    assert example_outputs(torch, ["bonjour"]) == {"outputs": ["bonjour"]}
    assert example_outputs(torch, None) == {"outputs": None}
    with pytest.raises(ValueError, match="nonempty"):
        example_outputs(torch, [])
    tensor.device = "cpu"
    with pytest.raises(ValueError, match="CUDA"):
        example_outputs(torch, tensor)


def test_current_source_cannot_inherit_published_device_results(monkeypatch):
    scope, results, catalog, info = matrix._published_snapshot()
    with pytest.raises(ValueError, match="Adapter runtime inventory"):
        matrix.validate(scope, results, catalog)
    monkeypatch.setattr(matrix, "runtime_inventory", lambda root: {**info["current_runtime_sha256"],
                                                                 "unexpected.py": "f" * 64})
    with pytest.raises(ValueError, match="Unreviewed change"):
        matrix._published_snapshot()


@pytest.mark.parametrize("field", ["new_device_claims", "status", "base_commit", "base_runtime_sha256"])
def test_historical_claims_cannot_be_edited_or_promoted(tmp_path, monkeypatch, field):
    marker = ROOT / "support/source-qualification.json"
    info = json.loads(marker.read_bytes())
    info[field] = 1 if field == "new_device_claims" else "different"
    (tmp_path / "support").mkdir()
    (tmp_path / "support" / marker.name).write_text(json.dumps(info))
    monkeypatch.setattr(matrix, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="Published adapter identity"):
        matrix._published_snapshot()
