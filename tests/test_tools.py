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
    catalog = {'upstream_commit': 'abc', 'entries': [{'id': 'test'}]}
    claim = {'status': 'supported', 'run_id': 'run', 'hardware': ['CPU']}
    case = {'id': 'case', 'catalog_refs': ['test'], 'test_nodes': ['test.py::test_x'],
            'backends': {b: {'status': 'unverified'} for b in matrix.BACKENDS}}
    case['backends']['cpu'] = claim
    scope = {'upstream_commit': 'abc', 'cases': [case]}
    run = {'kind': 'official_tests', 'backend': 'jittor', 'requested_device': 'cpu', 'hardware': 'CPU',
           'probe_device': 'cpu', 'fallback_before': 0, 'fallback_after': 0, 'versions': {'integration': '2.0.0.dev1', 'compat': '2.0.2', 'jittor': '2.0.2', 'deepspeed': '0.19.7'},
           'adapter_runtime_sha256': runtime.runtime_inventory(ROOT / 'jittor_deepspeed'),
           'exit_code': 0, 'upstream_commit': 'abc', 'collected': ['test.py::test_x'],
           'reports': [{'nodeid': 'test.py::test_x', 'when': p, 'outcome': 'passed'} for p in ['setup','call','teardown']]}
    return scope, {'runtime_runs': {'run': run}}, catalog


def test_evidence_accepts_exact_pass():
    matrix.validate(*evidence())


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
