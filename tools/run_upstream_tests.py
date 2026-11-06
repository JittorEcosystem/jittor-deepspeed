"""Execute selected original DeepSpeed tests with identity and device evidence."""
import argparse
from contextlib import ExitStack
import json
import os
import shutil
import tempfile
from pathlib import Path
import sys
from upstream_inventory import ROOT, SNAPSHOT, check
from runtime_support import execution, finish, prepare_output, write_record


def prepare_test_tree(target):
    # Original conftest prepends its parent to sys.path. Stage tests alone so the
    # reference runtime snapshot cannot shadow the installed distribution.
    shutil.copytree(SNAPSHOT / 'tests', target / 'tests', ignore=shutil.ignore_patterns('__pycache__', '.pytest_cache'))
    return target


def real_pass(reports):
    return any(r['when'] == 'call' and r['outcome'] == 'passed' and not r.get('wasxfail') for r in reports)


def suite_targets(files, nodes):
    if not nodes:
        return files
    for node in nodes:
        path, sep, name = node.partition('::')
        if path not in files or not sep or not all(name.split('::')):
            raise ValueError('Expected a test node in the selected official suite: ' + node)
    if len(set(nodes)) != len(nodes):
        raise ValueError('Duplicate official test node')
    return nodes


def all_nodes_passed(nodes, record):
    if set(nodes) != set(record['collected']):
        return False
    for node in nodes:
        reports = [row for row in record['reports'] if row['nodeid'] == node]
        if {row['when'] for row in reports} != {'setup', 'call', 'teardown'}:
            return False
        if any(row['outcome'] != 'passed' or row.get('wasxfail') for row in reports):
            return False
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('jittor', 'torch'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--suite', choices=('config', 'engine', 'zero'), default='config')
    parser.add_argument('--node', action='append', default=[], help='Exact pytest node ID in the selected suite (repeatable)')
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args()
    output = prepare_output(args.evidence)
    lock = check()
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())
    selected = suites['suites'][args.suite]['tests']
    targets = suite_targets(selected, args.node)
    record = {'kind': 'official_tests', 'suite': args.suite, 'selected_files': selected,
              'upstream_commit': lock['commit'], 'collected': [], 'reports': [], 'collection_errors': [], 'exit_code': 1}
    if args.node:
        record['requested_nodes'] = list(args.node)
    class Evidence:
        def pytest_collection_finish(self, session):
            record['collected'] = [item.nodeid for item in session.items]
        def pytest_collectreport(self, report):
            if report.failed:
                record['collection_errors'].append({'nodeid': report.nodeid, 'error': str(report.longrepr)})
        def pytest_runtest_logreport(self, report):
            record['reports'].append({'nodeid': report.nodeid, 'when': report.when, 'outcome': report.outcome,
                                      'wasxfail': getattr(report, 'wasxfail', None), 'detail': str(report.longrepr) if report.longrepr else None})
    try:
        with ExitStack() as stack:
            torch, jt, _ = execution(args.backend, args.device, stack, record)
            os.environ.pop("PYTEST_ADDOPTS", None)
            os.environ.pop("PYTEST_PLUGINS", None)
            os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
            import pytest
            test_root = prepare_test_tree(Path(stack.enter_context(tempfile.TemporaryDirectory(dir=output.parent))))
            sys.path.insert(0, str(test_root / 'tests'))
            record['exit_code'] = int(pytest.main(['--rootdir', str(test_root), '--confcutdir', str(test_root),
                '-c', str(test_root / 'tests/pytest.ini'), '-p', 'no:cacheprovider', '-q', *[str(test_root / path) for path in targets]], plugins=[Evidence()]))
            if not record['collected'] or not real_pass(record['reports']):
                record['exit_code'] = 1
            if args.node and not all_nodes_passed(args.node, record):
                record['exit_code'] = 1
            finish(torch, jt, args.backend, args.device, record)
        return record['exit_code']
    except Exception as error:
        record.update(exit_code=1, error_type=type(error).__name__, error=str(error))
        raise
    finally:
        write_record(output, record)


if __name__ == '__main__':
    raise SystemExit(main())
