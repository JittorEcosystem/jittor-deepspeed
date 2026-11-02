"""Execute selected original DeepSpeed tests with identity and device evidence."""
import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from upstream_inventory import ROOT, SNAPSHOT, check
from runtime_support import execution, finish, prepare_output, write_record


def real_pass(reports):
    return any(r['when'] == 'call' and r['outcome'] == 'passed' and not r.get('wasxfail') for r in reports)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('jittor', 'torch'), required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--suite', choices=('config', 'engine', 'zero'), default='config')
    parser.add_argument('--evidence', required=True, type=Path)
    args = parser.parse_args()
    output = prepare_output(args.evidence)
    lock = check()
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())
    selected = suites['suites'][args.suite]['tests']
    record = {'kind': 'official_tests', 'suite': args.suite, 'selected_files': selected,
              'upstream_commit': lock['commit'], 'collected': [], 'reports': [], 'collection_errors': [], 'exit_code': 1}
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
            sys.path.insert(0, str(SNAPSHOT / 'tests'))
            record['exit_code'] = int(pytest.main(['--rootdir', str(SNAPSHOT), '--confcutdir', str(SNAPSHOT),
                '-c', str(SNAPSHOT / 'tests/pytest.ini'), '-p', 'no:cacheprovider', '-q', *[str(SNAPSHOT / path) for path in selected]], plugins=[Evidence()]))
            if not record['collected'] or not real_pass(record['reports']):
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
