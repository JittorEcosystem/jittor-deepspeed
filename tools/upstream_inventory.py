"""Check byte-preserved official sources and regenerate their discovery catalog."""
import argparse
import ast
import re
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT = ROOT / 'upstream/deepspeed'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def category(path):
    lowered = path.lower()
    for word in ('zero', 'offload', 'checkpoint', 'inference', 'optimizer', 'comm',
                 'compile', 'pipeline', 'activation', 'moe', 'precision'):
        if word in lowered:
            return word
    parts = path.split('/')
    return parts[2] if path.startswith('tests/unit/') and len(parts) > 3 else 'general'


def catalog(lock):
    entries = []
    for path in sorted(lock['files']):
        if path.startswith('tests/') and Path(path).name.startswith('test_') and path.endswith('.py'):
            kind = 'test_file'
        elif path.startswith('docs/_tutorials/') and path.endswith('.md'):
            kind = 'tutorial'
        elif path.startswith(('deepspeed/', 'accelerator/', 'op_builder/', 'csrc/')):
            kind = 'runtime_source'
        else:
            continue
        entries.append({'id': kind + ':' + path, 'kind': kind, 'category': category(path),
                        'source': path, 'url': lock['repository'] + '/blob/' + lock['commit'] + '/' + path})
    from examples_inventory import catalog_entries
    entries.extend(catalog_entries())
    return {'schema_version': 1, 'upstream_commit': lock['commit'],
            'interpretation': 'Discovery only; files and tutorials are not collected pytest nodes or accepted capabilities.',
            'entries': entries}


def check_metadata(lock):
    meta = json.loads((ROOT / 'compatibility.json').read_text())
    source = (ROOT / 'jittor_deepspeed/bootstrap.py').read_text()
    constants = {}
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id == 'SUPPORTED_VERSIONS':
                constants['SUPPORTED_VERSIONS'] = ast.literal_eval(node.value.args[0])
            if node.targets[0].id == 'UPSTREAM_COMMIT':
                constants[node.targets[0].id] = ast.literal_eval(node.value)
    project = (ROOT / 'pyproject.toml').read_text()
    if meta['upstream']['commit'] != lock['commit'] or constants['UPSTREAM_COMMIT'] != lock['commit']:
        raise ValueError('Upstream metadata commit drift')
    if 'deepspeed==' + meta['upstream']['version'] not in project or constants['SUPPORTED_VERSIONS'] != (meta['upstream']['version'],):
        raise ValueError('Upstream version drift')
    pins = re.findall(r'codeload.github.com/Jittor/jittor/tar.gz/([0-9a-f]{40})', project)
    if pins != [meta['framework_commit']] * 2 or 'version = "' + meta['integration_version'] + '"' not in project:
        raise ValueError('Framework or integration version drift')


def check(update=False):
    lock = json.loads((ROOT / 'upstream/lock.json').read_text())
    check_metadata(lock)
    actual = {p.relative_to(SNAPSHOT).as_posix(): digest(p) for p in SNAPSHOT.rglob('*')
              if p.is_file() and not {'__pycache__', '.pytest_cache'} & set(p.parts)}
    if actual != lock['files']:
        raise ValueError('Official snapshot has changed, missing or added files')
    expected = catalog(lock)
    target = ROOT / 'upstream/catalog.json'
    if update:
        target.write_text(json.dumps(expected, indent=2) + '\n')
    elif json.loads(target.read_text()) != expected:
        raise ValueError('Discovery catalog differs from fixed official sources')
    suites = json.loads((ROOT / 'support/upstream-suites.json').read_text())
    if suites['upstream_commit'] != lock['commit']:
        raise ValueError('Test selection differs from upstream pin')
    for suite in suites['suites'].values():
        for path in suite['tests']:
            if path not in lock['files'] or not path.startswith('tests/') or not path.endswith('.py'):
                raise ValueError('Selected official test is missing: ' + path)
    print('Official snapshot:', len(actual), 'files;', len(expected['entries']), 'discovery entries; no execution claims')
    return lock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--update-catalog', action='store_true')
    args = parser.parse_args()
    check(args.update_catalog)


if __name__ == '__main__':
    main()
