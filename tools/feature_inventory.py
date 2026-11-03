"""Discover pinned official user capabilities without importing DeepSpeed or Jittor."""
import argparse
import ast
import copy
import json
from pathlib import Path
from upstream_inventory import ROOT, SNAPSHOT


def runnable_cli(path):
    """Recognize standalone CLI guards, rejecting helpers and missing call arguments."""
    if not path.startswith(('deepspeed/launcher/', 'deepspeed/utils/', 'deepspeed/checkpoint/', 'deepspeed/nvme/', 'examples/')) and path != 'deepspeed/env_report.py':
        return False
    if not path.endswith('.py') or Path(path).name.startswith('_'):
        return False
    tree = ast.parse((SNAPSHOT/path).read_text())
    functions = {n.name:n for n in tree.body if isinstance(n, ast.FunctionDef)}
    for node in tree.body:
        if not isinstance(node, ast.If):
            continue
        test = node.test
        if not (isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == '__name__'
                and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)
                and len(test.comparators) == 1 and isinstance(test.comparators[0], ast.Constant)
                and test.comparators[0].value == '__main__'):
            continue
        # Only a direct module-owned function call is a verified launch entry.
        calls = [n.value for n in node.body if isinstance(n, ast.Expr) and isinstance(n.value, ast.Call)]
        for call in calls:
            if not isinstance(call.func, ast.Name) or call.func.id not in functions:
                continue
            target = functions[call.func.id]
            positional = target.args.posonlyargs + target.args.args
            required = positional[:len(positional)-len(target.args.defaults)]
            supplied = {a.arg for a in call.keywords} | {a.arg for a in positional[:len(call.args)]}
            if any(a.arg not in supplied for a in required):
                continue
            if any(default is None and arg.arg not in supplied for arg, default in zip(target.args.kwonlyargs, target.args.kw_defaults)):
                continue
            return True
    return False


# Curated user-facing commands with explicit fixed official tutorial usage.
# Diagnostics and internal worker launchers are not example/support entries.
CLI_GUIDES = {
    'deepspeed/launcher/runner.py': ('docs/_tutorials/getting-started.md', 'deepspeed --hostfile='),
    'deepspeed/utils/zero_to_fp32.py': ('docs/_tutorials/zero.md', 'zero_to_fp32.py'),
    'deepspeed/utils/zero_to_torch.py': ('docs/_tutorials/zero.md', 'zero_to_torch.py'),
    'deepspeed/checkpoint/ds_to_universal.py': ('docs/_tutorials/universal-checkpointing.md', 'ds_to_universal.py'),
}


def discover(catalog):
    records=[]
    entries={e['source']:e for e in catalog['entries']}
    for entry in sorted(catalog['entries'], key=lambda e:e['source']):
        path=entry['source']
        if entry['kind']=='test_file':
            group='tests'
            detail='pytest '+path
        elif entry['kind'] == 'example_directory':
            records.append(dict(id='official-examples:'+path, title=entry['title'], title_en=entry['title_en'],
                                catalog_refs=[entry['id']], section='official', group='examples',
                                detail=entry['detail']))
            continue
        elif entry['kind']=='runtime_source' and path in CLI_GUIDES and runnable_cli(path):
            guide, token = CLI_GUIDES[path]
            if guide not in entries or token not in (SNAPSHOT/guide).read_text():
                raise ValueError('Public CLI tutorial usage missing: '+path)
            group='cli'
            detail='python -m '+path.removesuffix('.py').replace('/','.')
        else:
            continue
        records.append(dict(id='official-'+group+':'+path, title=path, title_en=path,
                            catalog_refs=[entry['id']] + ([entries[CLI_GUIDES[path][0]]['id']] if group=='cli' else []), section='official', group=group, detail=detail))
    return sorted(records,key=lambda row:(row['group']!='tests',row['group'],row['id']))


def reconcile(scope, discovered, reason=None):
    """Preserve evidence, add unverified entries, refuse silent removals/source narrowing."""
    result = copy.deepcopy(scope)
    existing = {case['id']:case for case in result['cases'] if case.get('section') == 'official'}
    desired = {case['id']:case for case in discovered}
    removed = sorted(set(existing)-set(desired))
    narrowed = sorted(key for key in set(existing)&set(desired) if set(existing[key]['catalog_refs'])-set(desired[key]['catalog_refs']))
    if (removed or narrowed) and not reason:
        raise ValueError('Official capabilities removed/narrowed; explicit --review-removals reason required')
    if removed or narrowed:
        result.setdefault('reviewed_removals',[]).append({'reason':reason,'removed': [existing[k] for k in removed], 'narrowed': [existing[k] for k in narrowed]})
    updated=[]
    for spec in discovered:
        previous=existing.get(spec['id'])
        if previous:
            row=copy.deepcopy(previous)
            # Expanded source scope cannot inherit accepted support silently.
            changed=set(previous['catalog_refs']) != set(spec['catalog_refs']) or previous.get('detail') != spec.get('detail')
            if changed and any(c['status'] in ('supported','partial') for c in previous['backends'].values()):
                raise ValueError('Accepted capability source scope changed; split/review evidence before updating')
            row.update(spec)
        else:
            row={**copy.deepcopy(spec),'test_nodes':[], 'backends':{b:{'status':'unverified'} for b in ('cpu','cuda','rocm','ascend')}}
        updated.append(row)
    result['cases']=updated+[c for c in result['cases'] if c.get('section') != 'official']
    return result


def check_scope(scope,catalog):
    expected=discover(catalog)
    actual=[{k:c.get(k) for k in spec} for spec in expected for c in scope['cases'] if c['id']==spec['id'] and c.get('section')=='official']
    if actual != expected or len([c for c in scope['cases'] if c.get('section')=='official']) != len(expected):
        raise ValueError('Official capability coverage stale/missing; run feature_inventory.py --update and review')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--update',action='store_true')
    p.add_argument('--review-removals',help='Explicit review rationale for source removals; stored with prior rows')
    args=p.parse_args()
    catalog=json.loads((ROOT/'upstream/catalog.json').read_text())
    path=ROOT/'support/scope.json';scope=json.loads(path.read_text())
    if args.update:
        scope=reconcile(scope,discover(catalog),args.review_removals)
        path.write_text(json.dumps(scope,ensure_ascii=False,indent=2)+'\n')
    check_scope(scope,catalog)
    print('Official capability entries:',len(discover(catalog)), '; discovery does not establish support')

if __name__=='__main__': main()
