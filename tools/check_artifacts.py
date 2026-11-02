"""Check wheel/sdist separation and entrypoint metadata."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import zipfile
from email.parser import Parser
import tomllib
from packaging.requirements import Requirement
p = argparse.ArgumentParser()
p.add_argument("directory", type=Path)
a = p.parse_args()
wheels = list(a.directory.glob("jittor_deepspeed-*.whl"))
sources = list(a.directory.glob("jittor_deepspeed-*.tar.gz"))
assert len(wheels) == len(sources) == 1
with zipfile.ZipFile(wheels[0]) as z:
    names = z.namelist()
    code = {n for n in names if n.endswith(".py")}
    expected = {"jittor_deepspeed/" + f.name for f in (Path(__file__).resolve().parents[1] / "jittor_deepspeed").glob("*.py")}
    assert code == expected, (code, expected)
    meta = z.read(next(n for n in names if n.endswith("/METADATA"))).decode()
    parsed = Parser().parsestr(meta)
    project = tomllib.loads((Path(__file__).resolve().parents[1] / "pyproject.toml").read_text())["project"]
    assert parsed["Name"] == project["name"]
    assert parsed["Version"] == project["version"]
    expected_dependencies = {Requirement(value) for value in project["dependencies"]}
    actual_dependencies = {Requirement(value) for value in parsed.get_all("Requires-Dist", []) if "extra ==" not in value}
    assert actual_dependencies == expected_dependencies
    entry = z.read(next(n for n in names if n.endswith("/entry_points.txt"))).decode()
    assert "jittor_deepspeed = jittor_deepspeed:register" in entry
with tarfile.open(sources[0]) as z:
    names = {n.split("/", 1)[1] for n in z.getnames() if "/" in n}
    for name in ("tests/test_contract.py", "tests/test_runtime_norm.py", "docs/support.md", "docs/support.en.md", "support/case.template.json", "LICENSE.txt"):
        assert name in names, name
    root = Path(__file__).resolve().parents[1]
    lock = json.loads((root / 'upstream/lock.json').read_text())
    for name, expected_hash in lock['files'].items():
        member = next(m for m in z.getmembers() if m.name.endswith('/upstream/deepspeed/' + name))
        assert hashlib.sha256(z.extractfile(member).read()).hexdigest() == expected_hash, name
    for path in ['compatibility.json', 'examples/train.py', 'tools/run_upstream_tests.py', 'support/scope.json', 'upstream/catalog.json']:
        assert path in names, path
print("wheel/sdist ownership and entrypoints verified")
