"""Independent plugin discovery without native initialization."""
import os
from pathlib import Path
import subprocess
import sys
try:
    import tomllib
except ImportError:
    import tomli as tomllib

def test_entrypoint_and_guard_versions_agree():
    root = Path(__file__).resolve().parents[1]
    project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
    from jittor_deepspeed.bootstrap import SUPPORTED_VERSIONS
    assert project["entry-points"]["jittor.module_patches"] == {"jittor_deepspeed": "jittor_deepspeed:register"}
    assert project["optional-dependencies"]["upstream"] == ["deepspeed==" + next(iter(SUPPORTED_VERSIONS))]

def test_plain_import_has_no_native_side_effects():
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    result = subprocess.run([sys.executable, "-c", "import sys; import jittor_deepspeed; assert callable(jittor_deepspeed.register); assert not {'jittor', 'torch', 'deepspeed'} & set(sys.modules)"], cwd=root, env=env, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
