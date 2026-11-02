"""Host contracts use real compat mechanisms with fake framework/library modules."""
from importlib import metadata
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import pytest

def pytest_addoption(parser):
    parser.addoption("--runtime", action="store_true", help="Run real tensor regressions only")

def pytest_ignore_collect(collection_path, config):
    path = Path(collection_path)
    if path.name.startswith("test_"):
        return (path.name == "test_runtime_norm.py") != config.getoption("--runtime")

def pytest_configure(config):
    if config.getoption("--runtime"):
        import torch
        if not hasattr(torch, "_torch_compat_install_context"):
            raise pytest.UsageError("Runtime regressions require activated Jittor Torch frontend")
        return
    configured = os.environ.get("JITTOR_COMPAT_SOURCE")
    path = Path(configured).expanduser().resolve() if configured else Path(metadata.distribution("jittor-compat").locate_file("jittor/compat")).resolve()
    for name in ("module_patcher.py", "transaction.py"):
        if not (path / name).is_file():
            raise pytest.UsageError("Missing compat mechanism: " + str(path / name))
    jt = ModuleType("jittor"); jt.__path__ = []
    jt.capability = SimpleNamespace(accelerator=lambda name: SimpleNamespace(enabled=False, evidence={}))
    compat = ModuleType("jittor.compat"); compat.__path__ = [str(path)]
    frontend = ModuleType("jittor.compat.torch"); frontend.__path__ = []
    torch = ModuleType("torch"); torch.__path__ = []
    state = ModuleType("jittor.compat.torch.tensor_state")
    state._clear_resolution_caches = lambda: None
    sys.modules[state.__name__] = state
    jt.Var = type("Var", (), {})
    torch.Tensor = type("Tensor", (jt.Var,), {})
    sys.modules.update({"jittor": jt, "jittor.compat": compat, "jittor.compat.torch": frontend, "torch": torch})
