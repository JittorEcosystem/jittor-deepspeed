"""Host contracts use real compat mechanisms with fake framework/library modules."""
from importlib import metadata, util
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
        runtime_files = {"test_runtime_norm.py", "test_runtime_zero.py", "test_runtime_engine.py"}
        return (path.name in runtime_files) != config.getoption("--runtime")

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
    # Arming the real gradient resolver wraps Tensor.backward. Numerical
    # calls are outside this host fixture.
    def backward(self, *args, **kwargs):
        raise AssertionError("host fixture cannot run tensor backward")

    torch.Tensor = type("Tensor", (jt.Var,), {"backward": backward})
    sys.modules.update({"jittor": jt, "jittor.compat": compat, "jittor.compat.torch": frontend, "torch": torch})
    # Load just the genuine pure-stdlib Core resolver module from the selected
    # compat source tree; do not expose the rest of Core's Torch frontend.
    resolver_path = path / "torch" / "gradient_task.py"
    if not resolver_path.is_file():
        raise pytest.UsageError("Missing Core gradient_task source: " + str(resolver_path))
    spec = util.spec_from_file_location("jittor.compat.torch.gradient_task", resolver_path)
    if spec is None or spec.loader is None:
        raise pytest.UsageError("Cannot load Core gradient_task source: " + str(resolver_path))
    gradient_task = util.module_from_spec(spec)
    sys.modules[spec.name] = gradient_task
    setattr(frontend, "gradient_task", gradient_task)
    spec.loader.exec_module(gradient_task)
    # Host tests expose no tensor runtime. Supply the checkpoint context only.
    from contextlib import nullcontext
    capture = ModuleType("jittor.autograd._checkpoint_capture")
    capture.parameter_materialization_scope = lambda resolver: nullcontext()
    sys.modules[capture.__name__] = capture
