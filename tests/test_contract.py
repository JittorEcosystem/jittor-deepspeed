"""Controlled fake packages exercise ownership; they are no training evidence."""
from contextlib import nullcontext
import hashlib
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import pytest
import jittor as jt

from relocatable_contract import audit_adapter, check_source
from jittor_deepspeed._common import UnsupportedAdapterVersion, require_version
from jittor_deepspeed import bootstrap, _zero_gradient
from jittor.compat.transaction import (
    InstallTransaction, TransactionConflict, release_runtime_hooks, runtime_hook,
)


def test_expert_parallel_uses_tensor_fallback_for_partial_triton():
    module = SimpleNamespace(_TRITON_AVAILABLE=True)
    transaction = InstallTransaction("test-expert-parallel")
    with runtime_hook("test.expert_parallel", parent_transaction=transaction):
        bootstrap._install_expert_parallel_fallback(module)
    assert module._TRITON_AVAILABLE is False
    transaction.rollback()
    assert module._TRITON_AVAILABLE is True


@pytest.fixture
def fake_package(tmp_path, monkeypatch):
    existing = {name: value for name, value in tuple(sys.modules.items())
                if name == "deepspeed" or name.startswith("deepspeed.")}
    for name in existing:
        monkeypatch.delitem(sys.modules, name)
    root = tmp_path / "deepspeed"
    sources = {
        "__init__.py": "from .runtime.engine import DeepSpeedEngine\nfrom .runtime import bf16_optimizer\nfrom .comm import torch\nfrom .elasticity import utils\n__version__='0.19.7'\n",
        "git_version_info_installed.py": "version='0.19.7+fixture'\n",
        "runtime/__init__.py": "",
        "runtime/utils.py": "import torch\ndef count_used_parameters_in_backward(parameters):\n raise AssertionError('private graph task unavailable')\ndef check_internal_apis_for_count_used_parameters():\n return False\ndef get_global_norm_of_tensors(input_tensors, **kwargs):\n return (input_tensors, kwargs)\ndef mask_nan_or_inf_with_val_inplace(input, **kwargs):\n return None\ndef has_inf_or_nan(input):\n return False\n",
        "runtime/bf16_optimizer.py": "from .utils import get_global_norm_of_tensors\n",
        "runtime/zero/__init__.py": "",
        "runtime/zero/parameter_offload.py": "class DeepSpeedZeRoOffload:\n def __init__(self, module, *args, **kwargs): self.module=module\ndef set_z3_leaf_module(module, value): module._z3_leaf=value\n",
        "runtime/zenflow/__init__.py": "",
        "runtime/zenflow/engine.py": "from deepspeed.utils.torch import required_torch_version\n",
        "runtime/zenflow/zenflow_stage_1_and_2.py": "from deepspeed.runtime.zero.stage_1_and_2 import DeepSpeedZeroOptimizer\nclass ZenFlowZeroOptimizer(DeepSpeedZeroOptimizer):\n def _process_selected_fp32_groups_grad(self, *args, **kwargs): return 'processed'\n",
        "runtime/zenflow/zenflow_utils.py": "def start_optimizer_process(*args, **kwargs): raise AssertionError('native ZenFlow worker unavailable')\n",
        "ops/__init__.py": "",
        "ops/op_builder/__init__.py": "",
        "ops/op_builder/npu/__init__.py": "",
        "ops/op_builder/npu/no_impl.py": "class NotImplementedBuilder:\n def is_compatible(self, verbose=False): return True\n def load(self, verbose=True): raise ValueError('not implemented')\n",
        "ops/op_builder/npu/async_io.py": "class AsyncIOBuilder:\n def is_compatible(self, verbose=False): return True\n def load(self, verbose=False): raise AssertionError('CUDA-only ABI build unavailable')\n",
        "ops/transformer/__init__.py": "",
        "ops/transformer/inference/__init__.py": "",
        "ops/transformer/inference/diffusers_attention.py": "triton_flash_attn=None\n",
        "ops/transformer/inference/op_binding/__init__.py": "",
        "ops/transformer/inference/op_binding/pad_transform.py": "class PadTransformOp:\n def forward(self, query, key, value, heads, do_flash_attn): return query, key, value\n",
        "profiling/__init__.py": "",
        "profiling/flops_profiler/__init__.py": "",
        "profiling/flops_profiler/profiler.py": "import torch.nn.functional as F\n",
        "model_implementations/__init__.py": "",
        "model_implementations/features/__init__.py": "",
        "model_implementations/features/cuda_graph.py": "class CUDAGraph:\n def __init__(self, enable_cuda_graph=False): self.enable_cuda_graph=enable_cuda_graph\n",
        "ops/adam/__init__.py": "",
        "ops/adam/fused_adam.py": "class FusedAdamBuilder:\n def load(self, *args, **kwargs): raise AssertionError('native fused Adam unavailable')\n",
        "ops/adam/cpu_adam.py": "class CPUAdamBuilder:\n def load(self, *args, **kwargs): raise AssertionError('native CPU Adam unavailable')\n",
        "ops/adam/zenflow_torch_adam.py": "from deepspeed.utils.torch import required_torch_version\n_ZENFLOW_AVAILABLE = required_torch_version(min_version=2.1)\n",
        "moe/__init__.py": "",
        "moe/ep_kernels.py": "_TRITON_AVAILABLE=True\n",
        "accelerator/__init__.py": "from types import SimpleNamespace\ndef get_accelerator(): return SimpleNamespace(device_name=lambda: 'cuda')\n",
        "runtime/zero/stage_1_and_2.py": "import torch\nfrom deepspeed.runtime.zero.utils import get_norm_dtype\ndef get_accelerator():\n from deepspeed.runtime.zero.stage3 import get_accelerator\n return get_accelerator()\nclass DeepSpeedZeroOptimizer:\n def independent_gradient_partition_epilogue(self): return None\n def allreduce_bucket(self, *args, **kwargs): return None\n def allreduce_and_copy(self, *args, **kwargs): return None\n def get_grad_norm_direct(self, *args, **kwargs): return None\n def has_overflow_partitioned_grads_serial(self): return None\n def has_overflow(self, partition_gradients=True): return False\n def _update_model_bit16_weights(self, group_index): return None\n",
        "runtime/zero/utils.py": "import torch\ndef get_norm_dtype(): return torch.double\n",
        "runtime/zero/stage3.py": "import torch\nfrom deepspeed.runtime.zero.utils import get_norm_dtype\nclass _Accelerator:\n def __init__(self, device, backend): self.device, self.backend = device, backend\n def device_name(self): return self.device\n def communication_backend_name(self): return self.backend\n_accelerator = _Accelerator(\"cuda\", \"nccl\")\ndef get_accelerator(): return _accelerator\n_stock_get_norm_dtype = get_norm_dtype\nclass DeepSpeedZeroOptimizer_Stage3:\n def unscale_and_clip_grads(self, sub_group_id, total_norm): return None\n",
        "runtime/zero/partition_parameters.py": "from enum import Enum\nclass ZeroParamStatus(Enum):\n AVAILABLE=1\n NOT_AVAILABLE=2\n",
        "runtime/engine.py": "from deepspeed.compile.util import is_deepcompile_supported, compile_private\nclass DeepSpeedEngine:\n def __init__(self, config_class=None, model=None):\n  self.config=config_class\n  self.param_names = {param: name for name, param in model.named_parameters()} if model is not None else {}\n  self._config=config_class\n  self.module=getattr(config_class, 'module', object())\n  self._is_compiled=False\n @property\n def is_compiled(self): return self._is_compiled\n def _set_deepcompile_active(self, enabled): self.deepcompile_active=enabled\n def compile(self, backend=None, compile_kwargs=None, schedule=None, compiled_autograd_enabled=False):\n  return backend, compile_kwargs, schedule, compiled_autograd_enabled\n def eager(self):\n  return self.config.sentinel\n def zero_optimization_stage(self):\n  return getattr(self.config, 'zero_stage', 3)\n def backward(self, parameter, gradient, fail=False):\n  if fail: raise RuntimeError('original backward error')\n  from jittor.compat.torch.gradient_task import _resolve_leaf_gradient_layout\n  return _resolve_leaf_gradient_layout(parameter, gradient)\n",
        "compile/__init__.py": "from .util import pad_tensors\n",
        "comm/__init__.py": "",
        "comm/torch.py": "import torch\nfrom types import SimpleNamespace\nclass TorchBackend:\n def init_device_mesh(self, mesh_shape, mesh_dim_names):\n  raise RuntimeError('version-gated')\ndef get_accelerator():\n return SimpleNamespace(device_name=lambda: 'cuda')\ndef build_shm_op():\n raise AssertionError('binary Torch extension unavailable')\n",
        "elasticity/__init__.py": "",
        "elasticity/utils.py": "def is_torch_elastic_compatible():\n return True\n",
        "utils/__init__.py": "",
        "utils/debug.py": "class WeakIdNameMap:\n def __init__(self): self._names={}; self._finalizers={}\n def __setitem__(self, obj, name): self._names[id(obj)]=name\n",
        "utils/torch.py": "def required_torch_version(min_version=None, max_version=None):\n return False\ndef register_grad_hook(parameter, hook):\n raise AssertionError('private AccumulateGrad unavailable')\n",
        "utils/pin_memory.py": "def get_native_pinned_memory():\n raise AssertionError('CUDA extension unavailable')\ndef get_active_native_pinned_memory():\n raise AssertionError('CUDA extension unavailable')\n",
    }
    for relative, source in sources.items():
        file = root / relative
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(source)
    hashes = {}
    for name in bootstrap.SOURCE_SHA256:
        path = "compile/__init__.py" if name == "deepspeed.compile" else name.removeprefix("deepspeed.").replace(".", "/") + ".py"
        hashes[name] = hashlib.sha256(sources[path].encode()).hexdigest()
    monkeypatch.setattr(bootstrap, "SOURCE_SHA256", hashes)
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()
    yield root
    # Tests that deliberately lose ownership repair their own foreign slots.
    release_runtime_hooks(bootstrap._OWNER)
    for name in tuple(sys.modules):
        if name == "deepspeed" or name.startswith("deepspeed."):
            sys.modules.pop(name)


def test_zero3_freed_leaf_resolver_is_strict_and_scope_restores(fake_package):
    bootstrap.arm()
    library = importlib.import_module("deepspeed")
    status = importlib.import_module("deepspeed.runtime.zero.partition_parameters").ZeroParamStatus
    config = SimpleNamespace(compile_config=SimpleNamespace(deepcompile=False),
                             elasticity_enabled=False, zero_stage=3)

    class TensorStub:
        def __init__(self, shape, dtype="bf16", device="npu:0"):
            self.shape = tuple(shape)
            self.dtype = dtype
            self.device = device
        def numel(self):
            result = 1
            for size in self.shape:
                result *= size
            return result

    parameter = TensorStub((0,))
    parameter.ds_id = 17
    parameter.ds_shape = (2, 3)
    parameter.ds_numel = 6
    parameter.ds_status = status.NOT_AVAILABLE
    parameter.ds_tensor = object()
    gradient = TensorStub((2, 3))
    owned_module = SimpleNamespace(parameters=lambda: iter((parameter,)))
    config.module = owned_module
    engine = library.DeepSpeedEngine(config)
    assert engine.backward(parameter, gradient) is gradient

    from jittor.compat.torch.gradient_task import (
        _resolve_leaf_gradient_layout, leaf_gradient_layout_scope,
    )
    assert _resolve_leaf_gradient_layout(parameter, gradient) is None

    foreign = TensorStub((0,))
    foreign.ds_id = parameter.ds_id
    foreign.ds_shape = parameter.ds_shape
    foreign.ds_numel = parameter.ds_numel
    foreign.ds_status = status.NOT_AVAILABLE
    foreign.ds_tensor = object()
    assert engine.backward(foreign, gradient) is None

    outer_result = TensorStub((2, 3), dtype="fp16")
    with leaf_gradient_layout_scope(lambda p, g: outer_result):
        assert _resolve_leaf_gradient_layout(parameter, gradient) is outer_result
        assert engine.backward(parameter, gradient) is gradient
        assert _resolve_leaf_gradient_layout(parameter, gradient) is outer_result
        with pytest.raises(RuntimeError, match="original backward error"):
            engine.backward(parameter, gradient, fail=True)
        assert _resolve_leaf_gradient_layout(parameter, gradient) is outer_result
    assert _resolve_leaf_gradient_layout(parameter, gradient) is None

    parameter.ds_status = status.AVAILABLE
    assert engine.backward(parameter, gradient) is None
    parameter.ds_status = status.NOT_AVAILABLE
    parameter.shape = (1,)
    assert engine.backward(parameter, gradient) is None
    parameter.shape = (0,)
    wrong_local_gradient = TensorStub((3,))
    assert engine.backward(parameter, wrong_local_gradient) is None
    parameter.ds_numel = 5
    assert engine.backward(parameter, gradient) is None
    parameter.ds_numel = 6
    wrong_dtype = TensorStub((2, 3), dtype="fp16")
    assert engine.backward(parameter, wrong_dtype) is None
    wrong_device = TensorStub((2, 3), device="cpu")
    assert engine.backward(parameter, wrong_device) is None

    config.zero_stage = 2
    assert engine.backward(parameter, gradient) is None
    config.zero_stage = 3
    with pytest.raises(RuntimeError, match="original backward error"):
        engine.backward(parameter, gradient, fail=True)
    assert _resolve_leaf_gradient_layout(parameter, gradient) is None



def test_zero3_norm_dtype_is_npu_hccl_scoped_and_transactional(fake_package, monkeypatch):
    torch = sys.modules["torch"]
    monkeypatch.setattr(torch, "float32", object(), raising=False)
    monkeypatch.setattr(torch, "double", object(), raising=False)
    bootstrap.arm()
    stage3 = importlib.import_module("deepspeed.runtime.zero.stage3")
    original = stage3._stock_get_norm_dtype
    assert stage3.get_norm_dtype is not original

    stage3._accelerator = SimpleNamespace(
        device_name=lambda: "npu", communication_backend_name=lambda: "hccl")
    assert stage3.get_norm_dtype() is stage3.torch.float32

    for device, backend in (("cpu", "nccl"), ("cuda", "nccl"), ("npu", "nccl")):
        stage3._accelerator = SimpleNamespace(
            device_name=lambda value=device: value,
            communication_backend_name=lambda value=backend: value)
        assert stage3.get_norm_dtype() is original()
        assert stage3.get_norm_dtype() is stage3.torch.double

    release_runtime_hooks(bootstrap._OWNER)
    assert stage3.get_norm_dtype is original

def test_eager_engine_body_is_preserved_and_optional_calls_refuse(fake_package):
    bootstrap.arm()
    library = importlib.import_module("deepspeed")
    config = SimpleNamespace(compile_config=SimpleNamespace(deepcompile=False), elasticity_enabled=False, sentinel=object())
    assert library.DeepSpeedEngine(config).eager() is config.sentinel
    assert library.torch.build_shm_op() is None
    assert library.utils.is_torch_elastic_compatible() is False
    config.compile_config.deepcompile = True
    with pytest.raises(NotImplementedError, match="DeepCompile"):
        library.DeepSpeedEngine(config)
    config.compile_config.deepcompile = False
    config.elasticity_enabled = True
    with pytest.raises(NotImplementedError, match="elastic"):
        library.DeepSpeedEngine(config)


def test_npu_unimplemented_builder_reports_incompatible(fake_package):
    bootstrap.arm()
    module = importlib.import_module("deepspeed.ops.op_builder.npu.no_impl")
    builder = module.NotImplementedBuilder()
    assert builder.is_compatible() is False
    with pytest.raises(ValueError, match="not implemented"):
        builder.load()


def test_npu_async_io_builder_reports_incompatible(fake_package):
    bootstrap.arm()
    module = importlib.import_module("deepspeed.ops.op_builder.npu.async_io")
    builder = module.AsyncIOBuilder()
    assert builder.is_compatible() is False
    with pytest.raises(AssertionError, match="CUDA-only ABI"):
        builder.load()


@pytest.mark.parametrize("use_acl, expected_syncs", [(1, 1), (0, 0)])
def test_zenflow_selective_gradient_graph_boundary(
        fake_package, monkeypatch, use_acl, expected_syncs):
    syncs = []
    monkeypatch.setattr(
        bootstrap.jt, "runtime", SimpleNamespace(use_acl=use_acl), raising=False)
    monkeypatch.setattr(
        bootstrap.jt, "sync_all", lambda: syncs.append(True), raising=False)
    bootstrap.arm()
    module = importlib.import_module(
        "deepspeed.runtime.zenflow.zenflow_stage_1_and_2")
    optimizer = module.ZenFlowZeroOptimizer()
    assert optimizer._process_selected_fp32_groups_grad(None) == "processed"
    assert len(syncs) == expected_syncs


def test_used_parameter_count_is_conservative_inside_a_full_backward_hook(
        fake_package, monkeypatch):
    bootstrap.arm()
    utils = importlib.import_module("deepspeed.runtime.utils")

    def before_post_accumulate(_parameters):
        raise RuntimeError("participating_tensors requires a post-accumulate backward hook")

    gradient_task = ModuleType("jittor.compat.torch.gradient_task")
    gradient_task.participating_tensors = before_post_accumulate
    monkeypatch.setitem(sys.modules, gradient_task.__name__, gradient_task)
    first = SimpleNamespace(requires_grad=True)
    second = SimpleNamespace(requires_grad=True)
    frozen = SimpleNamespace(requires_grad=False)
    assert utils.count_used_parameters_in_backward(
        (first, second, first, frozen)) == 2
    compile_module = importlib.import_module("deepspeed.compile")
    with pytest.raises(NotImplementedError, match="DeepCompile"):
        compile_module.pad_tensors([])


def _partition_fixture(monkeypatch):
    module = ModuleType("deepspeed.runtime.zero.partition_parameters")
    status = SimpleNamespace(AVAILABLE=object(), NOT_AVAILABLE=object())
    module.ZeroParamStatus = status
    monkeypatch.setitem(sys.modules, module.__name__, module)
    gradient = SimpleNamespace(shape=(4, 8), dtype="fp32", device="cpu", numel=lambda: 32)
    parameter = SimpleNamespace(ds_id=1, ds_shape=(4, 8), shape=(0,), ds_numel=32,
                                ds_status=status.NOT_AVAILABLE, ds_tensor=object(),
                                dtype="fp32", device="cpu", numel=lambda: 0)
    return parameter, gradient


def test_pinned_compat_supports_released_zero3_gradients(monkeypatch):
    # The host harness normally hides the real Torch frontend. Load just
    # gradient_task from the installed compat package to catch stale pins.
    import jittor.compat as compat

    name = "jittor.compat.torch.gradient_task"
    path = Path(compat.__path__[0]) / "torch" / "gradient_task.py"
    spec = importlib.util.spec_from_file_location(name, path)
    task = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(task)
    monkeypatch.setitem(sys.modules, name, task)
    parameter, gradient = _partition_fixture(monkeypatch)

    class Tensor:
        def backward(self):
            return task._resolve_leaf_gradient_layout(parameter, gradient)

    with runtime_hook(bootstrap._OWNER):
        _zero_gradient.install_tensor_backward(SimpleNamespace(Tensor=Tensor))
        with task.leaf_gradient_layout_scope(_zero_gradient.released_gradient):
            assert Tensor().backward() is gradient
            assert task._resolve_leaf_gradient_layout(parameter, gradient) is gradient
    assert task._resolve_leaf_gradient_layout(parameter, gradient) is None


def test_basic_deepcompile_uses_jittor_native_compiler(fake_package, monkeypatch):
    bootstrap.arm()
    library = importlib.import_module("deepspeed")
    torch = importlib.import_module("torch")
    calls = []
    monkeypatch.setattr(
        torch,
        "compile",
        lambda module, **kwargs: calls.append((module, kwargs)) or module,
        raising=False,
    )
    config = SimpleNamespace(
        compile_config=SimpleNamespace(
            deepcompile=True,
            passes=None,
            free_activation=False,
            offload_activation=False,
            offload_opt_states=False,
            offload_parameters=False,
            symmetric_memory=False,
        ),
        elasticity_enabled=False,
        sentinel=object(),
    )
    engine = library.DeepSpeedEngine(config)
    module = engine.module

    assert engine.compile(backend="inductor") is None
    assert engine.is_compiled
    assert engine._jittor_native_deepcompile
    assert engine.deepcompile_active is False
    assert calls == [(module, {"backend": "inductor"})]
    assert engine.compile(backend="inductor") is None
    assert len(calls) == 1


@pytest.mark.parametrize("field,value", [
    ("passes", ["prefetch"]),
    ("free_activation", True),
    ("offload_activation", True),
    ("offload_opt_states", True),
    ("offload_parameters", True),
    ("symmetric_memory", True),
])
def test_deepcompile_private_modes_remain_explicitly_unsupported(
        fake_package, field, value):
    bootstrap.arm()
    library = importlib.import_module("deepspeed")
    compile_config = SimpleNamespace(
        deepcompile=True,
        passes=None,
        free_activation=False,
        offload_activation=False,
        offload_opt_states=False,
        offload_parameters=False,
        symmetric_memory=False,
    )
    setattr(compile_config, field, value)
    config = SimpleNamespace(
        compile_config=compile_config,
        elasticity_enabled=False,
        sentinel=object(),
    )
    with pytest.raises(NotImplementedError, match="FX passes"):
        library.DeepSpeedEngine(config)


def test_non_deepcompile_engine_preserves_upstream_compile_path(fake_package):
    bootstrap.arm()
    library = importlib.import_module("deepspeed")
    config = SimpleNamespace(
        compile_config=SimpleNamespace(deepcompile=False),
        elasticity_enabled=False,
        sentinel=object(),
    )
    engine = library.DeepSpeedEngine(config)

    assert engine.compile(backend="custom", compile_kwargs={"key": "value"}) == (
        "custom", {"key": "value"}, None, False)
    assert not engine.is_compiled


def test_native_parameter_tensor_bridges_are_scoped_and_cuda_graph_is_disabled(
        fake_package, monkeypatch):
    native_data = property(lambda self: "native-data")
    native_grad = property(lambda self: (_ for _ in ()).throw(RuntimeError("native-grad")))
    monkeypatch.setattr(jt.Var, "data", native_data, raising=False)
    monkeypatch.setattr(jt.Var, "grad", native_grad, raising=False)
    updates = []
    monkeypatch.setattr(
        jt.Var, "_update",
        lambda self, value, **kwargs: updates.append((value, kwargs)),
        raising=False)
    original_data = vars(jt.Var)["data"]
    original_grad = vars(jt.Var)["grad"]

    bootstrap.arm()
    parameter = jt.Var()
    gradient = object()
    assert parameter.data is parameter
    assert parameter.grad is None
    parameter.grad = gradient
    assert parameter.grad is gradient
    graph_module = importlib.import_module(
        "deepspeed.model_implementations.features.cuda_graph")
    assert graph_module.CUDAGraph(enable_cuda_graph=True).enable_cuda_graph is False
    attention_module = importlib.import_module(
        "deepspeed.ops.transformer.inference.diffusers_attention")
    assert attention_module.triton_flash_attn is bootstrap._EagerDiffusersAttention

    release_runtime_hooks(bootstrap._OWNER)
    assert vars(jt.Var)["data"] is original_data
    assert vars(jt.Var)["grad"] is original_grad


def test_partitioned_parameter_data_preserves_low_precision_dtype(monkeypatch):
    class DType:
        def __init__(self, name):
            self.name = name

        def __str__(self):
            return self.name

    class FakeVar:
        def __init__(self, dtype):
            self.dtype = dtype
            self.updated = None

        def cast(self, dtype):
            return FakeVar(dtype)

        def _update(self, value, **kwargs):
            self.updated = (value, kwargs)

    monkeypatch.setattr(bootstrap.jt, "Var", FakeVar)
    bf16, fp32 = DType("bfloat16"), DType("float32")
    parameter = FakeVar(bf16)
    parameter.ds_id = 0
    bootstrap._set_parameter_data(parameter, FakeVar(fp32))
    value, kwargs = parameter.updated
    assert value.dtype is bf16
    assert kwargs == {"logical_write": False}


def test_native_pin_protocol_uses_frontend_host_tensor(monkeypatch):
    class Tensor:
        def __init__(self, shape, pinned=False):
            self.shape = tuple(shape)
            self._pinned = pinned

        def numel(self):
            result = 1
            for dim in self.shape:
                result *= dim
            return result

        def reshape(self, shape):
            return Tensor(shape, self._pinned)

        def cpu(self):
            return self

        def clone(self):
            return Tensor(self.shape, self._pinned)

        def new_empty(self, shape, device=None):
            assert device == "cpu"
            return Tensor(shape)

        def pin_memory(self):
            return Tensor(self.shape, True)

        def is_pinned(self):
            return self._pinned

        def data_ptr(self):
            return id(self)

        def element_size(self):
            return 4

    manager = bootstrap._JittorPinnedMemory()
    locked = []
    registered_pointers = []
    monkeypatch.setattr(
        manager, "_lock_host", lambda pointer, nbytes: locked.append((pointer, nbytes)))
    monkeypatch.setattr(manager, "_unlock_host", lambda pointer, nbytes: True)
    monkeypatch.setattr(
        manager, "_register_host",
        lambda pointer, nbytes: registered_pointers.append((pointer, nbytes)) or True)
    monkeypatch.setattr(manager, "_unregister_host", lambda pointer, nbytes=None: True)
    value = Tensor((2, 3))
    monkeypatch.setenv("DS_PIN_MEMORY_REGISTER_DEVICE", "0")
    copied = manager.pin(value)
    empty = manager.pin(value, make_copy=False, match_shape=False)
    assert copied.shape == (2, 3) and manager.is_pinned(copied)
    assert empty.shape == (6,) and manager.is_pinned(empty)
    assert not copied.is_pinned() and not empty.is_pinned()

    monkeypatch.setenv("DS_PIN_MEMORY_REGISTER_DEVICE", "1")
    registered = manager.pin(value)
    assert not registered.is_pinned() and manager.is_pinned(registered)
    assert registered_pointers[-1][1] == 24
    assert manager.unpin(registered)
    assert not manager.is_pinned(registered)
    assert len(locked) == 3

    monkeypatch.setenv("DS_PIN_MEMORY_BACKEND", "native")
    assert bootstrap._get_active_jittor_native_pinned_memory() is bootstrap._JITTOR_NATIVE_PINS
    monkeypatch.setenv("DS_PIN_MEMORY_BACKEND", "torch")
    assert bootstrap._get_active_jittor_native_pinned_memory() is None


def test_acl_accelerator_reports_no_fp64(monkeypatch):
    class Accelerator:
        def is_fp64_supported(self):
            return True

    accelerator = Accelerator()
    module = SimpleNamespace(get_accelerator=lambda: accelerator)
    monkeypatch.setattr(
        bootstrap.jt, "compiler", SimpleNamespace(has_acl=True), raising=False)
    transaction = InstallTransaction("deepspeed-acl-capability-test")
    with runtime_hook(bootstrap._OWNER, parent_transaction=transaction):
        bootstrap._install_accelerator_fp64_capability(module)
        assert accelerator.is_fp64_supported() is False
    transaction.rollback()


def test_acl_host_registration_aligns_pages_and_requests_pinned_mapping(
        monkeypatch):
    calls = []

    class Function:
        def __init__(self, name):
            self.name = name
            self.argtypes = None
            self.restype = None

        def __call__(self, *arguments):
            calls.append((self.name, tuple(int(item.value) for item in arguments)))
            return 0

    library = SimpleNamespace(
        aclrtHostRegisterV2=Function("register"),
        aclrtHostUnregister=Function("unregister"))
    monkeypatch.setattr(
        bootstrap.jt, "compiler", SimpleNamespace(has_acl=True), raising=False)
    monkeypatch.setattr(bootstrap.os, "sysconf", lambda name: 4096, raising=False)
    monkeypatch.setattr(bootstrap.ctypes, "CDLL", lambda name: library)

    manager = bootstrap._JittorPinnedMemory()
    manager._registered_host_pages.clear()
    assert manager._register_host(0x1003, 4096) == (0x1000, 0x2000)
    assert manager._unregister_host(0x1003, 4096)
    assert calls == [
        ("register", (0x1000, 4096, 0x10000002)),
        ("register", (0x2000, 4096, 0x10000002)),
        ("unregister", (0x2000,)),
        ("unregister", (0x1000,)),
    ]
    assert manager._registered_host_pages == {}

    calls.clear()
    assert manager._register_host(0x1003, 32) == (0x1000,)
    assert manager._register_host(0x1080, 32) == (0x1000,)
    assert manager._unregister_host(0x1003, 32)
    assert calls == [("register", (0x1000, 4096, 0x10000002))]
    assert manager._unregister_host(0x1080, 32)
    assert calls[-1] == ("unregister", (0x1000,))
    assert manager._registered_host_pages == {}


def test_native_parameter_gradient_bridge_detaches_first_order_gradient():
    class Detached:
        def __init__(self):
            self.stopped = False

        def stop_grad(self):
            self.stopped = True
            return self

    detached = Detached()

    class Gradient:
        def detach(self):
            return detached

    parameter = SimpleNamespace()
    bootstrap._set_parameter_grad(parameter, Gradient())
    assert parameter._torch_grad is detached
    assert detached.stopped
    bootstrap._set_parameter_grad(parameter, None)
    assert parameter._torch_grad is None


def test_first_order_gradient_stops_native_detached_holder():
    class Gradient:
        def detach(self):
            return self

        def stop_grad(self):
            self.stopped = True
            return self

    gradient = Gradient()
    gradient.stopped = False
    assert bootstrap._first_order_gradient(gradient) is gradient
    assert gradient.stopped


def test_stage3_unscale_restores_first_order_gradient_contract():
    class Gradient:
        requires_grad = True

        def stop_grad(self):
            self.requires_grad = False
            return self

    gradient = Gradient()

    class Stage3:
        def __init__(self):
            self.fp32_partitioned_groups_flat = [
                SimpleNamespace(grad=gradient),
            ]

        def unscale_and_clip_grads(self, sub_group_id, total_norm):
            assert sub_group_id == 0
            assert total_norm == 2.0
            assert not self.fp32_partitioned_groups_flat[0].grad.requires_grad
            return "scaled"

    module = SimpleNamespace(DeepSpeedZeroOptimizer_Stage3=Stage3)
    with runtime_hook(bootstrap._OWNER):
        bootstrap._install_stage3_first_order_gradient(module)
        assert Stage3().unscale_and_clip_grads(0, 2.0) == "scaled"
    assert gradient.requires_grad is False


def test_stage3_marks_multihead_attention_as_leaf_before_hook_registration(monkeypatch):
    class MultiheadAttention:
        pass

    attention = MultiheadAttention()
    ordinary = object()
    root = SimpleNamespace(modules=lambda: (root, attention, ordinary))
    marked = []

    class Offload:
        def __init__(self, module, marker=None):
            self.root_module = module
            self.marker = marker

    module = SimpleNamespace(
        torch=SimpleNamespace(nn=SimpleNamespace(MultiheadAttention=MultiheadAttention)),
        DeepSpeedZeRoOffload=Offload,
        set_z3_leaf_module=lambda child, flag: marked.append((child, flag)),
    )
    with runtime_hook(bootstrap._OWNER):
        bootstrap._install_stage3_attention_leaf_semantics(module)
        instance = Offload(module=root, marker="registered")

    assert instance.root_module is root
    assert instance.marker == "registered"
    assert marked == [(attention, True)]


def test_zero_partition_backward_keeps_full_gradient_layout(monkeypatch):
    parameter, gradient = _partition_fixture(monkeypatch)
    ordinary = SimpleNamespace(shape=(4, 8), numel=lambda: 0)
    active = {}

    from contextlib import contextmanager

    @contextmanager
    def leaf_gradient_layout_scope(resolver):
        active["resolver"] = resolver
        try:
            yield
        finally:
            active.clear()

    task = ModuleType("jittor.compat.torch.gradient_task")
    task.leaf_gradient_layout_scope = leaf_gradient_layout_scope
    monkeypatch.setitem(sys.modules, task.__name__, task)

    class Tensor:
        def backward(self):
            return (
                active["resolver"](parameter, gradient),
                active["resolver"](ordinary, gradient),
            )

    torch = SimpleNamespace(Tensor=Tensor)
    with runtime_hook(bootstrap._OWNER):
        _zero_gradient.install_tensor_backward(torch)
        resolved, untouched = Tensor().backward()
        assert resolved is gradient
        assert untouched is None


def test_autotp_mesh_uses_real_groups_without_rewriting_torch_version(fake_package, monkeypatch):
    bootstrap.arm()
    comm = importlib.import_module("deepspeed.comm.torch")
    monkeypatch.setattr(comm.torch, "__version__", "2.0.2", raising=False)
    monkeypatch.setattr(comm.torch, "distributed",
                        SimpleNamespace(device_mesh=SimpleNamespace()), raising=False)
    original_version = comm.torch.__version__
    group = object()
    calls = []

    class Mesh:
        def get_group(self, mesh_dim=None):
            return group if mesh_dim in ("data_parallel", "tensor_parallel") else None

    def make_mesh(device, shape, *, mesh_dim_names):
        calls.append((device, shape, mesh_dim_names))
        return Mesh()

    monkeypatch.setattr(comm.torch.distributed.device_mesh, "init_device_mesh", make_mesh,
                        raising=False)
    mesh = comm.TorchBackend().init_device_mesh((1, 2), ("data_parallel", "tensor_parallel"))
    assert mesh.get_group(mesh_dim="tensor_parallel") is group
    assert calls == [("cuda", (1, 2), ("data_parallel", "tensor_parallel"))]
    assert comm.torch.__version__ == original_version

    class MissingGroup:
        def get_group(self, mesh_dim=None):
            return None

    monkeypatch.setattr(comm.torch.distributed.device_mesh, "init_device_mesh",
                        lambda *a, **k: MissingGroup())
    with pytest.raises(RuntimeError, match="no process group"):
        comm.TorchBackend().init_device_mesh((1, 2), ("data_parallel", "tensor_parallel"))


@pytest.mark.parametrize("device_name", ("cuda", "npu"))
def test_accelerator_fused_adam_uses_tensor_fallback_with_source_guard(
        fake_package, monkeypatch, device_name):
    bootstrap.arm()
    accelerator = importlib.import_module("deepspeed.accelerator")
    monkeypatch.setattr(
        accelerator, "get_accelerator",
        lambda: SimpleNamespace(device_name=lambda: device_name))
    module = importlib.import_module("deepspeed.ops.adam.fused_adam")
    binding = module.FusedAdamBuilder().load()
    assert callable(binding.multi_tensor_adam)


def test_cpu_adam_uses_tensor_fallback_with_source_guard(fake_package):
    bootstrap.arm()
    module = importlib.import_module("deepspeed.ops.adam.cpu_adam")
    binding = module.CPUAdamBuilder().load()
    binding.create_adam(3, 1e-3, 0.9, 0.999, 1e-8, 0.01, True, False)
    assert callable(binding.adam_update)
    assert callable(binding.adam_rollback)
    binding.destroy_adam(3)


def test_cuda_fused_adam_write_uses_dtype_preserving_copy(monkeypatch):
    from jittor_deepspeed._fused_adam import _write_tensor

    calls = []
    monkeypatch.setattr(jt, "sync_all", lambda: calls.append(("sync",)), raising=False)

    class Target:
        def copy_(self, value):
            calls.append(("copy", value))
            return self

        def _update(self, value, **kwargs):
            calls.append(("update", value, kwargs))

    value = object()
    target = Target()
    assert _write_tensor(target, value) is None
    assert calls == [("copy", value), ("sync",)]


def test_cuda_fused_adam_write_supports_native_jittor_var(monkeypatch):
    from contextlib import nullcontext
    from jittor_deepspeed._fused_adam import _write_tensor

    calls = []

    class Value:
        def __init__(self, dtype):
            self.dtype = dtype

        def cast(self, dtype):
            calls.append(("cast", dtype))
            return Value(dtype)

    class NativeTarget:
        dtype = "bfloat16"

        def _copy_into(self, value):
            calls.append(("copy", value.dtype))

    monkeypatch.setattr(jt, "sync_all", lambda: calls.append(("sync",)), raising=False)
    monkeypatch.setattr(jt, "no_grad", nullcontext, raising=False)
    target = NativeTarget()
    value = Value("float32")
    assert _write_tensor(target, value) is None
    assert calls == [
        ("cast", "bfloat16"),
        ("sync",),
        ("copy", "bfloat16"),
        ("sync",),
    ]


def test_zenflow_uses_scoped_hook_capability_without_rewriting_version(fake_package, monkeypatch):
    import torch
    monkeypatch.setattr(torch.Tensor, "register_post_accumulate_grad_hook",
                        lambda self, hook: None, raising=False)
    bootstrap.arm()
    zenflow = importlib.import_module("deepspeed.runtime.zenflow.engine")
    adam = importlib.import_module("deepspeed.ops.adam.zenflow_torch_adam")
    utils = importlib.import_module("deepspeed.utils.torch")
    assert zenflow.required_torch_version(min_version=2.1)
    assert not zenflow.required_torch_version(min_version=2.2)
    assert adam._ZENFLOW_AVAILABLE
    assert adam.required_torch_version(min_version=2.1)
    assert utils.required_torch_version is not zenflow.required_torch_version
    assert utils.required_torch_version is not adam.required_torch_version


def test_unknown_version_and_changed_source_fail_before_activation(fake_package):
    path = fake_package / "git_version_info_installed.py"
    path.write_text("version='0.19.8'\n")
    before = list(sys.meta_path)
    with pytest.raises(UnsupportedAdapterVersion):
        bootstrap.arm()
    assert sys.meta_path == before
    path.write_text("version='0.19.7'\n")
    with (fake_package / "runtime/engine.py").open("a") as stream:
        stream.write("changed_contract = True\n")
    with pytest.raises(UnsupportedAdapterVersion, match="source contract"):
        bootstrap.arm()
    assert sys.meta_path == before


def test_parent_rollback_removes_source_transformed_package(fake_package):
    transaction = InstallTransaction("deepspeed-test")
    before = list(sys.meta_path)
    bootstrap.arm(transaction=transaction)
    assert bootstrap.arm(transaction=transaction)
    library = importlib.import_module("deepspeed")
    assert library.__version__ == "0.19.7"
    # Runtime import hooks are separate owned activations from the arming
    # transaction. Release their package state before undoing the finder.
    release_runtime_hooks(bootstrap._OWNER)
    transaction.rollback()
    assert sys.meta_path == before
    assert not any(name == "deepspeed" or name.startswith("deepspeed.") for name in sys.modules)


def test_parent_rollback_accepts_package_owned_export_alias(fake_package):
    (fake_package / "runtime" / "alias.py").write_text(
        "def alias():\n return 'owned export'\n")
    (fake_package / "runtime" / "__init__.py").write_text(
        "from .alias import alias\n")
    bootstrap.arm()
    importlib.import_module("deepspeed")
    alias_module = sys.modules["deepspeed.runtime.alias"]
    runtime = sys.modules["deepspeed.runtime"]
    assert runtime.alias is alias_module.alias
    release_runtime_hooks(bootstrap._OWNER)
    assert not any(name == "deepspeed" or name.startswith("deepspeed.")
                   for name in sys.modules)


def test_release_accepts_stock_child_reexport(fake_package):
    (fake_package / "comm/__init__.py").write_text("from .torch import build_shm_op as torch\n")
    before = list(sys.meta_path)
    bootstrap.arm()
    importlib.import_module("deepspeed")
    parent = sys.modules["deepspeed.comm"]
    module = sys.modules["deepspeed.comm.torch"]
    stock_alias = parent.torch
    assert stock_alias is module.build_shm_op

    release_runtime_hooks(bootstrap._OWNER)

    assert sys.meta_path == before
    assert not any(name == "deepspeed" or name.startswith("deepspeed.") for name in sys.modules)
    assert parent.torch is stock_alias


def test_release_detects_alias_changed_after_stock_import(fake_package):
    (fake_package / "comm/__init__.py").write_text("from .torch import build_shm_op as torch\n")
    bootstrap.arm()
    importlib.import_module("deepspeed")
    parent = sys.modules["deepspeed.comm"]
    foreign = object()
    parent.torch = foreign

    with pytest.raises(TransactionConflict, match="deepspeed.comm.torch parent alias"):
        release_runtime_hooks(bootstrap._OWNER)

    assert parent.torch is foreign


def test_foreign_finder_replacement_is_preserved_and_reported(fake_package):
    bootstrap.arm()
    finder = next(item for item in sys.meta_path if isinstance(item, bootstrap._Finder))
    index = sys.meta_path.index(finder)
    foreign = object()
    sys.meta_path[index] = foreign
    try:
        with pytest.raises(TransactionConflict, match="finder"):
            release_runtime_hooks(bootstrap._OWNER)
        assert sys.meta_path[index] is foreign
    finally:
        sys.meta_path[index] = finder
        sys.meta_path.remove(finder)


def test_live_package_version_wins_over_preimport_literal(monkeypatch):
    library = ModuleType("deepspeed")
    library.__version__ = "0.19.8"
    monkeypatch.setitem(sys.modules, "deepspeed", library)
    with pytest.raises(UnsupportedAdapterVersion):
        require_version("deepspeed", bootstrap.SUPPORTED_VERSIONS, source_version="0.19.7")


def test_source_changes_after_arming_fail_and_remove_partial_imports(fake_package):
    bootstrap.arm()
    with (fake_package / "runtime/engine.py").open("a") as stream:
        stream.write("contract_changed = True\n")
    with pytest.raises(UnsupportedAdapterVersion, match="source contract"):
        importlib.import_module("deepspeed")
    assert not any(name == "deepspeed" or name.startswith("deepspeed.") for name in sys.modules)


def test_foreign_root_module_is_preserved_and_reported(fake_package):
    bootstrap.arm()
    importlib.import_module("deepspeed")
    foreign = ModuleType("deepspeed")
    sys.modules["deepspeed"] = foreign
    with pytest.raises(TransactionConflict, match="modules replaced"):
        release_runtime_hooks(bootstrap._OWNER)
    assert sys.modules["deepspeed"] is foreign


def test_relocatable_contract_and_its_negative_rules(tmp_path):
    audit_adapter(Path(bootstrap.__file__).resolve().parent)
    # `jittor.compat.torch` itself is a published surface now: the tensordict
    # and verl adapters import `nested_tensor_type`, `namespace_owner` and
    # `reconcile_optimizer_state` from it. The boundary still rejects its
    # private submodules, so the control below reaches into one of those
    # (`api_delegates`) rather than naming a symbol that happens not to exist.
    for invalid in ("import jittor._core.module", "import jittor as engine\nengine.flag=1",
                    "import torch\ngetattr(torch, '_private')",
                    "from jittor.compat.torch.api_delegates import bind_delegates",
                    "from jittor import _private", "from jittor.compat.transaction import _runtime_hooks"):
        with pytest.raises(AssertionError):
            check_source(invalid)
    package = tmp_path / "package"
    (package / "sub").mkdir(parents=True)
    (package / "sub" / "bad.py").write_text("import jittor._core.module")
    with pytest.raises(AssertionError):
        audit_adapter(package)


def test_norm_alias_import_and_fallback_are_owned(fake_package):
    bootstrap.arm()
    library = importlib.import_module("deepspeed")
    utils = importlib.import_module("deepspeed.runtime.utils")
    alias = library.bf16_optimizer.get_global_norm_of_tensors
    assert alias is utils.get_global_norm_of_tensors
    assert alias is not alias.__wrapped__
    assert alias([], norm_type=1) == ([], {
        "norm_type": 1, "mpu": None, "use_graph": False, "moe_ep_group": None})
    original = alias.__wrapped__
    release_runtime_hooks(bootstrap._OWNER)
    assert utils.get_global_norm_of_tensors is original
    assert "deepspeed.runtime.bf16_optimizer" not in sys.modules


def test_norm_source_change_refuses_activation(fake_package):
    path = fake_package / "runtime" / "utils.py"
    with path.open("a") as stream:
        stream.write("norm_source_changed = True\n")
    before = list(sys.meta_path)
    with pytest.raises(UnsupportedAdapterVersion, match="source contract"):
        bootstrap.arm()
    assert sys.meta_path == before


def _fake_norm_modules(monkeypatch):
    utils = ModuleType("deepspeed.runtime.utils")
    alias = ModuleType("deepspeed.runtime.early_alias")
    utils.torch = SimpleNamespace()
    def original(*args, **kwargs):
        return args, kwargs
    utils.get_global_norm_of_tensors = original
    alias.get_global_norm_of_tensors = original
    monkeypatch.setitem(sys.modules, utils.__name__, utils)
    monkeypatch.setitem(sys.modules, alias.__name__, alias)
    return utils, alias, original


def test_norm_prebound_alias_rollback(monkeypatch):
    utils, alias, original = _fake_norm_modules(monkeypatch)
    transaction = InstallTransaction("deepspeed-norm-test")
    with runtime_hook(bootstrap._OWNER, parent_transaction=transaction):
        bootstrap._install_global_norm(utils)
    assert alias.get_global_norm_of_tensors is utils.get_global_norm_of_tensors
    assert alias.get_global_norm_of_tensors is not original
    transaction.rollback()
    assert utils.get_global_norm_of_tensors is original
    assert alias.get_global_norm_of_tensors is original
    release_runtime_hooks(bootstrap._OWNER)


def test_norm_foreign_alias_is_preserved_on_release(monkeypatch):
    utils, alias, original = _fake_norm_modules(monkeypatch)
    with runtime_hook(bootstrap._OWNER):
        bootstrap._install_global_norm(utils)
    foreign = object()
    alias.get_global_norm_of_tensors = foreign
    with pytest.raises(TransactionConflict):
        release_runtime_hooks(bootstrap._OWNER)
    assert alias.get_global_norm_of_tensors is foreign
    assert utils.get_global_norm_of_tensors is original


@pytest.mark.parametrize("options", [
    {"norm_type": 1}, {"norm_type": float("inf")}, {"use_graph": True},
    {"mpu": object()}, {"moe_ep_group": object()},
])
def test_norm_fallback_forwards_original_arguments(options):
    from jittor_deepspeed._norm import make_global_norm
    calls = []
    sentinel = object()
    tensors = [object()]
    def original(values, **kwargs):
        calls.append((values, kwargs))
        return sentinel
    wrapper = make_global_norm(
        SimpleNamespace(torch=SimpleNamespace()), original, cuda_allowed=True)
    assert wrapper(tensors, **options) is sentinel
    assert calls[0][0] is tensors
    for name, value in options.items():
        assert calls[0][1][name] is value






@pytest.mark.parametrize("backend, enabled, expected", [
    ("cuda", True, True),
    ("rocm", True, False),
    ("acl", True, False),
    ("corex", True, False),
    (None, True, False),
    ("cuda", False, False),
])
def test_cuda_norm_requires_verified_build_backend(backend, enabled, expected):
    cuda = SimpleNamespace(enabled=enabled, evidence={"build_backend": backend})
    capability = SimpleNamespace(accelerator=lambda name: cuda)
    assert bootstrap._cuda_norm_allowed(capability) is expected


@pytest.mark.parametrize("device_type, cuda_allowed", [
    ("npu", True), ("mps", True), ("xpu", True), ("privateuseone", True),
    ("cuda", False),
])
def test_norm_unverified_device_preserves_upstream(device_type, cuda_allowed):
    from jittor_deepspeed._norm import make_global_norm
    tensor = SimpleNamespace(device=SimpleNamespace(type=device_type))
    torch_api = SimpleNamespace(is_tensor=lambda value: value is tensor)
    calls = []
    sentinel = object()
    def original(values, **kwargs):
        calls.append((values, kwargs))
        return sentinel
    wrapper = make_global_norm(
        SimpleNamespace(torch=torch_api), original, cuda_allowed=cuda_allowed)
    tensors = [tensor]
    assert wrapper(tensors) is sentinel
    assert calls == [(tensors, {
        "norm_type": 2, "mpu": None, "use_graph": False, "moe_ep_group": None})]


def test_flops_profiler_skips_unimplemented_functionals(monkeypatch):
    calls = []
    old_functions = {}

    def linear(value):
        return value + 1

    def compute(value):
        calls.append(value)
        return 1, 1

    def wrap_func(function, flop_compute):
        old_functions[function.__str__] = function

        def wrapped(*args, **kwargs):
            flop_compute(*args, **kwargs)
            return function(*args, **kwargs)

        wrapped.__str__ = function.__str__
        return wrapped

    module = SimpleNamespace(
        F=SimpleNamespace(linear=linear),
        old_functions=old_functions,
        wrapFunc=wrap_func,
        _linear_flops_compute=compute,
        _patch_functionals=lambda: None,
        _reload_functionals=lambda: None,
    )
    monkeypatch.setattr(
        bootstrap, "replace",
        lambda owner, name, replacement, original: setattr(owner, name, replacement),
    )

    bootstrap._install_flops_profiler(module)
    module._patch_functionals()
    assert module.F.linear(4) == 5
    assert calls == [4]
    assert not hasattr(module.F, "avg_pool1d")
    module._reload_functionals()
