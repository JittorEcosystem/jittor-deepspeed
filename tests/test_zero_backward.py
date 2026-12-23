"""Drive the installed engine and Tensor.backward wrappers in their call order."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from math import prod
import sys
from types import ModuleType, SimpleNamespace

import pytest

from jittor.compat.torch import gradient_task as task
from jittor.compat.transaction import InstallTransaction, runtime_hook
from jittor_deepspeed import bootstrap, _zero_gradient


@pytest.fixture
def partition(monkeypatch):
    status = SimpleNamespace(NOT_AVAILABLE=object(), AVAILABLE=object())
    name = "deepspeed.runtime.zero.partition_parameters"
    module = ModuleType(name)
    module.ZeroParamStatus = status
    monkeypatch.setitem(sys.modules, name, module)

    class Leaf:
        def __init__(self):
            self.ds_id = 0
            self.ds_shape = (2, 3)
            self.ds_numel = 6
            self.ds_status = status.NOT_AVAILABLE
            self.ds_tensor = object()
            self.shape, self.dtype, self.device = (0,), "fp32", "npu:1"

        def numel(self):
            return prod(self.shape)

    class Tensor:
        def backward(self, parameter, gradient):
            return task._resolve_leaf_gradient_layout(parameter, gradient)

    class Engine:
        def __init__(self, config_class):
            self.module = config_class.module
            self._jittor_native_deepcompile = config_class.compiled
            self.stage = config_class.stage

        def compile(self, **kwargs):
            raise AssertionError("no compiler is needed in this fixture")

        def zero_optimization_stage(self):
            return self.stage

        def backward(self, parameter, gradient, visit=None):
            before = task._resolve_leaf_gradient_layout(parameter, gradient)
            if visit is not None:
                visit()
            return before, Tensor().backward(parameter, gradient)

    leaf = Leaf()
    gradient = SimpleNamespace(shape=(2, 3), dtype=leaf.dtype, device=leaf.device, numel=lambda: 6)

    def engine(compiled=True, stage=3, owner=leaf):
        group = SimpleNamespace(parameters=lambda: iter([owner]))
        return Engine(SimpleNamespace(compiled=compiled, stage=stage, module=group, elasticity_enabled=False))

    frontend = SimpleNamespace(Tensor=Tensor)
    original = Tensor.backward
    transaction = InstallTransaction("test-zero-backward")
    with runtime_hook(bootstrap._OWNER, parent_transaction=transaction):
        _zero_gradient.install_tensor_backward(frontend)
        bootstrap._guard_engine(SimpleNamespace(DeepSpeedEngine=Engine))
        yield SimpleNamespace(engine=engine, leaf=leaf, gradient=gradient, status=status,
                              frontend=frontend, direct=Tensor().backward)
    transaction.rollback()
    assert Tensor.backward is original


@pytest.mark.parametrize("compiled", [False, True])
@pytest.mark.parametrize("fault", [
    "status", "dtype", "device", "shard", "count", "rank", "shape", "visible", "missing_id",
    "element_count", "foreign", "valid",
])
def test_scopes_agree_through_real_entry_wrappers(partition, compiled, fault):
    engine = partition.engine(compiled)
    p, g = partition.leaf, partition.gradient
    if fault == "status":
        p.ds_status = partition.status.AVAILABLE
    elif fault == "dtype":
        g.dtype = "bf16"
    elif fault == "device":
        g.device = "npu:0"
    elif fault == "shard":
        p.ds_tensor = None
    elif fault == "count":
        p.ds_numel = 5
    elif fault == "rank":
        p.shape = (0, 3)
    elif fault == "shape":
        g.shape = (3, 2)
    elif fault == "visible":
        p.shape = (2, 3)
    elif fault == "missing_id":
        p.ds_id = None
    elif fault == "element_count":
        g.numel = lambda: 7
    elif fault == "foreign":
        p = type(p)()
    expected = g if fault == "valid" else None
    before, inside = engine.backward(p, g)
    assert before is expected and inside is expected
    if fault != "foreign":
        assert partition.direct(p, g) is expected
    assert task._resolve_leaf_gradient_layout(p, g) is None


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_lower_stages_do_not_admit_zero3_layout(partition, stage):
    engine = partition.engine(stage=stage)
    assert engine.backward(partition.leaf, partition.gradient) == (None, None)


def test_retry_after_exception_and_unrelated_thread(partition):
    p, g = partition.leaf, partition.gradient
    other = type(p)()
    engine = partition.engine()
    def fail():
        assert partition.direct(other, g) is None
        with ThreadPoolExecutor(max_workers=1) as pool:
            assert pool.submit(task._resolve_leaf_gradient_layout, p, g).result() is None
            assert pool.submit(partition.direct, other, g).result() is g
        raise RuntimeError("engine backward failed")
    sentinel = object()
    with task.leaf_gradient_layout_scope(lambda *_: sentinel):
        with pytest.raises(RuntimeError, match="engine backward failed"):
            engine.backward(p, g, fail)
        assert task._resolve_leaf_gradient_layout(p, g) is sentinel
    assert partition.direct(other, g) is g
    assert engine.backward(p, g) == (g, g)


def test_nested_engines_only_allow_shared_owners(partition):
    p, g = partition.leaf, partition.gradient
    outer = partition.engine()
    other = type(p)()
    def nested():
        inner = partition.engine(owner=other)
        assert inner.backward(other, g) == (None, None)
        assert inner.backward(p, g) == (None, None)
        assert partition.engine().backward(p, g) == (g, g)
        assert partition.engine(stage=2).backward(p, g) == (None, None)
    assert outer.backward(p, g, nested) == (g, g)


def test_installation_is_idempotent(partition):
    frontend = partition.frontend
    first = frontend.Tensor.backward
    _zero_gradient.install_tensor_backward(frontend)
    assert frontend.Tensor.backward is first


def test_checkpoint_shape_belongs_only_to_managed_parameters(partition, monkeypatch):
    p, g = partition.leaf, partition.gradient
    observed = []
    @contextmanager
    def partitioned(logical_shape, layout):
        observed.append((logical_shape(p), logical_shape(type(p)())))
        with task.leaf_gradient_layout_scope(layout):
            yield
    monkeypatch.setattr(task, "partitioned_parameter_backward_scope", partitioned, raising=False)
    assert partition.engine().backward(p, g) == (g, g)
    assert observed == [((2, 3), None)]
    p.ds_tensor = None
    assert partition.engine().backward(p, g) == (None, None)
    assert observed[-1] == (None, None)


def test_partial_metadata_cannot_enable_released_layout(partition):
    # Incomplete descriptors used to pass the direct and compiler-specific checks.
    p = SimpleNamespace(ds_id=1, ds_shape=(2, 3), shape=(0,), ds_status=partition.status.NOT_AVAILABLE,
                        numel=lambda: 0)
    assert partition.direct(p, SimpleNamespace(shape=(2, 3))) is None


def test_legacy_core_uses_same_strict_gradient_scope(partition, monkeypatch):
    monkeypatch.delattr(task, "partitioned_parameter_backward_scope", raising=False)
    p, g = partition.leaf, partition.gradient
    assert partition.engine().backward(p, g) == (g, g)
    p.ds_numel = 8
    assert partition.engine().backward(p, g) == (None, None)


@pytest.mark.parametrize("stage", [0, 1, 2])
def test_ordinary_inner_engine_hides_checkpoint_shape_and_restores_it(partition, monkeypatch, stage):
    p, g = partition.leaf, partition.gradient
    stack = []

    @contextmanager
    def partitioned(logical_shape, layout):
        stack.append(logical_shape)
        try:
            with task.leaf_gradient_layout_scope(layout):
                yield
        finally:
            stack.pop()

    monkeypatch.setattr(task, "partitioned_parameter_backward_scope", partitioned, raising=False)

    def denied():
        assert stack[-1](p) is None
        assert partition.direct(p, g) is None
        raise LookupError("inner failed")

    def nested():
        assert stack[-1](p) == (2, 3)
        with pytest.raises(LookupError, match="inner failed"):
            partition.engine(stage=stage).backward(p, g, denied)
        assert stack[-1](p) == (2, 3)
        assert partition.direct(p, g) is g

    assert partition.engine().backward(p, g, nested) == (g, g)
    assert not stack


def test_engine_installation_is_idempotent(partition):
    engine = type(partition.engine())
    original = engine.backward
    _zero_gradient.install_engine_backward(engine)
    assert engine.backward is original
