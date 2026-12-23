"""Run with --runtime. Real tensors, scoped ZeRO descriptors, no model assets."""
import sys
from types import ModuleType, SimpleNamespace

import pytest


@pytest.fixture
def zero(monkeypatch):
    # Bind the tiny status protocol without importing a second framework.
    from jittor.compat.transaction import InstallTransaction, runtime_hook
    from jittor_deepspeed import _zero_gradient
    import torch

    status = SimpleNamespace(AVAILABLE=object(), NOT_AVAILABLE=object())
    descriptors = ModuleType("deepspeed.runtime.zero.partition_parameters")
    descriptors.ZeroParamStatus = status
    monkeypatch.setitem(sys.modules, descriptors.__name__, descriptors)

    class Engine:
        def __init__(self, module):
            self.module = module

        def zero_optimization_stage(self):
            return 3

        def backward(self, loss):
            return loss.backward()

    layer = torch.nn.Linear(2, 1, bias=False)
    holder = layer.weight
    holder.data = torch.tensor([[2., 3.]])
    holder.ds_id = 1
    holder.ds_shape = (1, 2)
    holder.ds_numel = 2
    holder.ds_tensor = holder.data.detach().clone()
    holder.ds_status = status.AVAILABLE
    transaction = InstallTransaction("runtime-zero")
    try:
        with runtime_hook("runtime-zero", parent_transaction=transaction):
            _zero_gradient.install_tensor_backward(torch)
            _zero_gradient.install_engine_backward(Engine)
            yield Engine(layer), holder, status
    finally:
        transaction.rollback()


@pytest.mark.parametrize("direct", [False, True])
def test_full_gradient_survives_release(zero, direct, monkeypatch):
    import torch
    from jittor.compat.torch.gradient_task import _resolve_leaf_gradient_layout

    engine, weight, status = zero
    value = torch.tensor([[4., 5.]], requires_grad=True)
    # Model the gathered tensor saved for dx. Releasing the only copy of
    # the matrix without a gather hook invalidates matmul before AccumulateGrad.
    loss = torch.nn.functional.linear(value, weight.clone()).sum()
    resolved = []
    from jittor.compat.torch import gradient_task

    def trace(parameter, gradient):
        result = _resolve_leaf_gradient_layout(parameter, gradient)
        if parameter is weight:
            resolved.append(result is gradient)
        return result

    monkeypatch.setattr(gradient_task, "_resolve_leaf_gradient_layout", trace)
    assert loss.item() == 23
    weight.data = torch.empty(0)
    weight.ds_status = status.NOT_AVAILABLE
    if direct:
        loss.backward()
    else:
        engine.backward(loss)
    assert tuple(weight.shape) == (0,)
    assert resolved == [True]
    assert weight.grad.tolist() == [[4., 5.]]
    assert value.grad.tolist() == [[2., 3.]]
    assert _resolve_leaf_gradient_layout(weight, weight.grad) is None
    ordinary = torch.tensor([3., 4.], requires_grad=True)
    (ordinary * ordinary).sum().backward()
    assert ordinary.grad.tolist() == [6., 8.]


@pytest.mark.parametrize("phase", ["bind_parameters", "replay"])
def test_checkpoint_reinstates_the_managed_holder(zero, phase):
    import torch
    from jittor.compat.torch import gradient_task
    if not hasattr(gradient_task, "partitioned_parameter_backward_scope"):
        pytest.skip("This Core predates managed checkpoint replay")
    from jittor.autograd._checkpoint_capture import Capture
    from jittor_deepspeed._zero_gradient import engine_scope

    engine, holder, status = zero
    layer = engine.module
    events = []

    def materialize(module, _):
        assert module.weight is holder
        holder.data = holder.ds_tensor.clone()
        holder.ds_status = status.AVAILABLE
        events.append("loaded")

    def release(module, *args):
        assert module.weight is holder
        holder.data = torch.empty(0)
        holder.ds_status = status.NOT_AVAILABLE
        events.append("released")

    release(layer)
    layer.register_forward_pre_hook(materialize)
    layer.register_forward_hook(release)
    value = torch.tensor([[4., 5.]], requires_grad=True)
    capture = Capture(layer.__call__, (value,), {})
    capture.prepare_buffers()
    replay = value.detach().clone().requires_grad_(True)
    weight = torch.nn.Parameter(torch.empty(0))
    with engine_scope(engine), getattr(capture, phase)((replay, weight)) as run:
        output = run(replay)
        dx, dw = torch.autograd.grad(output.sum(), (replay, weight))
    assert events == ["released", "loaded", "released"]
    assert layer.weight is holder and holder.numel() == 0
    assert "_dispatch_call" not in vars(layer)
    assert output.tolist() == [[23.]]
    assert dx.tolist() == [[2., 3.]]
    assert dw.tolist() == [[4., 5.]]


def test_plain_engine_cannot_inherit_partitioned_checkpoint_layout(zero):
    from jittor.compat.torch import gradient_task
    if not hasattr(gradient_task, "partitioned_parameter_backward_scope"):
        pytest.skip("This Core predates managed checkpoint replay")
    from jittor.autograd._checkpoint_capture import _parameter_shape
    from jittor_deepspeed._zero_gradient import engine_scope

    outer, holder, _ = zero
    inner = SimpleNamespace(zero_optimization_stage=lambda: 2)
    before = _parameter_shape.get()
    with engine_scope(outer):
        resolve = _parameter_shape.get()
        assert resolve(holder) == tuple(holder.ds_shape)
        with engine_scope(inner):
            assert _parameter_shape.get()(holder) is None
        assert _parameter_shape.get() is resolve
    assert _parameter_shape.get() is before
