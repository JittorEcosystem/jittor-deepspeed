"""Real tensor regressions; require --runtime and activated Jittor frontend."""
from contextlib import nullcontext
from types import SimpleNamespace
import pytest

@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_norm_input_and_old_result_survive_input_write(dtype_name):
    import torch
    from jittor_deepspeed._norm import make_global_norm
    dtype = getattr(torch, dtype_name)
    values = [torch.tensor([3., 4.], dtype=dtype, requires_grad=True),
              torch.tensor([12.], dtype=dtype, requires_grad=True)]
    def original(*args, **kwargs):
        raise AssertionError("eligible norm unexpectedly fell back")
    def mask(value, device=None):
        value.masked_fill_(value.isnan().logical_or(value.isinf()), -1.)
    module = SimpleNamespace(torch=torch, mask_nan_or_inf_with_val_inplace=mask)
    scope = nullcontext()
    if hasattr(torch, "_torch_compat_install_context"):
        import jittor as jt
        scope = jt.flag_scope(auto_flush_ops=0)
    with scope:
        norm = make_global_norm(module, original, cuda_allowed=True)(values)
        assert norm.dtype == torch.float32
        assert not norm.requires_grad
        # Do not first materialize norm: writes must preserve its pending readers.
        with torch.no_grad():
            values[0].detach().zero_()
            values[1].detach().copy_(torch.tensor([1.], dtype=dtype))
        assert float(norm.item()) == pytest.approx(13., rel=3e-5)
        assert all(value.grad is None for value in values)


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("values, expected", [
    ([[float("nan")], [3.]], -1.),
    ([[float("inf")], [3.]], -1.),
    ([[float("-inf")], [3.]], -1.),
    ([[0., 0.], [0.]], 0.),
    ([[], []], 0.),
    ([[], [3., 4.]], 5.),
])
def test_norm_nonfinite_zero_and_empty_inputs(dtype_name, values, expected):
    import torch
    from jittor_deepspeed._norm import make_global_norm
    tensors = [torch.tensor(value, dtype=getattr(torch, dtype_name))
               for value in values]
    def original(*args, **kwargs):
        raise AssertionError("eligible norm unexpectedly fell back")
    def mask(value, device=None):
        value.masked_fill_(value.isnan().logical_or(value.isinf()), -1.)
    module = SimpleNamespace(torch=torch, mask_nan_or_inf_with_val_inplace=mask)
    result = make_global_norm(module, original, cuda_allowed=True)(tensors)
    assert result.dtype == torch.float32
    assert not result.requires_grad
    assert result.item() == pytest.approx(expected)


def test_zero3_leaf_gradient_layout_accepts_partitioned_parameter():
    import torch
    from jittor.compat.torch.gradient_task import leaf_gradient_layout_scope
    from jittor_deepspeed.bootstrap import _zero3_leaf_gradient_layout

    weight = torch.nn.Parameter(torch.randn(4, 3, dtype=torch.float32))
    weight.ds_shape = tuple(weight.shape)
    x = torch.randn(2, 3, dtype=torch.float32)
    loss = (x @ weight.t()).sum()
    # Mimic ZeRO-3 freeing param.data after forward before backward finishes.
    with torch.no_grad():
        weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)
    with leaf_gradient_layout_scope(_zero3_leaf_gradient_layout):
        loss.backward()
    assert weight.grad is not None
    assert tuple(weight.grad.shape) == (4, 3)
    assert weight.grad.is_contiguous()
    # Non-matching ds_shape must return None (never silently bypass shape checks).
    plain = torch.nn.Parameter(torch.empty(0, dtype=torch.float32))
    assert _zero3_leaf_gradient_layout(plain, torch.ones(4, 3)) is None

