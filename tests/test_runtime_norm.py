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


# --- Track 2 CUDA multi-tensor norm, finite & stage12 fast-path regressions ---
@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
@pytest.mark.parametrize("bad_val, expected_overflow", [
    (1.0, False),
    (float("nan"), True),
    (float("inf"), True),
    (float("-inf"), True),
])
def test_cuda_check_overflow_inf_norm_nonfinite_parity(dtype_name, bad_val, expected_overflow):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from jittor_deepspeed._finite import make_check_overflow_serial
    dtype = getattr(torch, dtype_name)
    g1 = torch.tensor([1.0, -2.5, 3.0], dtype=dtype, device="cuda")
    g2 = torch.tensor([0.5, bad_val], dtype=dtype, device="cuda")
    params = [SimpleNamespace(grad=g1), SimpleNamespace(grad=g2)]
    def original(*args, **kwargs):
        raise AssertionError("eligible CUDA overflow check unexpectedly fell back")
    mod = SimpleNamespace(torch=torch)
    fn = make_check_overflow_serial(mod, original, cuda_allowed=True)
    assert fn(SimpleNamespace(), params, is_grad_list=False) is expected_overflow
    assert fn(SimpleNamespace(), [g1, g2], is_grad_list=True) is expected_overflow


def test_cuda_check_overflow_fltmax_no_false_positive():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from jittor_deepspeed._finite import make_check_overflow_serial
    g_f32 = torch.tensor([3.4028234e38, -3.4028234e38], dtype=torch.float32, device="cuda")
    g_bf16 = torch.tensor([3.3e38, -3.3e38], dtype=torch.bfloat16, device="cuda")
    def original(*args, **kwargs):
        raise AssertionError("eligible CUDA overflow check unexpectedly fell back")
    mod = SimpleNamespace(torch=torch)
    fn = make_check_overflow_serial(mod, original, cuda_allowed=True)
    assert fn(SimpleNamespace(), [g_f32], is_grad_list=True) is False
    assert fn(SimpleNamespace(), [g_bf16], is_grad_list=True) is False


@pytest.mark.parametrize("dtype_name", ["float16", "bfloat16", "float32"])
def test_cuda_global_norm_and_unscale_clip_parity(dtype_name):
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from jittor_deepspeed._norm import make_global_norm, make_zero_unscale_and_clip_grads
    dtype = getattr(torch, dtype_name)
    values = [torch.tensor([3.0, 4.0], dtype=dtype, device="cuda"),
              torch.tensor([12.0], dtype=dtype, device="cuda")]
    def original(*args, **kwargs):
        raise AssertionError("eligible CUDA fast path unexpectedly fell back")
    def mask(value, device=None):
        value.masked_fill_(value.isnan().logical_or(value.isinf()), -1.0)
    mod = SimpleNamespace(torch=torch, mask_nan_or_inf_with_val_inplace=mask)
    norm = make_global_norm(mod, original, cuda_allowed=True)(values)
    assert norm.dtype == torch.float32 and norm.device.type == "cuda"
    assert float(norm.item()) == pytest.approx(13.0, rel=1e-3)
    # Test zero unscale_and_clip_grads with loss_scale=1.0, clip_grad=1.0
    grad = torch.tensor([3.0, 4.0], dtype=torch.float32, device="cuda")
    expected = grad.clone() * (1.0 / (5.0 + 1e-6))
    dummy_self = SimpleNamespace(clip_grad=1.0, loss_scale=1.0)
    clip_fn = make_zero_unscale_and_clip_grads(mod, original, cuda_allowed=True)
    clip_fn(dummy_self, [grad], torch.tensor(5.0, dtype=torch.float32, device="cuda"))
    assert torch.allclose(grad, expected, rtol=1e-5, atol=1e-6)
