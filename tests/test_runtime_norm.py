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
    def original(self, params):
        raise AssertionError("eligible CUDA overflow check unexpectedly fell back")
    mod = SimpleNamespace(torch=torch)
    fn = make_check_overflow_serial(mod, original, cuda_allowed=True)
    assert fn(SimpleNamespace(), params) is expected_overflow


def test_cuda_check_overflow_fltmax_no_false_positive():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from jittor_deepspeed._finite import make_check_overflow_serial
    g_f32 = torch.tensor([3.4028234e38, -3.4028234e38], dtype=torch.float32, device="cuda")
    g_bf16 = torch.tensor([3.3e38, -3.3e38], dtype=torch.bfloat16, device="cuda")
    def original(self, params):
        raise AssertionError("eligible CUDA overflow check unexpectedly fell back")
    mod = SimpleNamespace(torch=torch)
    fn = make_check_overflow_serial(mod, original, cuda_allowed=True)
    assert fn(SimpleNamespace(), [SimpleNamespace(grad=g_f32)]) is False
    assert fn(SimpleNamespace(), [SimpleNamespace(grad=g_bf16)]) is False


def test_check_overflow_serial_fallback_preserves_pinned_signature():
    import torch
    from jittor_deepspeed._finite import make_check_overflow_serial
    calls = []
    # Exact pinned upstream CheckOverflow.has_overflow_serial(self, params) signature.
    def strict_original(self, params):
        calls.append((self, list(params)))
        return "delegated"

    owner = SimpleNamespace()
    mod = SimpleNamespace(torch=torch)

    # 1. cuda_allowed=False
    fn_disabled = make_check_overflow_serial(mod, strict_original, cuda_allowed=False)
    assert fn_disabled(owner, [SimpleNamespace(grad=torch.tensor([1.0]))]) == "delegated"

    # 2. CPU tensor gradient
    fn_enabled = make_check_overflow_serial(mod, strict_original, cuda_allowed=True)
    assert fn_enabled(owner, [SimpleNamespace(grad=torch.tensor([1.0]))]) == "delegated"

    # 3. Non-tensor gradient and object lacking .grad
    assert fn_enabled(owner, [SimpleNamespace(grad="not-a-tensor")]) == "delegated"
    assert fn_enabled(owner, [object()]) == "delegated"

    if torch.cuda.is_available():
        # 4. Unsupported dtype (float64) on CUDA
        g64 = torch.tensor([1.0], dtype=torch.float64, device="cuda")
        assert fn_enabled(owner, [SimpleNamespace(grad=g64)]) == "delegated"

        # 5. Missing torch.nn.utils.get_total_norm
        stub_torch = SimpleNamespace(
            float16=torch.float16, bfloat16=torch.bfloat16, float32=torch.float32,
            is_tensor=torch.is_tensor, nn=SimpleNamespace(utils=SimpleNamespace()),
        )
        fn_no_util = make_check_overflow_serial(
            SimpleNamespace(torch=stub_torch), strict_original, cuda_allowed=True
        )
        g32 = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        assert fn_no_util(owner, [SimpleNamespace(grad=g32)]) == "delegated"
        assert len(calls) == 6
    else:
        assert len(calls) == 4


def test_clip_grad_norm_delegates_multirank_dp_and_pipe_replicated():
    import torch
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from jittor_deepspeed._norm import make_clip_grad_norm

    # Controlled 2-rank DP fixture with unequal local norms (rank 0: 3.0, rank 1: 9.0 -> avg 6.0).
    delegated = []
    def fake_upstream_two_rank(parameters, max_norm, norm_type=2, mpu=None):
        params = list(parameters)
        delegated.append(("two_rank", len(params), max_norm, norm_type, mpu))
        # Simulate DP average of local norm (3.0) and peer rank norm (9.0) -> 6.0
        local_norm = torch.sqrt(sum((p.grad.float() ** 2).sum() for p in params))
        avg_norm = (local_norm + 9.0) / 2.0
        coef = min(1.0, float(max_norm) / (float(avg_norm.item()) + 1e-6))
        for p in params:
            p.grad.mul_(coef)
        return avg_norm

    mod_2rank = SimpleNamespace(
        torch=torch,
        PIPE_REPLICATED="ds_pipe_replicated",
        is_model_parallel_parameter=lambda p: False,
        groups=SimpleNamespace(_get_data_parallel_group=lambda: "dp_pg"),
        dist=SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda group=None: 2),
    )
    p = SimpleNamespace(grad=torch.tensor([3.0, 0.0], dtype=torch.float32, device="cuda"))
    clip_2rank = make_clip_grad_norm(mod_2rank, fake_upstream_two_rank, cuda_allowed=True)
    out_norm = clip_2rank([p], max_norm=3.0, norm_type=2)
    assert len(delegated) == 1
    assert float(out_norm.item()) == pytest.approx(6.0, rel=1e-5)
    # Clipped by 3.0 / 6.0 = 0.5 -> grad becomes [1.5, 0.0], NOT unclipped [3.0, 0.0]!
    assert float(p.grad[0].item()) == pytest.approx(1.5, rel=1e-5)

    # Controlled single-rank DP with a PIPE_REPLICATED parameter must delegate to upstream
    # rather than skipping it.
    rep_calls = []
    def fake_upstream_rep(parameters, max_norm, norm_type=2, mpu=None):
        rep_calls.append(list(parameters))
        return torch.tensor(5.0, dtype=torch.float32, device="cuda")

    mod_1rank = SimpleNamespace(
        torch=torch,
        PIPE_REPLICATED="ds_pipe_replicated",
        is_model_parallel_parameter=lambda p: False,
        groups=SimpleNamespace(_get_data_parallel_group=lambda: "dp_pg"),
        dist=SimpleNamespace(is_initialized=lambda: True, get_world_size=lambda group=None: 1),
    )
    p_rep = SimpleNamespace(
        grad=torch.tensor([3.0, 4.0], dtype=torch.float32, device="cuda"),
        ds_pipe_replicated=True,
    )
    clip_1rank = make_clip_grad_norm(mod_1rank, fake_upstream_rep, cuda_allowed=True)
    res = clip_1rank([p_rep], max_norm=1.0, norm_type=2)
    assert len(rep_calls) == 1 and float(res.item()) == pytest.approx(5.0)

    # Confirmed single-rank DP without replicated/MP params takes the fast CUDA path
    # and matches FP32 norm + clipping even on float16 large gradients.
    def strict_no_fallback(*args, **kwargs):
        raise AssertionError("eligible single-rank CUDA clip_grad_norm_ fell back")
    clip_fast = make_clip_grad_norm(mod_1rank, strict_no_fallback, cuda_allowed=True)
    p_fp16 = SimpleNamespace(grad=torch.tensor([300.0, 400.0], dtype=torch.float16, device="cuda"))
    norm_fast = clip_fast([p_fp16], max_norm=50.0, norm_type=2)
    assert norm_fast.dtype == torch.float32
    assert float(norm_fast.item()) == pytest.approx(500.0, rel=1e-3)
    assert float(p_fp16.grad[0].item()) == pytest.approx(30.0, rel=1e-2)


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
