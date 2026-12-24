"""Public-Torch finite checks for pinned DeepSpeed utilities."""
from functools import wraps
import math

_ZERO_F32_CACHE = {}


def _zero_f32_sentinel(torch, device):
    key = (id(torch), str(device))
    cached = _ZERO_F32_CACHE.get(key)
    if cached is not None:
        return cached
    sentinel = torch.zeros((1,), dtype=torch.float32, device=device)
    _ZERO_F32_CACHE[key] = sentinel
    return sentinel


def _cuda_batch_nonfinite_tensor(torch, tensors):
    """Compute a 1-element CUDA bool nonfinite indicator via one FP32 Inf-norm pass.

    For float16/bfloat16/float32 inputs, taking the infinity norm in float32
    never overflows for finite values (max abs <= FLT_MAX), while CUDA
    multi-tensor max reduction explicitly preserves NaN and +Inf.
    """
    device = tensors[0].device
    utils_mod = getattr(getattr(torch, "nn", None), "utils", None)
    get_total_norm = getattr(utils_mod, "get_total_norm", None)
    if not callable(get_total_norm):
        return None
    with torch.no_grad():
        inputs = list(tensors)
        inputs.append(_zero_f32_sentinel(torch, device))
        norm = get_total_norm(inputs, norm_type=float("inf"))
        return torch.isfinite(norm).logical_not().reshape((1,))


def make_has_inf_or_nan(module, original, *, cuda_allowed):
    """Use one finite reduction for verified dense floating tensors."""
    torch = module.torch

    @wraps(original)
    def has_inf_or_nan(tensor):
        eligible = (torch.is_tensor(tensor) and tensor.numel() > 0
                    and tensor.dtype in (
                        torch.float16, torch.bfloat16, torch.float32)
                    and not tensor.is_sparse and tensor.is_contiguous())
        if eligible:
            device_type = tensor.device.type
            eligible = (device_type == "cpu"
                        or (device_type == "cuda" and bool(cuda_allowed)))
        if not eligible:
            return original(tensor)
        return torch.isfinite(tensor.detach()).all().logical_not()

    return has_inf_or_nan


def make_check_overflow_serial(module, original, *, cuda_allowed):
    """Check a parameter list's gradients in one CUDA multi-tensor reduction."""
    torch = module.torch

    @wraps(original)
    def has_overflow_serial(self, params, is_grad_list=False):
        if not cuda_allowed:
            return original(self, params, is_grad_list=is_grad_list)
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        is_tensor = torch.is_tensor
        grads = []
        device = None
        for p in params:
            if is_grad_list:
                if p is None:
                    continue
                g = p
            else:
                g = p.grad
                if g is None:
                    continue
            if not is_tensor(g):
                return original(self, params, is_grad_list=is_grad_list)
            if g.numel() <= 0:
                continue
            if device is None:
                if g.device.type != "cuda":
                    return original(self, params, is_grad_list=is_grad_list)
                device = g.device
            if g.device != device or g.dtype not in allowed_dtypes or g.is_sparse:
                return original(self, params, is_grad_list=is_grad_list)
            grads.append(g)
        if not grads:
            return False
        nonfinite = _cuda_batch_nonfinite_tensor(torch, grads)
        if nonfinite is None:
            return original(self, params, is_grad_list=is_grad_list)
        return bool(nonfinite.item())

    return has_overflow_serial


def make_zero_has_overflow_partitioned_grads_serial(module, original, *, cuda_allowed):
    """Check ZeRO Stage 1/2 averaged_gradients in one CUDA multi-tensor pass."""
    torch = module.torch

    @wraps(original)
    def has_overflow_partitioned_grads_serial(self):
        if not cuda_allowed:
            return original(self)
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        is_tensor = torch.is_tensor
        grads = []
        device = None
        for i in range(len(self.bit16_groups)):
            avg = self.averaged_gradients[i]
            if avg is None:
                continue
            for g in avg:
                if g is None:
                    continue
                if not is_tensor(g):
                    return original(self)
                if g.numel() <= 0:
                    continue
                if device is None:
                    if g.device.type != "cuda":
                        return original(self)
                    device = g.device
                if g.device != device or g.dtype not in allowed_dtypes or g.is_sparse:
                    return original(self)
                grads.append(g)
        if not grads:
            return torch.zeros([1], dtype=torch.bool,
                               device=module.get_accelerator().current_device_name())
        nonfinite = _cuda_batch_nonfinite_tensor(torch, grads)
        if nonfinite is None:
            return original(self)
        return nonfinite

    return has_overflow_partitioned_grads_serial


def make_zero_has_overflow_serial(module, original, *, cuda_allowed):
    """Check ZeRO Stage 1/2 parameter gradients in one CUDA multi-tensor pass."""
    torch = module.torch

    @wraps(original)
    def has_overflow_serial(self, params):
        if not cuda_allowed:
            return original(self, params)
        allowed_dtypes = (torch.float16, torch.bfloat16, torch.float32)
        is_tensor = torch.is_tensor
        grads = []
        device = None
        for p in params:
            g = p.grad
            if g is None:
                continue
            if not is_tensor(g):
                return original(self, params)
            if g.numel() <= 0:
                continue
            if device is None:
                if g.device.type != "cuda":
                    return original(self, params)
                device = g.device
            if g.device != device or g.dtype not in allowed_dtypes or g.is_sparse:
                return original(self, params)
            grads.append(g)
        if not grads:
            return torch.zeros([1], dtype=torch.bool,
                               device=module.get_accelerator().current_device_name())
        nonfinite = _cuda_batch_nonfinite_tensor(torch, grads)
        if nonfinite is None:
            return original(self, params)
        return nonfinite

    return has_overflow_serial
